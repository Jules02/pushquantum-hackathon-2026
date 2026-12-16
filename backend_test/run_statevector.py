"""
Statevector execution time of one QAOA circuit against the number of qubits.

One execution sends N_CIRCUITS QAOA circuits together, evaluates each of them
once (no optimiser loop) and returns the expectation value of every Z and ZZ
term of the cost. The number of qubits grows by one until the backend is too
slow or refuses the size. Every execution appends one JSON row to
``statevector.jsonl``.

Usage (from the repository root, one backend at a time)::

    python backend_test/run_statevector.py local_cpu
    python backend_test/run_statevector.py qoro_cpu
    python backend_test/run_statevector.py qoro_gpu

The two cloud backends spend Qoro credits and need QORO_API_KEY in ``.env``.
Running a command again continues where it stopped.

Stored times
------------
wall_s     : from submitting the circuits to holding their results.
run_s      : simulation only, as reported by the simulator.
overhead_s : wall_s - run_s (network, queue, download).

All three are totals over the N_CIRCUITS circuits sent together, like the
credits. ``plot_statevector.py`` divides them by N_CIRCUITS.

Conventions
-----------
Character q of a Pauli string is qubit q. The QUBO energy is E(x) = x^T Q x with
Q symmetric and x in {0, 1}^n; the Ising spins are z = 1 - 2x.

Blocks
------
1. Settings            : the values a user may want to change.
2. Problem and circuit : random QUBO, Ising mapping, QAOA circuit, cost terms.
3. Execution           : one circuit on the local simulator or on Qoro.
4. Records             : the data file and the rows that belong to a stage.
5. Stage               : the loop over the number of qubits and the command line.
"""

# =============================================================================
# Imports
# =============================================================================

import argparse
import datetime as dt
import itertools
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

# must be set before divi is imported
os.environ.setdefault("DIVI_DISABLE_PROGRESS", "1")

import numpy as np
import psutil
import requests
from divi.backends import (
    JobConfig,
    MaestroConfig,
    MaestroSimulator,
    QoroJobError,
    QoroService,
)
from qiskit import QuantumCircuit

# =============================================================================
# 1. Settings
# =============================================================================

TIME_LIMIT_S = 60.0  # a stage stops after the first size slower than this (s)
REPEATS = 3  # executions per number of qubits
N_CIRCUITS = 1  # circuits sent together in one execution
N_LAYERS = 2  # QAOA layers p
START_QUBITS = {"local_cpu": 15, "qoro_cpu": 15, "qoro_gpu": 20}

SEED = 0  # same problem for everyone at a given number of qubits
DATA_FILE = Path(__file__).resolve().parent / "statevector.jsonl"


# =============================================================================
# 2. Problem and circuit
# =============================================================================


def random_qubo(n: int, seed: int = SEED) -> np.ndarray:
    """
    Dense symmetric QUBO matrix with entries uniform in (-1, 1).

    Parameters
    ----------
    n : int
        Number of binary variables (= qubits).
    seed : int, optional
        Base seed; the matrix depends on (seed, n). Default SEED.

    Returns
    -------
    Q : np.ndarray, shape (n, n)
        Symmetric QUBO matrix (dimensionless).
    """
    rng = np.random.default_rng([seed, n])
    upper = np.triu(rng.uniform(-1.0, 1.0, (n, n)))
    return upper + np.triu(upper, 1).T


def qubo_to_ising(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Ising fields, couplings and offset of a symmetric QUBO.

    Substituting x = (1 - z)/2 in E = x^T Q x gives
    E = const + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j.

    Parameters
    ----------
    Q : np.ndarray, shape (n, n)
        Symmetric QUBO matrix (dimensionless).

    Returns
    -------
    h : np.ndarray, shape (n,)
        Fields, h_i = -(sum_j Q_ij)/2 (dimensionless).
    J : np.ndarray, shape (n, n)
        Couplings J_ij = Q_ij/2 in the strict upper triangle, zero elsewhere
        (dimensionless).
    const : float
        Offset, (sum_i Q_ii + sum_{i<j} Q_ij)/2 (dimensionless).
    """
    h = -Q.sum(axis=1) / 2
    J = np.triu(Q, 1) / 2
    const = (np.trace(Q) + np.triu(Q, 1).sum()) / 2
    return h, J, float(const)


def qaoa_circuit(
    h: np.ndarray,
    J: np.ndarray,
    n_layers: int = N_LAYERS,
    angle_scale: float = 1.0,
) -> QuantumCircuit:
    """
    QAOA circuit at fixed angles, without measurements.

    Each layer applies exp(-i gamma H_C) as RZZ(2 gamma J_ij) and RZ(2 gamma h_i),
    then the mixer exp(-i beta sum_i X_i) as RX(2 beta). Gamma rises from 0.4 to
    0.6 and beta falls from 0.5 to 0.3 over the layers.

    Parameters
    ----------
    h : np.ndarray, shape (n,)
        Ising fields (dimensionless).
    J : np.ndarray, shape (n, n)
        Ising couplings, strict upper triangle (dimensionless).
    n_layers : int, optional
        Number of QAOA layers. Default N_LAYERS.
    angle_scale : float, optional
        Factor on every angle (dimensionless). Default 1.0.

    Returns
    -------
    qc : QuantumCircuit
        The n-qubit circuit.
    """
    n = len(h)
    gammas = angle_scale * np.linspace(0.4, 0.6, n_layers)
    betas = angle_scale * np.linspace(0.5, 0.3, n_layers)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(gammas, betas, strict=True):
        for i, j in itertools.combinations(range(n), 2):
            qc.rzz(2 * gamma * J[i, j], i, j)
        for i in range(n):
            qc.rz(2 * gamma * h[i], i)
        qc.rx(2 * beta, range(n))
    return qc


def ising_terms(h: np.ndarray, J: np.ndarray) -> dict[str, float]:
    """
    Cost terms as Pauli strings with their coefficients.

    Parameters
    ----------
    h : np.ndarray, shape (n,)
        Ising fields (dimensionless).
    J : np.ndarray, shape (n, n)
        Ising couplings, strict upper triangle (dimensionless).

    Returns
    -------
    terms : dict[str, float]
        Pauli string -> coefficient, for every Z_i and every Z_i Z_j.
    """
    n = len(h)
    terms = {}
    for i in range(n):
        terms["I" * i + "Z" + "I" * (n - i - 1)] = float(h[i])
    for i, j in itertools.combinations(range(n), 2):
        label = "I" * i + "Z" + "I" * (j - i - 1) + "Z" + "I" * (n - j - 1)
        terms[label] = float(J[i, j])
    return terms


# =============================================================================
# 3. Execution
# =============================================================================


class SizeRejectedError(Exception):
    """Qoro refused the circuit because it has too many qubits."""


# failures worth one retry; anything else is a bug and must surface
RUN_ERRORS = (QoroJobError, requests.RequestException, RuntimeError, MemoryError)


def make_runner(backend: str) -> MaestroSimulator | QoroService:
    """Local simulator, or a Qoro service pinned to one cluster, in Statevector mode."""
    if backend == "local_cpu":
        return MaestroSimulator(
            maestro_config=MaestroConfig(simulation_type="Statevector")
        )
    if backend == "qoro_gpu":
        config = MaestroConfig(simulator_type="Gpu", simulation_type="Statevector")
    else:
        config = MaestroConfig(simulation_type="Statevector")
    return QoroService(
        job_config=JobConfig(simulator_cluster=backend, tag="backend_test"),
        maestro_config=config,
        polling_interval=1.0,
        # the user's saved defaults could change the cluster
        use_saved_defaults=False,
    )


def run_local(
    sim: MaestroSimulator, circuits: list[QuantumCircuit], ham_ops: str
) -> dict:
    """
    One execution on the local simulator.

    Parameters
    ----------
    sim : MaestroSimulator
        The local simulator.
    circuits : list[QuantumCircuit]
        Circuits to run together.
    ham_ops : str
        Pauli strings joined by ``;``.

    Returns
    -------
    out : dict
        ``wall_s`` (s) and ``run_s`` (s) of all the circuits, and ``expvals``
        (Pauli string -> value) of the first one.

    Raises
    ------
    RuntimeError
        If Maestro did not run the Statevector method on the CPU. It can switch
        method without warning, which would make the times meaningless.
    """
    batch = _labelled(circuits)
    t0 = time.perf_counter()
    res = sim.submit_circuits(batch, ham_ops=ham_ops)
    wall_s = time.perf_counter() - t0
    for entry in res.results:
        meta = entry["metadata"]
        simulator, method = str(meta.get("simulator")), str(meta.get("method"))
        if not method.endswith("Statevector") or simulator.endswith("Gpu"):
            raise RuntimeError(
                f"Maestro ran {simulator} / {method}, not CPU Statevector"
            )
    return {
        "wall_s": wall_s,
        # Divi runs several circuits at once and adds up their times, so for
        # more than one circuit the sum exceeds the time that really passed
        "run_s": min(float(res.run_time), wall_s),
        "expvals": _first_expvals(res.results),
    }


def run_cloud(
    service: QoroService, circuits: list[QuantumCircuit], ham_ops: str
) -> dict:
    """
    One execution as one Qoro job.

    Parameters
    ----------
    service : QoroService
        Service pinned to a cluster.
    circuits : list[QuantumCircuit]
        Circuits to run in the same job.
    ham_ops : str
        Pauli strings joined by ``;``.

    Returns
    -------
    out : dict
        ``wall_s`` (s), ``run_s`` (s) and ``credits`` (None if the balance could
        not be read) of the whole job, ``expvals`` (Pauli string -> value) of
        the first circuit, and ``job_id``.

    Raises
    ------
    SizeRejectedError
        If Qoro refuses the number of qubits.
    RuntimeError
        If the job fails for any other reason.

    Notes
    -----
    Spends credits. They are read as the drop of the account balance, so they
    are wrong if another job of the same account is billed at the same time.
    """
    batch = _labelled(circuits)
    balance = _credit_balance(service)
    t0 = time.perf_counter()
    job = service.submit_circuits(batch, ham_ops=ham_ops)
    try:
        service.poll_job_status(job, loop_until_complete=True, verbose=False)
    except QoroJobError as exc:
        # the exception only says "failed": the job status holds the reason
        status = service._make_request("get", f"job/{job.job_id}/status/", timeout=60)
        error = status.json().get("error") or {}
        message = str(error.get("message", ""))
        if error.get("code") == "BACKEND_REJECTED" and "limited to" in message:
            raise SizeRejectedError(message) from exc
        raise RuntimeError(f"{exc} {message}".strip()) from exc
    res = service.get_job_results(job)
    wall_s = time.perf_counter() - t0
    balance_after = _credit_balance(service)
    known = balance is not None and balance_after is not None
    return {
        "wall_s": wall_s,
        "run_s": float(res.run_time),
        "expvals": _first_expvals(res.results),
        "credits": round(balance - balance_after, 4) if known else None,
        "job_id": job.job_id,
    }


def _labelled(circuits: list[QuantumCircuit]) -> dict[str, QuantumCircuit]:
    """Circuits with the labels c0, c1, ... that Divi needs."""
    return {f"c{k}": qc for k, qc in enumerate(circuits)}


def _first_expvals(results: list[dict]) -> dict[str, float]:
    """Expectation values of circuit c0, whatever the order of the results."""
    return next(r["results"] for r in results if r["label"] == "c0")


def _credit_balance(service: QoroService) -> float | None:
    """Credit balance of the account, or None if it cannot be read."""
    try:
        return float(service.get_credit_balance()["balance"])
    except (requests.RequestException, KeyError, ValueError):
        return None


def run_with_retry(
    runner: MaestroSimulator | QoroService,
    circuits: list[QuantumCircuit],
    ham_ops: str,
) -> dict:
    """Run one execution; a failure other than a refused size is retried once."""
    run = run_local if isinstance(runner, MaestroSimulator) else run_cloud
    try:
        return run(runner, circuits, ham_ops)
    except RUN_ERRORS as exc:
        print(f"  failed, retrying once: {type(exc).__name__}: {exc}", flush=True)
        return run(runner, circuits, ham_ops)


# =============================================================================
# 4. Records
# =============================================================================


def load_rows(path: Path = DATA_FILE) -> list[dict]:
    """All rows of the data file (empty list if it does not exist)."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_row(row: dict, path: Path = DATA_FILE) -> None:
    """Append one row to the data file (creates it if needed)."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def stage_rows(rows: list[dict], backend: str) -> list[dict]:
    """
    Rows that count for a stage run on this computer.

    Parameters
    ----------
    rows : list[dict]
        Rows of the data file.
    backend : str
        ``local_cpu``, ``qoro_cpu`` or ``qoro_gpu``.

    Returns
    -------
    selected : list[dict]
        Rows of the same backend, N_LAYERS and N_CIRCUITS. Local times depend
        on the computer, so local rows from another one are left out.
    """
    return [
        r
        for r in rows
        if r["backend"] == backend
        and r["n_layers"] == N_LAYERS
        # rows written before N_CIRCUITS existed had one circuit
        and r.get("n_circuits", 1) == N_CIRCUITS
        and (backend != "local_cpu" or r["host"] == platform.node())
    ]


# =============================================================================
# 5. Stage
# =============================================================================


def run_stage(
    backend: str, time_limit_s: float = TIME_LIMIT_S, path: Path = DATA_FILE
) -> str:
    """
    Increase the number of qubits on one backend until it reaches its limit.

    Parameters
    ----------
    backend : str
        ``local_cpu``, ``qoro_cpu`` or ``qoro_gpu``.
    time_limit_s : float, optional
        Time limit of one circuit (s), compared with the median over the
        repeats: wall time locally, run time on Qoro, both divided by
        N_CIRCUITS. Default TIME_LIMIT_S.
    path : Path, optional
        Data file. Default DATA_FILE.

    Returns
    -------
    message : str
        Why the stage stopped and the largest number of qubits within the limit.

    Notes
    -----
    Appends one row per execution to ``path``. The first execution of every
    call is a warm-up with a single circuit and is not stored: the first job on
    a Qoro cluster can queue for minutes.
    """
    # a queue wait says nothing about the circuit, so it must not stop the stage
    limit_key = "wall_s" if backend == "local_cpu" else "run_s"
    rows = stage_rows(load_rows(path), backend)
    runner = make_runner(backend)
    warmed_up = False
    total_credits = 0.0
    # Divi runs at most one local circuit per two processor threads at once
    n_parallel = min(N_CIRCUITS, max(1, (os.cpu_count() or 2) // 2))

    for n in itertools.count(START_QUBITS[backend]):
        limit_text = f"Largest size within the limit: {n - 1} qubits."
        if n == START_QUBITS[backend]:
            limit_text = "Not even the first size is within the limit."

        # sizes finished in an earlier call
        size_rows = [r for r in rows if r["n_qubits"] == n]
        if any(r["status"] == "size_rejected" for r in size_rows):
            return f"{n} qubits were refused in an earlier run. {limit_text}"
        done = {r["repeat"]: r for r in size_rows if r["status"] == "ok"}
        todo = [k for k in range(REPEATS) if k not in done]

        if todo:
            # 2^n complex amplitudes of 16 bytes for each circuit in memory
            needed = 16 * 2**n * n_parallel
            free = psutil.virtual_memory().available
            if backend == "local_cpu" and needed > free:
                return (
                    f"{n} qubits need {needed / 2**30:.1f} GiB of memory and "
                    f"{free / 2**30:.1f} GiB are free. {limit_text}"
                )
            h, J, const = qubo_to_ising(random_qubo(n))
            terms = ising_terms(h, J)
            # different angles, as in an optimiser: the server could reuse the
            # result of identical circuits
            circuits = [
                qaoa_circuit(h, J, angle_scale=1 + 0.01 * k) for k in range(N_CIRCUITS)
            ]
            if not warmed_up:
                todo = ["warm-up", *todo]

        for k in todo:
            row = {
                "backend": backend,
                "n_qubits": n,
                "repeat": k,
                "n_layers": N_LAYERS,
                "n_circuits": N_CIRCUITS,
                "status": "ok",
                "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "host": platform.node(),
                "divi": version("qoro-divi"),
                "maestro": version("qoro-maestro"),
            }
            batch = circuits[:1] if k == "warm-up" else circuits
            try:
                out = run_with_retry(runner, batch, ";".join(terms))
            except SizeRejectedError as exc:
                append_row(row | {"status": "size_rejected", "error": str(exc)}, path)
                return f"Qoro refused {n} qubits: {exc} {limit_text}"
            except RUN_ERRORS as exc:
                error = f"{type(exc).__name__}: {exc}"
                append_row(row | {"status": "error", "error": error}, path)
                return (
                    f"ERROR at {n} qubits, this is not a qubit limit: {error}\n"
                    "Run the same command again to continue."
                )

            expvals = out.pop("expvals")
            row |= out
            row["overhead_s"] = row["wall_s"] - row["run_s"]
            row["energy"] = const + sum(c * expvals[t] for t, c in terms.items())
            text = (
                f"n={n} {'' if k == 'warm-up' else 'repeat '}{k}: "
                f"wall {row['wall_s']:.3f} s, run {row['run_s']:.3f} s"
            )
            if backend != "local_cpu":
                total_credits += row["credits"] or 0.0
                text += f", credits {row['credits']} (total {total_credits:.2f})"
            print(text, flush=True)
            if k == "warm-up":
                warmed_up = True
                continue
            append_row(row, path)
            done[k] = row

        median_s = float(np.median([r[limit_key] for r in done.values()])) / N_CIRCUITS
        if median_s > time_limit_s:
            return (
                f"{n} qubits took {median_s:.1f} s per circuit, over the limit of "
                f"{time_limit_s:g} s. {limit_text}"
            )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("backend", choices=list(START_QUBITS))
    args = parser.parse_args()
    print(f"\n[{args.backend}] {run_stage(args.backend)}")


if __name__ == "__main__":
    main()
