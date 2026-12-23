"""
Run one QAOA circuit on each backend chosen by ``backend_selector.py``.

The problem is the dense random QUBO of ``run_statevector.py``. Its three sizes
follow the limits N_CPU and N_QORO, so there is one per region: local CPU, Qoro
CPU and Qoro GPU. The two Qoro circuits spend credits (about 0.2 in total with
the starting limits) and need QORO_API_KEY in ``.env``.

Usage (from the repository root)::

    python example_backend.py

Blocks
------
1. Problems  : one size per region.
2. Execution : one circuit on the selected backend.
3. Main      : print the choices, then run them.
"""

# =============================================================================
# Imports
# =============================================================================

from backend_test.backend_selector import N_CPU, N_QORO, make_backend, select_backend
from backend_test.run_statevector import (
    RUN_ERRORS,
    SizeRejectedError,
    ising_terms,
    qaoa_circuit,
    qubo_to_ising,
    random_qubo,
    run_with_retry,
)

# =============================================================================
# 1. Problems
# =============================================================================


def example_sizes() -> list[int]:
    """Numbers of qubits, one per region; Qoro CPU has none if N_QORO <= N_CPU."""
    sizes = [N_CPU - 1]
    if N_QORO > N_CPU:
        sizes.append((N_CPU + 1 + N_QORO) // 2)
    sizes.append(max(N_CPU, N_QORO) + 1)
    return sizes


# =============================================================================
# 2. Execution
# =============================================================================


def run_example(n_qubits: int) -> dict:
    """
    Run the QAOA circuit of the n-qubit random QUBO on the selected backend.

    Parameters
    ----------
    n_qubits : int
        Number of qubits (= binary variables of the QUBO).

    Returns
    -------
    out : dict
        ``energy`` (mean QUBO energy, dimensionless), ``run_s`` (s),
        ``wall_s`` (s) and, on Qoro, ``credits``.
    """
    h, J, const = qubo_to_ising(random_qubo(n_qubits))
    terms = ising_terms(h, J)
    out = run_with_retry(make_backend(n_qubits), [qaoa_circuit(h, J)], ";".join(terms))
    expvals = out["expvals"]
    out["energy"] = const + sum(c * expvals[t] for t, c in terms.items())
    return out


# =============================================================================
# 3. Main
# =============================================================================


def main() -> None:
    """Print the backend of each problem, then run the problems in order."""
    sizes = example_sizes()
    print(f"Limits: N_CPU = {N_CPU}, N_QORO = {N_QORO}")
    for n in sizes:
        print(f"  {n} qubits -> {select_backend(n)}")
    if N_QORO <= N_CPU:
        print("  Qoro CPU is never used, because N_QORO <= N_CPU")

    for n in sizes:
        backend = select_backend(n)
        print(f"\nRunning {n} qubits on {backend} ...", flush=True)
        if backend != "local_cpu":
            print(
                "  (the first job on a Qoro cluster can wait some minutes)", flush=True
            )
        try:
            out = run_example(n)
        # ValueError: no API key
        except (SizeRejectedError, ValueError, *RUN_ERRORS) as exc:
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            continue
        text = (
            f"  energy {out['energy']:.4f}, run time {out['run_s']:.3f} s, "
            f"wall time {out['wall_s']:.3f} s"
        )
        if backend != "local_cpu":
            text += f", credits {out['credits']}"
        print(text)


if __name__ == "__main__":
    main()
