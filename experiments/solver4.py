#!/usr/bin/env python3
"""Portfolio Optimization Solver (solver4.py) based on solver3.py.

Changes from solver3.py:
  1. Removes the pure-classical baseline (`empty_ls_pos` / `fast_local_search`) and
     starts from scratch (all-zero positions) with no classical baseline fallback.
  2. Removes `_polish_arrays_1_and_2_unit`, `fast_local_search`, and `ILS_POLISH_SECONDS`
     entirely from the pipeline.
  3. Keeps all quantum parts, parameters, CLI flags, feasibility repair, and Divi
     components (`CommunityDecomposer`, `SplatComposer`, `local_search=True`,
     `BeamSearchStrategy`) identical to solver3.py, and adds selectable Divi
     optimizers (`montecarlo`, `l_bfgs_b`, `qnspsa`) via `--optimizer`.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import itertools
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import warnings

# Cache matplotlib config in /tmp so Divi imports do not fail on read-only $HOME,
# and silence harmless SyntaxWarnings from third-party dependencies.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_divi_cache")
warnings.filterwarnings("ignore", category=SyntaxWarning)

# Ensure the repository root (parent of experiments/) is on sys.path so
# `import qoblib_tools` succeeds regardless of the current working directory.
SCRIPT_DIR = Path(__file__).resolve().parent.parent  # repo root
if str(SCRIPT_DIR) not in sys.path:
    # Prepend repo root only if absent to avoid duplicate path entries.
    sys.path.insert(0, str(SCRIPT_DIR))

import dimod
import hybrid
import numpy as np

from divi.backends import JobConfig, MaestroSimulator, QoroService
from divi.qprog.algorithms import DenseEncoding, PolyEncoding, SoftObjective
from divi.qprog.ensembles import BeamSearchStrategy, PartitioningProgramEnsemble
from divi.qprog.optimizers import (
    MonteCarloOptimizer,
    QNSPSAOptimizer,
    ScipyMethod,
    ScipyOptimizer,
)
from divi.qprog.optimizers.metrics import (
    FubiniStudyMetricEstimator,
    PullbackMetricEstimator,
    StochasticFidelityMetricEstimator,
)
from divi.qprog.problems import (
    BinaryOptimizationProblem,
    CommunityDecomposer,
    QUBOPartitioningConfig,
)
import qoblib_tools as qt


# ---------------------------------------------------------------------------
# Default Hyperparameters (identical to solver3.py)
# ---------------------------------------------------------------------------

ALLOWED_ASSET_SIZES: tuple[int, ...] = (10, 50, 200, 400)
SEEDS: tuple[int, ...] = (1,)
TIME_LIMIT_MINUTES = 20.0
SHOTS = 2_000
DEFAULT_OPTIMIZER = "montecarlo"
MC_POPULATION = 15
MC_BEST_SETS = 3
MC_ITERATIONS = 3          # Default iterations per ProgressivePCE step for MonteCarlo
LBFGSB_ITERATIONS = 15     # Default iterations per ProgressivePCE step for L-BFGS-B
QNSPSA_ITERATIONS = 15     # Default iterations per ProgressivePCE step for QN-SPSA
QNSPSA_C = 0.2
QNSPSA_ALPHA = 0.602
QNSPSA_GAMMA = 0.101
QNSPSA_REGULARIZATION = 1e-3
QNSPSA_RESAMPLINGS = 1
QNSPSA_CALIBRATION_STEPS = 25
QNSPSA_MAX_STEP_NORM = float(2.0 * np.pi / 10.0)
N_LAYERS = 3
CLUSTER_SIZE_A = 150       # Per-day signed variables per cluster (150 vars = 50 assets)
CLUSTER_SIZE_B = 240       # Full-horizon signed variables per cluster
INITIAL_ALPHA = 3.0        # Divi ProgressivePCE default initial_alpha
THRESHOLD = 0.9            # Divi ProgressivePCE default binarisation threshold
MAX_STEPS = 4              # Max progressive continuation steps per partition
MAX_ALPHA = 10_000.0
BEAM_WIDTH = 12
N_PARTITION_CANDIDATES = 8
TOP_SOLUTIONS = 15

# 3-bit signed encoding lookup tables (8 bitstrings in {0,1}^3 -> v in [-3..3])
_CODES = np.array(list(itertools.product([0, 1], repeat=3)), dtype=np.int64)
_SUBSETS = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]


# ---------------------------------------------------------------------------
# CLI Helpers, Instance Loading & Backend
# ---------------------------------------------------------------------------


def _parse_bool(val: str | bool) -> bool:
    """Parse CLI/env boolean flags (e.g., 'yes'/'1' -> True, 'off'/'0' -> False)."""
    if isinstance(val, bool):
        return val
    v = val.strip().lower()
    if v in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got {val!r}")


def _parse_optimizer(val: str) -> str:
    """Normalize optimizer CLI names (e.g., 'L-BFGS-B' -> 'l_bfgs_b', 'qn-spsa' -> 'qnspsa')."""
    v = val.strip().lower().replace("-", "_")
    aliases = {
        "l_bfgs_b": "l_bfgs_b",
        "lbfgsb": "l_bfgs_b",
        "qnspsa": "qnspsa",
        "qn_spsa": "qnspsa",
        "montecarlo": "montecarlo",
        "monte_carlo": "montecarlo",
        "mc": "montecarlo",
    }
    if v in aliases:
        return aliases[v]
    raise argparse.ArgumentTypeError(
        f"Unsupported optimizer {val!r}; choose from 'l_bfgs_b', 'qnspsa', or 'montecarlo'."
    )


def _load_dotenv(repo_dir: Path = SCRIPT_DIR) -> None:
    """Populate os.environ from `<repo_dir>/.env` when QORO_API_KEY is unset."""
    if os.environ.get("QORO_API_KEY"):
        return
    env_file = repo_dir / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def resolve_base_name(instance_arg: str, instance_dir: Path | None) -> str:
    """Normalize an instance name or path into its canonical `po_*` base name."""
    if instance_dir is not None and instance_dir.resolve().name.startswith("po_"):
        return instance_dir.resolve().name
    stripped = re.sub(r"_b\d+_l.*$", "", instance_arg.strip())
    return stripped if stripped.startswith("po_") else f"po_{stripped}"


def load_instance_from_folder(instance_dir: Path | None, base_name: str) -> qt.PortfolioInstance:
    """Load stock prices and covariances strictly preferring ``instances/<base_name>``."""
    candidates = []
    if instance_dir is not None:
        candidates.append(instance_dir)
    candidates.append(SCRIPT_DIR / "instances" / base_name)
    for d in candidates:
        p_file, c_file = d / "stock_prices.txt.gz", d / "covariance_matrices.txt.gz"
        if not (p_file.is_file() and c_file.is_file()):
            continue
        symbols, idx, entries = [], {}, []
        for day, sym, price in qt._data_rows(p_file):
            if sym not in idx:
                idx[sym] = len(symbols)
                symbols.append(sym)
            entries.append((idx[sym], int(day), Fraction(price)))
        n_periods = max(t for _, t, _ in entries) + 1
        prices: list[list[Fraction | None]] = [[None] * n_periods for _ in symbols]
        for i, t, p in entries:
            prices[i][t] = p
        cov: dict[tuple[int, int, int], Fraction] = {}
        for day, s1, s2, val in qt._data_rows(c_file):
            t = int(day)
            if s1 in idx and s2 in idx and t < n_periods:
                cov[idx[s1], idx[s2], t] = Fraction(val)
        return qt.PortfolioInstance(base_name, symbols, n_periods, prices, cov)  # type: ignore[arg-type]
    return qt.load_portfolio_instance(base_name)


def make_backend(use_cloud: bool, shots: int):
    """Instantiate either the remote Qoro cloud simulator or local Maestro simulator."""
    if use_cloud:
        _load_dotenv()
        return QoroService(job_config=JobConfig(shots=shots, simulator_cluster="qoro_maestro"))
    return MaestroSimulator(shots=shots)


# ---------------------------------------------------------------------------
# 3-Bit Signed Net-Position Encoding & Feasibility Repair
# ---------------------------------------------------------------------------


def _moebius(g: np.ndarray) -> dict[tuple[int, ...], float]:
    """Exact multilinear Moebius expansion of a 3-bit function over {0,1}^3."""
    idx = {tuple(c): k for k, c in enumerate(_CODES)}
    out: dict[tuple[int, ...], float] = {}
    for s_set in _SUBSETS:
        tot = 0.0
        for r in range(len(s_set) + 1):
            for t_set in itertools.combinations(s_set, r):
                code = tuple(1 if j in t_set else 0 for j in range(3))
                tot += ((-1) ** (len(s_set) - len(t_set))) * float(g[idx[code]])
        out[s_set] = tot
    return out


def _signed_variants():
    """Yield every 3-bit affine signed encoding `(w, c, v, d)` covering `[-3..3]`."""
    for base, c0 in (((1, 2, -3), 0), ((1, 2, 3), -3)):
        for s in (1, -1):
            w, c = s * np.array(base, dtype=np.int64), int(s * c0)
            v = _CODES @ w + c
            for val in np.unique(v):
                dup = np.flatnonzero(v == val)
                if len(dup) == 2:
                    for d in dup:
                        yield w, c, v, int(d)


_SIGNED_VARIANTS = list(_signed_variants())


def day_asset_costs(
    model: qt.PortfolioModel,
    rs_sym: np.ndarray,
    L: np.ndarray,
    S: np.ndarray,
    t: int,
    V: np.ndarray,
) -> np.ndarray:
    """Evaluate exact per-day cost contribution of candidate net-position vectors V (K, A)."""
    T = model.n_periods
    Lg, Sg = np.maximum(V, 0), np.maximum(-V, 0)
    Rt = rs_sym[t]
    cost = np.einsum("ka,ab,kb->k", V, Rt, V).astype(float)
    if t < T - 1:
        cost -= V @ model.ret[t]
    cost += Sg @ model.sc[t]
    cost += float(model.interest[0]) * V.sum(axis=1)
    if t == 0 or t == T - 1:
        cost += (Lg + Sg) @ model.tc[t]
    if 1 <= t <= T - 2:
        cost += (np.abs(Lg - L[t - 1]) + np.abs(Sg - S[t - 1])) @ model.tc[t]
    if t + 1 <= T - 2:
        cost += (np.abs(L[t + 1] - Lg) + np.abs(S[t + 1] - Sg)) @ model.tc[t + 1]
    return cost


def _day_signed_qubo_matrices(
    model: qt.PortfolioModel,
    rs_sym: np.ndarray,
    L: np.ndarray,
    S: np.ndarray,
    t: int,
    mu: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (lin, Q_sym, W, C) for day ``t`` in the 3A-variable 3-bit signed encoding."""
    A_count = len(model.symbols)
    Rt = rs_sym[t]
    vals = np.arange(-3, 4, dtype=np.int64)

    diag_r = np.diag(Rt)[:, None]
    f = diag_r * (vals[None, :] ** 2) + mu * np.abs(vals)[None, :]
    if t < model.n_periods - 1:
        f -= model.ret[t][:, None] * vals[None, :]
    f += model.sc[t][:, None] * np.maximum(-vals[None, :], 0)
    f += float(model.interest[0]) * vals[None, :]
    if t == 0 or t == model.n_periods - 1:
        f += model.tc[t][:, None] * np.abs(vals)[None, :]
    if 1 <= t <= model.n_periods - 2:
        l_prev = L[t - 1][:, None]
        s_prev = S[t - 1][:, None]
        f += model.tc[t][:, None] * (
            np.abs(np.maximum(vals[None, :], 0) - l_prev)
            + np.abs(np.maximum(-vals[None, :], 0) - s_prev)
            - l_prev - s_prev
        )
    if t + 1 <= model.n_periods - 2:
        l_next = L[t + 1][:, None]
        s_next = S[t + 1][:, None]
        f += model.tc[t + 1][:, None] * (
            np.abs(l_next - np.maximum(vals[None, :], 0))
            + np.abs(s_next - np.maximum(-vals[None, :], 0))
            - l_next - s_next
        )
    f -= diag_r * (vals[None, :] ** 2)

    W = np.zeros((A_count, 3), dtype=float)
    C = np.zeros(A_count, dtype=float)
    coefs = []
    for i in range(A_count):
        best = None
        for w, c, v, d in _SIGNED_VARIANTS:
            gt = f[i][v + 3].astype(float)
            sign_d = (-1) ** (3 - int(_CODES[d].sum()))
            co = _moebius(np.where(np.arange(8) == d, 0.0, gt))
            gd = -co[(0, 1, 2)] / sign_d
            margin = gd - gt[d]
            if best is None or margin > best[0]:
                best = (margin, w, c, _moebius(np.where(np.arange(8) == d, gd, gt)))
        assert best is not None
        W[i], C[i] = best[1], best[2]
        coefs.append(best[3])

    M = np.zeros((A_count, 3 * A_count), dtype=float)
    for i in range(A_count):
        M[i, 3 * i : 3 * i + 3] = W[i]
    Q = M.T @ Rt @ M
    lin = np.diag(Q).copy() + 2.0 * (C @ Rt @ M)
    for i in range(A_count):
        co = coefs[i]
        for j in range(3):
            lin[3 * i + j] += co[(j,)]
        for a, b in ((0, 1), (0, 2), (1, 2)):
            Q[3 * i + a, 3 * i + b] += 0.5 * co[(a, b)]
            Q[3 * i + b, 3 * i + a] += 0.5 * co[(a, b)]
    return lin, Q, W, C


def build_signed_day_bqm(
    model: qt.PortfolioModel,
    rs_sym: np.ndarray,
    L: np.ndarray,
    S: np.ndarray,
    t: int,
    mu: float,
    max_edges: int = 25_000,
) -> tuple[dimod.BinaryQuadraticModel, np.ndarray, np.ndarray]:
    """Build the 3A-variable signed 3-bit BQM for trading day ``t`` in <0.05s via C++ vectors."""
    lin, Q, W, C = _day_signed_qubo_matrices(model, rs_sym, L, S, t, mu)
    rows, cols = np.triu_indices(len(lin), k=1)
    q_vals = 2.0 * Q[rows, cols]
    abs_q = np.abs(q_vals)
    if len(q_vals) > max_edges:
        thresh = float(np.partition(abs_q, -max_edges)[-max_edges])
        nz = np.flatnonzero(abs_q >= max(1e-12, thresh))
    else:
        nz = np.flatnonzero(abs_q > 1e-12)
    bqm = dimod.BinaryQuadraticModel.from_numpy_vectors(
        lin,
        (rows[nz], cols[nz], q_vals[nz]),
        0.0,
        dimod.BINARY,
    )
    bqm.normalize()
    return bqm, W, C


def build_full_horizon_signed_bqm(
    model: qt.PortfolioModel,
    rs_sym: np.ndarray,
    active_days: list[int],
    mu: float,
    max_edges_per_day: int = 12_000,
) -> tuple[dimod.BinaryQuadraticModel, list[np.ndarray], list[np.ndarray]]:
    """Build full multi-period 3-bit signed BQM across ``active_days`` with inter-day rebalancing."""
    A_count = len(model.symbols)
    n_days = len(active_days)
    n_day_vars = 3 * A_count
    total_vars = n_days * n_day_vars
    L_zero = np.zeros((model.n_periods, A_count), dtype=np.int64)
    S_zero = np.zeros((model.n_periods, A_count), dtype=np.int64)

    lin_all = np.zeros(total_vars, dtype=float)
    row_chunks, col_chunks, val_chunks = [], [], []
    W_list, C_list = [], []
    r_tri, c_tri = np.triu_indices(n_day_vars, k=1)

    for d_idx, t in enumerate(active_days):
        offset = d_idx * n_day_vars
        lin_t, Q_t, W_t, C_t = _day_signed_qubo_matrices(model, rs_sym, L_zero, S_zero, t, mu)
        lin_all[offset : offset + n_day_vars] = lin_t
        W_list.append(W_t)
        C_list.append(C_t)

        q_vals = 2.0 * Q_t[r_tri, c_tri]
        abs_q = np.abs(q_vals)
        if len(q_vals) > max_edges_per_day:
            thresh = float(np.partition(abs_q, -max_edges_per_day)[-max_edges_per_day])
            nz = np.flatnonzero(abs_q >= max(1e-12, thresh))
        else:
            nz = np.flatnonzero(abs_q > 1e-12)
        row_chunks.append(r_tri[nz] + offset)
        col_chunks.append(c_tri[nz] + offset)
        val_chunks.append(q_vals[nz])

        if d_idx > 0 and 1 <= t <= model.n_periods - 2:
            prev_offset = (d_idx - 1) * n_day_vars
            W_prev = W_list[d_idx - 1]
            tc_scale = model.tc[t].astype(float) / float(model.ub)
            r_inter, c_inter, v_inter = [], [], []
            for i in range(A_count):
                for j1 in range(3):
                    for j2 in range(3):
                        coup = -2.0 * tc_scale[i] * W_prev[i, j1] * W_t[i, j2]
                        if abs(coup) > 1e-12:
                            r_inter.append(prev_offset + 3 * i + j1)
                            c_inter.append(offset + 3 * i + j2)
                            v_inter.append(coup)
            if r_inter:
                row_chunks.append(np.array(r_inter, dtype=np.int64))
                col_chunks.append(np.array(c_inter, dtype=np.int64))
                val_chunks.append(np.array(v_inter, dtype=float))

    rows_all = np.concatenate(row_chunks) if row_chunks else np.zeros(0, dtype=np.int64)
    cols_all = np.concatenate(col_chunks) if col_chunks else np.zeros(0, dtype=np.int64)
    vals_all = np.concatenate(val_chunks) if val_chunks else np.zeros(0, dtype=float)
    bqm = dimod.BinaryQuadraticModel.from_numpy_vectors(
        lin_all,
        (rows_all, cols_all, vals_all),
        0.0,
        dimod.BINARY,
    )
    bqm.normalize()
    return bqm, W_list, C_list


def decode_signed_day(bits: np.ndarray, W: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Decode bitstrings (K, 3A) -> net integer positions (K, A) in [-3, 3]."""
    A_count = len(C)
    reshaped = bits.reshape(len(bits), A_count, 3)
    return np.einsum("kaj,aj->ka", reshaped, W).round().astype(np.int64) + C.round().astype(np.int64)


def repair_fast_portfolio(
    model: qt.PortfolioModel,
    rs_sym: np.ndarray,
    L: np.ndarray,
    S: np.ndarray,
    days_to_check: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized net-position feasibility repair enforcing budget B and capital C per day."""
    T, ub = model.n_periods, model.ub
    max_cash = (1 << model.cash_slack_bits) - 1
    v = np.clip(L - S, -ub, ub)
    L, S = np.maximum(v, 0).copy(), np.maximum(-v, 0).copy()
    days = range(T) if days_to_check is None else days_to_check
    for t in days:
        while True:
            vt = L[t] - S[t]
            units = int(np.abs(vt).sum())
            net = int(vt.sum())
            too_many = units > model.budget
            too_long = net > model.capital
            too_short = net < model.capital - max_cash
            if not (too_many or too_long or too_short):
                break
            held = np.flatnonzero(vt != 0)
            if too_long:
                held = held[vt[held] > 0]
            elif too_short:
                held = held[vt[held] < 0]
            if len(held) == 0:
                break
            V_cands = np.repeat(vt[None, :], len(held), axis=0)
            for k_idx, asset_i in enumerate(held):
                V_cands[k_idx, asset_i] -= int(np.sign(vt[asset_i]))
            c_cands = day_asset_costs(model, rs_sym, L, S, t, V_cands)
            best_k = int(np.argmin(c_cands))
            best_i = int(held[best_k])
            nv = int(vt[best_i] - np.sign(vt[best_i]))
            L[t, best_i], S[t, best_i] = max(nv, 0), max(-nv, 0)
    return L, S


# ---------------------------------------------------------------------------
# ProgressivePCE / PCE Ensemble Runner (Divi components unchanged)
# ---------------------------------------------------------------------------


def make_encoding(encoding_name: str):
    """Map encoding CLI string ('dense' or 'poly') to Divi's Pauli-correlation encoding."""
    name = encoding_name.strip().lower()
    if name == "dense":
        return DenseEncoding()
    if name == "poly":
        return PolyEncoding()
    raise ValueError(f"Unsupported encoding {encoding_name!r}; choose 'dense' or 'poly'.")


def _make_qnspsa_metric(metric_name: str):
    """Map metric CLI string to Divi's MetricEstimator for QNSPSAOptimizer."""
    name = metric_name.strip().lower().replace("-", "_")
    if name == "stochastic_fidelity":
        return StochasticFidelityMetricEstimator()
    if name == "fubini_study":
        return FubiniStudyMetricEstimator()
    if name == "pullback":
        return PullbackMetricEstimator()
    raise ValueError(
        f"Unsupported QNSPSA metric {metric_name!r}; "
        "choose 'stochastic_fidelity', 'fubini_study', or 'pullback'."
    )


def resolve_max_iterations(
    optimizer_name: str,
    max_iterations: int | None,
    mc_iterations: int,
) -> int:
    """Resolve effective max_iterations for the selected optimizer."""
    if max_iterations is not None:
        return max_iterations
    if optimizer_name == "montecarlo":
        return mc_iterations
    if optimizer_name == "l_bfgs_b":
        return LBFGSB_ITERATIONS
    if optimizer_name == "qnspsa":
        return QNSPSA_ITERATIONS
    raise ValueError(f"Unsupported optimizer {optimizer_name!r}")


def make_optimizer(
    optimizer_name: str,
    *,
    mc_population: int,
    mc_best_sets: int,
    qnspsa_kwargs: dict[str, Any] | None = None,
):
    """Instantiate a Divi optimizer ('l_bfgs_b', 'qnspsa', or 'montecarlo')."""
    if optimizer_name == "montecarlo":
        return MonteCarloOptimizer(population_size=mc_population, n_best_sets=mc_best_sets)
    if optimizer_name == "l_bfgs_b":
        return ScipyOptimizer(method=ScipyMethod.L_BFGS_B)
    if optimizer_name == "qnspsa":
        cfg = dict(qnspsa_kwargs or {})
        metric_name = cfg.pop("metric", "stochastic_fidelity")
        max_step_norm = cfg.get("max_step_norm", QNSPSA_MAX_STEP_NORM)
        if max_step_norm is not None and max_step_norm <= 0:
            cfg["max_step_norm"] = None
        return QNSPSAOptimizer(
            metric_estimator=_make_qnspsa_metric(metric_name),
            **cfg,
        )
    raise ValueError(
        f"Unsupported optimizer {optimizer_name!r}; choose 'l_bfgs_b', 'qnspsa', or 'montecarlo'."
    )


def run_partitioned_bqm(
    bqm: dimod.BinaryQuadraticModel,
    *,
    routine: str,
    encoding_name: str,
    cluster_size: int,
    n_layers: int,
    optimizer_name: str,
    max_iterations: int | None,
    mc_population: int,
    mc_best_sets: int,
    mc_iterations: int,
    qnspsa_kwargs: dict[str, Any] | None,
    initial_alpha: float,
    threshold: float,
    max_steps: int,
    backend,
    seed: int,
) -> PartitioningProgramEnsemble:
    """Partition ``bqm`` with CommunityDecomposer and solve via ProgressivePCE or PCE."""
    problem = BinaryOptimizationProblem(
        bqm,
        decomposer=CommunityDecomposer(
            QUBOPartitioningConfig(
                max_n_variables_per_cluster=cluster_size,
                method="modularity",
                seed=seed,
            )
        ),
        composer=hybrid.SplatComposer(),
        local_search=True,
    )
    encoding = make_encoding(encoding_name)
    optimizer = make_optimizer(
        optimizer_name,
        mc_population=mc_population,
        mc_best_sets=mc_best_sets,
        qnspsa_kwargs=qnspsa_kwargs,
    )
    eff_max_iterations = resolve_max_iterations(optimizer_name, max_iterations, mc_iterations)
    extra_kwargs: dict[str, Any] = {"encoding": encoding, "seed": seed}
    if routine == "progressive_pce":
        extra_kwargs.update({
            "initial_alpha": initial_alpha,
            "threshold": threshold,
            "max_steps": max_steps,
            "max_alpha": MAX_ALPHA,
        })
    elif routine == "pce":
        extra_kwargs["objective"] = SoftObjective(alpha=initial_alpha)
    else:
        raise ValueError(f"Unsupported routine {routine!r}")

    ensemble = PartitioningProgramEnsemble(
        problem=problem,
        quantum_routine=routine,
        n_layers=n_layers,
        optimizer=optimizer,
        max_iterations=eff_max_iterations,
        backend=backend,
        **extra_kwargs,
    )
    ensemble.run()
    return ensemble


# ---------------------------------------------------------------------------
# Approach A (Per-Day Signed 3-Bit Community PCE) & Approach B (Full Horizon)
# ---------------------------------------------------------------------------


def solve_approach_a(
    model: qt.PortfolioModel,
    *,
    routine: str,
    encoding_name: str,
    cluster_size: int,
    n_layers: int,
    optimizer_name: str,
    max_iterations: int | None,
    mc_population: int,
    mc_best_sets: int,
    mc_iterations: int,
    qnspsa_kwargs: dict[str, Any] | None,
    initial_alpha: float,
    threshold: float,
    max_steps: int,
    days_limit: int | None,
    use_cloud: bool,
    shots: int,
    seed: int,
    deadline: float,
) -> dict[str, Any]:
    """Approach A: Per-Day 3-Bit Signed Net-Position Community-Partitioned ProgressivePCE.

    Starts from scratch (all zeros) with no classical baseline warm start and no
    1/2-unit classical polishing.
    """
    T, A_count = model.n_periods, len(model.symbols)
    R = model.risk.astype(float)
    rs_sym = 0.5 * (R + R.transpose(0, 2, 1))

    # Start from scratch (all-zero portfolio).
    L = np.zeros((T, A_count), dtype=np.int64)
    S = np.zeros((T, A_count), dtype=np.int64)

    active_days = list(range(max(1, T - 1)))
    if days_limit is not None and days_limit < len(active_days):
        idx = np.linspace(0, len(active_days) - 1, days_limit, dtype=int)
        active_days = sorted({active_days[i] for i in idx})

    unit_scale = float(np.median(np.abs(model.ret[: max(1, T - 1)]))) or 100.0
    mu = 0.65 * unit_scale

    for t in active_days:
        if time.time() >= deadline:
            break
        bqm, W, C = build_signed_day_bqm(model, rs_sym, L, S, t, mu=mu)
        backend = make_backend(use_cloud=use_cloud, shots=shots)
        ensemble = run_partitioned_bqm(
            bqm,
            routine=routine,
            encoding_name=encoding_name,
            cluster_size=cluster_size,
            n_layers=n_layers,
            optimizer_name=optimizer_name,
            max_iterations=max_iterations,
            mc_population=mc_population,
            mc_best_sets=mc_best_sets,
            mc_iterations=mc_iterations,
            qnspsa_kwargs=qnspsa_kwargs,
            initial_alpha=initial_alpha,
            threshold=threshold,
            max_steps=max_steps,
            backend=backend,
            seed=seed + t,
        )

        tops = ensemble.get_top_solutions(
            n=TOP_SOLUTIONS,
            strategy=BeamSearchStrategy(
                beam_width=BEAM_WIDTH,
                n_partition_candidates=N_PARTITION_CANDIDATES,
            ),
        )
        var_order = list(bqm.variables)
        cand_bits = np.zeros((len(tops), 3 * A_count), dtype=np.int64)
        for k_idx, (sol, _) in enumerate(tops):
            cand_bits[k_idx, var_order] = np.asarray(sol, dtype=np.int64)
        V_cands = decode_signed_day(cand_bits, W, C)

        best_day_L, best_day_S = L.copy(), S.copy()
        best_day_obj = int(model.score_arrays(L, S).objective)
        for k_idx in range(len(V_cands)):
            L_try, S_try = L.copy(), S.copy()
            v_k = V_cands[k_idx]
            L_try[t] = np.maximum(v_k, 0)
            S_try[t] = np.maximum(-v_k, 0)
            L_try, S_try = repair_fast_portfolio(model, rs_sym, L_try, S_try, days_to_check=[t])
            sc_try = model.score_arrays(L_try, S_try)
            if sc_try.feasible and int(sc_try.objective) < best_day_obj:
                best_day_obj = int(sc_try.objective)
                best_day_L, best_day_S = L_try, S_try
        L, S = best_day_L, best_day_S

    L, S = repair_fast_portfolio(model, rs_sym, L, S)
    final_pos = model.to_positions(L, S)
    final_score = model.score(final_pos)

    return {
        "approach": "A",
        "encoding": encoding_name,
        "seed": seed,
        "objective": int(final_score.objective),
        "feasible": bool(final_score.feasible),
        "positions": final_pos,
    }


def solve_approach_b(
    model: qt.PortfolioModel,
    *,
    routine: str,
    encoding_name: str,
    cluster_size: int,
    n_layers: int,
    optimizer_name: str,
    max_iterations: int | None,
    mc_population: int,
    mc_best_sets: int,
    mc_iterations: int,
    qnspsa_kwargs: dict[str, Any] | None,
    initial_alpha: float,
    threshold: float,
    max_steps: int,
    days_limit: int | None,
    use_cloud: bool,
    shots: int,
    seed: int,
    deadline: float,
) -> dict[str, Any]:
    """Approach B: Full-Horizon Multi-Period 3-Bit Signed Community-Partitioned ProgressivePCE.

    Starts from scratch (empty portfolio) with no classical baseline warm start and no
    1/2-unit classical polishing.
    """
    T, A_count = model.n_periods, len(model.symbols)
    R = model.risk.astype(float)
    rs_sym = 0.5 * (R + R.transpose(0, 2, 1))

    active_days = list(range(max(1, T - 1)))
    if days_limit is not None and days_limit < len(active_days):
        idx = np.linspace(0, len(active_days) - 1, days_limit, dtype=int)
        active_days = sorted({active_days[i] for i in idx})

    # Start from scratch (empty feasible portfolio).
    best_pos: qt.Positions = {}
    best_sc = model.score(best_pos)

    if time.time() >= deadline:
        return {
            "approach": "B",
            "encoding": encoding_name,
            "seed": seed,
            "objective": int(best_sc.objective),
            "feasible": bool(best_sc.feasible),
            "positions": best_pos,
        }

    unit_scale = float(np.median(np.abs(model.ret[: max(1, T - 1)]))) or 100.0
    mu = 0.65 * unit_scale
    bqm, W_list, C_list = build_full_horizon_signed_bqm(model, rs_sym, active_days, mu=mu)

    backend = make_backend(use_cloud=use_cloud, shots=shots)
    ensemble = run_partitioned_bqm(
        bqm,
        routine=routine,
        encoding_name=encoding_name,
        cluster_size=cluster_size,
        n_layers=n_layers,
        optimizer_name=optimizer_name,
        max_iterations=max_iterations,
        mc_population=mc_population,
        mc_best_sets=mc_best_sets,
        mc_iterations=mc_iterations,
        qnspsa_kwargs=qnspsa_kwargs,
        initial_alpha=initial_alpha,
        threshold=threshold,
        max_steps=max_steps,
        backend=backend,
        seed=seed,
    )
    tops = ensemble.get_top_solutions(
        n=TOP_SOLUTIONS,
        strategy=BeamSearchStrategy(
            beam_width=BEAM_WIDTH,
            n_partition_candidates=N_PARTITION_CANDIDATES,
        ),
    )
    n_day_vars = 3 * A_count
    var_order = list(bqm.variables)
    cand_bits = np.zeros((len(tops), len(active_days) * n_day_vars), dtype=np.int64)
    for k_idx, (sol, _) in enumerate(tops):
        cand_bits[k_idx, var_order] = np.asarray(sol, dtype=np.int64)

    for idx_s in range(len(tops)):
        L_raw = np.zeros((T, A_count), dtype=np.int64)
        S_raw = np.zeros((T, A_count), dtype=np.int64)
        for d_idx, t in enumerate(active_days):
            day_slice = cand_bits[idx_s, d_idx * n_day_vars : (d_idx + 1) * n_day_vars][None, :]
            v_day = decode_signed_day(day_slice, W_list[d_idx], C_list[d_idx])[0]
            L_raw[t] = np.maximum(v_day, 0)
            S_raw[t] = np.maximum(-v_day, 0)
        L_rep, S_rep = repair_fast_portfolio(model, rs_sym, L_raw, S_raw)
        rep_pos = model.to_positions(L_rep, S_rep)
        rep_sc = model.score(rep_pos)
        if rep_sc.feasible and int(rep_sc.objective) < int(best_sc.objective):
            best_pos, best_sc = rep_pos, rep_sc

    return {
        "approach": "B",
        "encoding": encoding_name,
        "seed": seed,
        "objective": int(best_sc.objective),
        "feasible": bool(best_sc.feasible),
        "positions": best_pos,
    }


# ---------------------------------------------------------------------------
# CLI Parser & Main Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Define CLI arguments with AUTORUNNER_* / SOLVER2_* environment variable fallbacks."""
    p = argparse.ArgumentParser(
        description="Portfolio optimization solver4.py (quantum-focused solver3.py without classical baseline or 1/2-unit polish)."
    )
    p.add_argument("--instance", default=os.environ.get("AUTORUNNER_INSTANCE", "po_a200_t10_orig"))
    p.add_argument("--instance-dir", default=os.environ.get("AUTORUNNER_INSTANCE_DIR"))
    p.add_argument("--assets", type=int, default=int(os.environ["AUTORUNNER_ASSETS"]) if os.environ.get("AUTORUNNER_ASSETS") else None)
    p.add_argument("--days", type=int, default=int(os.environ["AUTORUNNER_DAYS"]) if os.environ.get("AUTORUNNER_DAYS") else None)
    p.add_argument("--lambda", dest="lam", default=os.environ.get("AUTORUNNER_LAMBDA", "1e-4"))
    p.add_argument("--budget", type=int, default=int(os.environ.get("AUTORUNNER_BUDGET", "50")))
    p.add_argument("--cloud", type=_parse_bool, nargs="?", const=True, default=_parse_bool(os.environ.get("AUTORUNNER_CLOUD", "false")))
    p.add_argument("--solver-seed", type=int, default=int(os.environ["AUTORUNNER_SOLVER_SEED"]) if os.environ.get("AUTORUNNER_SOLVER_SEED") else None)

    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Multiple RNG seeds (default: single seed [1]).")
    p.add_argument("--approach", choices=["A", "B", "both"], default=os.environ.get("SOLVER2_APPROACH", "A"))
    p.add_argument("--encoding", choices=["dense", "poly", "both"], default=os.environ.get("SOLVER2_ENCODING", "dense"))
    p.add_argument("--routine", choices=["progressive_pce", "pce"], default=os.environ.get("SOLVER2_ROUTINE", "progressive_pce"))
    p.add_argument("--cluster-size-a", type=int, default=CLUSTER_SIZE_A)
    p.add_argument("--cluster-size-b", type=int, default=CLUSTER_SIZE_B)
    p.add_argument("--days-limit", type=int, default=None)
    p.add_argument("--time-limit-minutes", type=float, default=TIME_LIMIT_MINUTES)
    p.add_argument("--n-layers", type=int, default=N_LAYERS)
    p.add_argument("--shots", type=int, default=SHOTS)
    p.add_argument(
        "--optimizer",
        type=_parse_optimizer,
        choices=["l_bfgs_b", "qnspsa", "montecarlo"],
        default=_parse_optimizer(os.environ.get("SOLVER4_OPTIMIZER", DEFAULT_OPTIMIZER)),
        help="Divi optimizer to use: 'l_bfgs_b', 'qnspsa', or 'montecarlo' (default: montecarlo).",
    )
    p.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Max iterations per ProgressivePCE step (or PCE run). Defaults to --mc-iterations for montecarlo, 15 for l_bfgs_b/qnspsa.",
    )
    p.add_argument("--mc-population", type=int, default=MC_POPULATION)
    p.add_argument("--mc-best-sets", type=int, default=MC_BEST_SETS)
    p.add_argument("--mc-iterations", type=int, default=MC_ITERATIONS)
    p.add_argument(
        "--qnspsa-learning-rate",
        type=float,
        default=None,
        help="QNSPSA learning-rate gain numerator `a` (default: None -> auto-calibrate).",
    )
    p.add_argument("--qnspsa-c", type=float, default=QNSPSA_C, help="QNSPSA perturbation gain numerator `c` (default: 0.2).")
    p.add_argument("--qnspsa-alpha", type=float, default=QNSPSA_ALPHA, help="QNSPSA learning-rate decay exponent (default: 0.602).")
    p.add_argument("--qnspsa-gamma", type=float, default=QNSPSA_GAMMA, help="QNSPSA perturbation decay exponent (default: 0.101).")
    p.add_argument("--qnspsa-A", dest="qnspsa_A", type=float, default=None, help="QNSPSA stability constant `A` (default: 0.1 * max_iterations).")
    p.add_argument("--qnspsa-regularization", type=float, default=QNSPSA_REGULARIZATION, help="QNSPSA metric shift `beta` (default: 1e-3).")
    p.add_argument("--qnspsa-resamplings", type=int, default=QNSPSA_RESAMPLINGS, help="QNSPSA gradient/metric resamplings per step (default: 1).")
    p.add_argument("--qnspsa-blocking", type=_parse_bool, nargs="?", const=True, default=False, help="Enable QNSPSA look-ahead step blocking (default: false).")
    p.add_argument("--qnspsa-allowed-increase", type=float, default=None, help="QNSPSA max allowed loss increase when blocking is enabled (default: auto-calibrate).")
    p.add_argument("--qnspsa-exact-loss", type=_parse_bool, nargs="?", const=True, default=False, help="Spend 1 extra eval per QNSPSA step for exact f(theta) tracking (default: false).")
    p.add_argument("--qnspsa-calibration-steps", type=int, default=QNSPSA_CALIBRATION_STEPS, help="QNSPSA random directions used when auto-calibrating (default: 25).")
    p.add_argument(
        "--qnspsa-max-step-norm",
        type=float,
        default=QNSPSA_MAX_STEP_NORM,
        help="QNSPSA trust-region cap on natural-gradient update norm; pass <= 0 to disable (default: 2*pi/10 ~= 0.6283).",
    )
    p.add_argument(
        "--qnspsa-metric",
        choices=["stochastic_fidelity", "fubini_study", "pullback"],
        default="stochastic_fidelity",
        help="QNSPSA metric estimator (default: stochastic_fidelity).",
    )
    p.add_argument("--initial-alpha", type=float, default=INITIAL_ALPHA)
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--allow-all-sizes", action="store_true")
    p.add_argument("--aggregate-only", type=Path, default=None)
    return p


SOLUTIONS_DIR = Path("solutions2")


def resolve_solution_path(instance_arg: str, base_name: str, budget: int, lam: str) -> Path:
    """Compute output `.sol` path inside `solutions2/`."""
    if re.search(r"_b\d+_l", instance_arg):
        filename = f"{Path(instance_arg).name}.sol"
    else:
        lam_tag = lam.replace("-0", "-").replace("+0", "+")
        filename = f"{base_name}_b{budget:03d}_l{lam_tag}.sol"
    return SOLUTIONS_DIR / filename


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: load instance, run quantum solver(s) from scratch, write `.sol`."""
    args = build_arg_parser().parse_args(argv)

    if args.aggregate_only is not None:
        return 0

    t_start = time.time()
    deadline = t_start + args.time_limit_minutes * 60.0
    instance_dir = Path(args.instance_dir) if args.instance_dir else None
    base_name = resolve_base_name(args.instance, instance_dir)

    approaches = ["A", "B"] if args.approach == "both" else [args.approach]
    encodings = ["dense", "poly"] if args.encoding == "both" else [args.encoding]
    if args.seeds is not None:
        seeds_to_run = tuple(args.seeds)
    elif args.solver_seed is not None:
        seeds_to_run = (args.solver_seed,)
    else:
        seeds_to_run = SEEDS

    inst = load_instance_from_folder(instance_dir, base_name)
    if not args.allow_all_sizes and inst.n_assets not in ALLOWED_ASSET_SIZES:
        raise ValueError(
            f"Unsupported asset size {inst.n_assets} in {base_name}. Pass --allow-all-sizes to override."
        )

    model = qt.PortfolioModel(inst, budget=args.budget, lam=args.lam)
    qnspsa_kwargs: dict[str, Any] = {
        "learning_rate": args.qnspsa_learning_rate,
        "c": args.qnspsa_c,
        "alpha": args.qnspsa_alpha,
        "gamma": args.qnspsa_gamma,
        "A": args.qnspsa_A,
        "regularization": args.qnspsa_regularization,
        "resamplings": args.qnspsa_resamplings,
        "blocking": bool(args.qnspsa_blocking),
        "allowed_increase": args.qnspsa_allowed_increase,
        "exact_loss": bool(args.qnspsa_exact_loss),
        "calibration_steps": args.qnspsa_calibration_steps,
        "max_step_norm": args.qnspsa_max_step_norm,
        "metric": args.qnspsa_metric,
    }
    eff_max_iterations = resolve_max_iterations(args.optimizer, args.max_iterations, args.mc_iterations)

    exp_runs: list[dict[str, Any]] = []
    for seed in seeds_to_run:
        for app in approaches:
            for enc in encodings:
                if app == "A":
                    res = solve_approach_a(
                        model,
                        routine=args.routine,
                        encoding_name=enc,
                        cluster_size=args.cluster_size_a,
                        n_layers=args.n_layers,
                        optimizer_name=args.optimizer,
                        max_iterations=args.max_iterations,
                        mc_population=args.mc_population,
                        mc_best_sets=args.mc_best_sets,
                        mc_iterations=args.mc_iterations,
                        qnspsa_kwargs=qnspsa_kwargs,
                        initial_alpha=args.initial_alpha,
                        threshold=args.threshold,
                        max_steps=args.max_steps,
                        days_limit=args.days_limit,
                        use_cloud=bool(args.cloud),
                        shots=args.shots,
                        seed=seed,
                        deadline=deadline,
                    )
                else:
                    res = solve_approach_b(
                        model,
                        routine=args.routine,
                        encoding_name=enc,
                        cluster_size=args.cluster_size_b,
                        n_layers=args.n_layers,
                        optimizer_name=args.optimizer,
                        max_iterations=args.max_iterations,
                        mc_population=args.mc_population,
                        mc_best_sets=args.mc_best_sets,
                        mc_iterations=args.mc_iterations,
                        qnspsa_kwargs=qnspsa_kwargs,
                        initial_alpha=args.initial_alpha,
                        threshold=args.threshold,
                        max_steps=args.max_steps,
                        days_limit=args.days_limit,
                        use_cloud=bool(args.cloud),
                        shots=args.shots,
                        seed=seed,
                        deadline=deadline,
                    )
                exp_runs.append(res)

    best_run = min(exp_runs, key=lambda r: (0 if r["feasible"] else 1, r["objective"]))
    if best_run["feasible"]:
        best_positions = best_run["positions"]
        final_obj = best_run["objective"]
        chosen = f"quantum ({best_run['approach']})"
    else:
        best_positions = {}
        final_obj = int(model.score(best_positions).objective)
        chosen = "empty (infeasible fallback)"

    print(
        "AUTORUNNER_RESULT:",
        json.dumps(
            {
                "score": final_obj,
                "chosen": chosen,
                "optimizer": args.optimizer,
                "max_iterations": eff_max_iterations,
                "n_layers": args.n_layers,
                "quantum": {f"{r['approach']}-{r['encoding']}-s{r['seed']}": r["objective"] for r in exp_runs},
            }
        ),
    )

    sol_path = resolve_solution_path(args.instance, base_name, args.budget, args.lam)
    sol_path.parent.mkdir(parents=True, exist_ok=True)
    model.write_solution(
        sol_path,
        best_positions,
        comment=(
            f"solver4.py ({best_run['approach']}-{best_run['encoding']}, {args.routine}, "
            f"optimizer={args.optimizer}, max_iter={eff_max_iterations}, n_layers={args.n_layers})"
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
