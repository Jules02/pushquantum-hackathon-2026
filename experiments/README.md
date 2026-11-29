# Experiments not used by the hand-in

Scripts kept for the record: dead ends, side tests and teammates' solvers. None of them
produced a file in `handin/`. Run them from the repository root
(`python experiments/<script>.py …`); each one puts the root on `sys.path`, so the shared
modules (`qoblib_tools`, `asset_groups`, `portfolio_compact`, …) still import.

| Script | What it was for | Outcome |
|---|---|---|
| `check_portfolio_compact.py` | Checks that the compact QUBO (`portfolio_compact.py`) is exact | Passes; the compact QUBO is used everywhere |
| `per_day_pce.py` | PCE on one day at a time on the compact (unary) QUBO | PCE fails on the unary encoding |
| `pce_signed_day.py` | PCE on a whole day in the signed 3-bit encoding | Still fails on whole days |
| `benchmark_groups.py` | First grid runner for the asset-group pipeline | Replaced by `grid_runs.py` |
| `lower_bound.py` | LP lower bound on the optimum, for a200/a400 (no BKV) | Not cited in the hand-in |
| `init_comp.py`, `run_init_comp.py` | QAOA/PCE initialisation comparison, through `auto_runner.py` (Hugo) | Results stay in `AutoData/` (not committed) |
| `solver1.py` | Partitioned QAOA as in notebook 01, through `auto_runner.py` (skoder09) | Baseline |
| `solver2.py`, `solver3.py` | PCE solvers for a200/a400 in the signed 3-bit encoding; `solver3.py` builds on `solver2.py` (skoder09) | Not used for hand-in files |
| `solver_partitioned_sa.py` | Asset/day block SA solver for `auto_runner.py` (Tim) | Overlaps with `asset_groups.py` |
| `tqa_vs_random.py`, `tqa_vs_random_a010.py`, `tqa_vs_random_a050.py`, `tqa_vs_random_cloud.py`, `plot_tqa_vs_random.py` | TQA vs random QAOA initialisation through `auto_worker.py`, locally and on Qoro's cloud; output in `AutoData/` (Hugo) | TQA ahead of random; not used for hand-in files |
| `fixed_tqa.py` | Deep (p = 30) fixed-angle TQA ramp as the block solver, no angle optimisation (Hugo) | Finds a050 block optima; not used for hand-in files |
| `quantum_reheat.py`, `bench_quantum_reheat.py`, `test_quantum_reheat.py` | QAOA-seeded SA reheat for `solver_partitioned_sa.py`, its paired ablation and tests (Tim); see below | Smoke-run output in `results/bench_smoke/` |
| `previous_init_comp/` | Earlier snapshot of the init comparison: an older `auto_runner.py`, `a200_execution.py` and its result JSON | Its `auto_runner.py` is the one the `tqa_vs_random*` scripts import |

Outputs from the early runs are in `results/early/`.

## Quantum reheat (optional, experimental)

Options of `solver_partitioned_sa.py`:

`--quantum-reheat {off,always,stuck}` (default `off`; off is the previous behaviour).

After the first SA stage of a block, a TQA-initialised QAOA is run on the block QUBO. Its
lowest-energy samples, picked greedily for Hamming diversity, replace the usual start states
of the following SA reheat stage (run at `--quantum-reheat-scale`). QAOA samples are also
scored as ordinary candidates and can become the incumbent.

**This is a heuristic restart distribution, not a sampler with detailed balance.** The QAOA
samples come from a finite-shot, finite-depth circuit, and neither their probabilities nor
the SA acceptance rule form a Markov chain with a known stationary distribution. Do not read
it as exact SA/PT or as evidence of quantum advantage. The ablation in
`bench_quantum_reheat.py` is the only evidence it helps.

It is skipped (and counted in `sa.quantum`) when:
- the block has fewer than `--quantum-min-qubits` (24) or more than `--quantum-max-qubits`
  (26) QUBO variables (3 per asset: use `--group-size 8`);
- `--quantum-budget` QAOA runs per seed are spent;
- the policy says the block is not stuck (`stuck`: no improvement after stage 1, or a
  plateau of near-minimal reads, or the same block failed to improve last time);
- `--reheats 0` or `--block-solver exact`.

Unchanged blocks reuse cached QAOA samples. Credits are 0 on the local simulator.
