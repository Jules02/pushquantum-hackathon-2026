# Which backend for how many qubits?

A Statevector simulation can run on your own computer (local CPU), on Qoro's CPU or on Qoro's
GPU. Your computer has no waiting time but becomes slow first. Qoro is faster for large circuits
but adds a few seconds per job and costs credits.

This folder measures all three with the same circuit. You run it, read two limits off the plots,
and write them in `backend_selector.py`, which then chooses the backend from the number of qubits.

| File | Purpose |
|---|---|
| `run_statevector.py` | Runs the circuit with more and more qubits and stores the times |
| `plot_statevector.py` | Plots the stored times and credits |
| `backend_selector.py` | Holds your two limits and chooses the backend |
| `../example_backend.py` | Example: one problem on each backend |

## The problem

The circuit solves a QUBO (quadratic unconstrained binary optimisation) problem with $n$ variables:

$$\min_x \; E(x) = x^T Q\, x, \qquad x \in \{0, 1\}^n$$

$Q$ is a symmetric matrix with random entries between -1 and 1. The problem was chosen only to
measure times, so its solution has no meaning:

- it exists for any $n$, and one variable is one qubit;
- the seed is fixed, so everyone gets the same $Q$ at a given $n$;
- every variable is coupled to every other one, which gives the largest number of gates.

## The QAOA circuit

With $x_i = (1 - z_i)/2$ and $z_i = \pm 1$, the energy becomes that of a set of coupled spins:

$$E = \text{const} + \sum_i h_i z_i + \sum_{i<j} J_{ij} z_i z_j, \qquad
h_i = -\tfrac{1}{2}\sum_j Q_{ij}, \quad J_{ij} = \tfrac{1}{2} Q_{ij}$$

QAOA (quantum approximate optimisation algorithm) starts from an equal superposition of all $x$ (a
Hadamard gate on each qubit) and repeats two steps $p$ times:

1. **Cost:** $e^{-i\gamma H_C}$, where $H_C$ is $E$ with each $z_i$ replaced by the Pauli operator
   $Z_i$. It needs one RZZ gate per pair of qubits, $n(n-1)/2$ in total, and one RZ gate per qubit.
2. **Mixer:** $e^{-i\beta \sum_i X_i}$, one RX gate per qubit.

Properties of the circuit used here:

- **Layers:** $p = 2$, with $\gamma = 0.4, 0.6$ and $\beta = 0.5, 0.3$.
- **No optimisation:** a full QAOA run repeats the circuit many times to improve the angles. Here
  the angles are fixed, and each circuit is evaluated once.
- **Circuits per execution:** 1 by default. `N_CIRCUITS` in `run_statevector.py` sends more of them
  together, as an optimiser does, each with slightly different angles.
- **Output:** the expectation value of every $Z_i$ and $Z_i Z_j$, which together give the mean energy.

A statevector has $2^n$ complex amplitudes of 16 bytes, so each extra qubit doubles the memory and
at least doubles the time. At 30 qubits it takes 16 GiB.

## What to run

Run every command from the main folder of the repository, not from this one.

**1. Set up Python.** Any Python 3.12 environment works. Install the packages with:

```
pip install -r requirements.txt
```

For the two Qoro stages, create a file called `.env` in the main folder with your key:

```
QORO_API_KEY="your_api_key_here"
```

**2. Measure the three backends**, one at a time:

```
python backend_test/run_statevector.py local_cpu
python backend_test/run_statevector.py qoro_cpu
python backend_test/run_statevector.py qoro_gpu
```

| Stage | First size | Expected last size | Expected duration or cost |
|---|---|---|---|
| `local_cpu` | 15 | about 27, depends on your computer | about 11 min |
| `qoro_cpu` | 15 | 25 | about 2 credits |
| `qoro_gpu` | 20 | 31 | about 20 credits |

These numbers are estimates from earlier measurements on one laptop.

- Each size runs 3 times. The very first circuit of a stage is a warm-up and is not stored.
- A stage stops when one circuit takes longer than 60 s, when Qoro refuses the size, or when your
  computer has too little free memory. The last line printed says which one, and the largest size
  within the limit.
- If a stage is interrupted or ends with `ERROR`, run the same command again. It continues where it
  stopped.
- The local times depend on the computer, so measure `local_cpu` on yours. Close heavy programs first.
- Do not run other Qoro jobs at the same time. The credits are read from the drop in your balance.
- The settings are at the top of `run_statevector.py`: the time limit, the repeats, the number of
  layers and the number of circuits per execution (`N_CIRCUITS`).
- Time and credits grow in proportion to `N_CIRCUITS`. With 50, the three stages take about 9 hours
  on the local CPU and about 1,080 credits on Qoro. Results with different values are kept apart, so
  changing it does not affect earlier data.

**3. Plot the results:**

```
python backend_test/plot_statevector.py
```

**4. Choose the limits** and write them in `backend_selector.py`, as explained below.

**5. Try them** (the two Qoro circuits cost about 0.2 credits with the starting limits):

```
python example_backend.py
```

## What is stored

The measurements are not in the repository: the stages create `statevector.jsonl` in this folder, and
git ignores it because it contains your computer's name. Each execution adds one line. Times and
credits are totals over all the circuits sent together:

| Field | Meaning |
|---|---|
| `backend`, `n_qubits`, `repeat`, `n_layers` | What was executed |
| `n_circuits` | Circuits sent together; if missing, it was 1 |
| `run_s` | **Run time** (s): the simulation alone, as reported by the simulator. Locally it never exceeds the wall time |
| `wall_s` | **Wall time** (s): from sending the circuits to having their results, as on a stopwatch |
| `overhead_s` | `wall_s` - `run_s` (s): network, queue and download. It can be negative if Qoro runs several circuits at once |
| `credits` | Credits spent (Qoro only); empty if the balance could not be read |
| `energy` | Mean energy of the first circuit, the same on every backend at a given size, up to rounding |
| `status` | `ok`, `size_rejected` (Qoro refused the size) or `error` (any other failure) |
| `error` | The reason, if `status` is not `ok` |
| `job_id` | Qoro's identifier of the job |
| `utc`, `host`, `divi`, `maestro` | Date, computer name and package versions |

## What is plotted

The figures are saved in `figures/` as `.png` and `.pdf`. Those in the repository were measured on
one laptop, and plotting your own data replaces them. Only executions with status `ok` and the
current `N_CIRCUITS` are drawn, and all vertical axes are logarithmic. Marks are averages over the
repeats and error bars are standard deviations; many are smaller than the marks.

**`statevector_time`**

- *Run time per circuit* (left): the total run time divided by the number of circuits.
- *Wall time per circuit* (right): the total wall time divided by the number of circuits, which
  includes the waiting time. With one circuit per job, small circuits on Qoro all take about 1.7 s
  because they spend nearly all of it waiting.

**`statevector_credits`** (Qoro only)

- *Credits per circuit* (left): the total credits divided by the number of circuits.
- *Credits per second* (right): the total credits divided by the total run time. It is high for small circuits
  because every job costs at least 0.01 credits. The flat part at larger sizes is the real price.

## How to choose the limits

```python
N_CPU = 21   # local CPU up to this number of qubits
N_QORO = 25  # Qoro CPU up to this number of qubits, Qoro GPU above it
```

Use the right time plot (wall time), because it includes the waiting time.

- **`N_CPU`**: the last size before the local line crosses above the Qoro lines.
- **`N_QORO`**: the last size you want to send to Qoro CPU. It cannot be larger than the last size
  Qoro CPU accepts. Compare the credits too: if Qoro GPU is as fast and not more expensive, set
  `N_QORO = N_CPU`, and Qoro CPU is never used.

The values above come from earlier measurements on one laptop. Qoro GPU accepts up to 31 qubits;
larger circuits are refused.

These limits hold for one circuit per job. A QAOA optimisation sends many circuits in each job and
waits only once, so Qoro becomes faster at smaller sizes. You can measure this with `N_CIRCUITS`, or
estimate it from the left plot. For $N$ circuits that run one after another:

- local: $N$ × run time
- Qoro: about 1.7 s + $N$ × run time

For example, with $N = 50$ Qoro CPU is faster from about 18 qubits instead of 22.

To use the choice in your own script, placed in the main folder:

```python
from backend_test.backend_selector import make_backend

backend = make_backend(n_qubits)  # pass it to Divi as backend=backend
```
