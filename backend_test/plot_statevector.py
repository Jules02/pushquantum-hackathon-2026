"""
Plots of the Statevector execution times and credits against the number of qubits.

Reads the rows written by ``run_statevector.py`` and writes two figures to
``backend_test/figures/``, each as .png and .pdf: ``statevector_time`` and
``statevector_credits``.

Usage (from the repository root)::

    python backend_test/plot_statevector.py

Conventions
-----------
Values per circuit are the total of an execution divided by its number of
circuits (N_CIRCUITS in ``run_statevector.py``; only executions with the current
value are drawn). Marks are means over the repeats and error bars are standard
deviations (N - 1 in the denominator). A size with a single execution has no
error bar. Refused and failed executions are left out.

Blocks
------
1. Style   : colours, markers, labels and font size.
2. Data    : values per circuit, their mean and standard deviation at each size.
3. Figures : the time figure and the credits figure.
4. Main    : load the data and write the figures.
"""

# =============================================================================
# Imports
# =============================================================================

from collections.abc import Callable
from pathlib import Path

import matplotlib

# the figures are only written to files
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
from run_statevector import DATA_FILE, N_CIRCUITS, load_rows, stage_rows

# =============================================================================
# 1. Style
# =============================================================================

FIGURE_DIR = Path(__file__).resolve().parent / "figures"
FIGSIZE = (10, 5)  # inches
FONT_SIZE = 14  # pt

LABELS = {"local_cpu": "Local CPU", "qoro_cpu": "Qoro CPU", "qoro_gpu": "Qoro GPU"}
COLOURS = {"local_cpu": "tab:red", "qoro_cpu": "tab:blue", "qoro_gpu": "tab:green"}
# red and green look alike to colour-blind readers: the shape tells them apart
MARKERS = {"local_cpu": "o", "qoro_cpu": "s", "qoro_gpu": "^"}


# =============================================================================
# 2. Data
# =============================================================================


def per_circuit(row: dict, field: str) -> float:
    """
    Total of one execution divided by its number of circuits.

    Parameters
    ----------
    row : dict
        Row of one execution.
    field : str
        ``run_s`` (s), ``wall_s`` (s) or ``credits``.

    Returns
    -------
    value : float
        The quantity of one circuit, in the units of ``field``.
    """
    # rows written before N_CIRCUITS existed had one circuit
    return row[field] / row.get("n_circuits", 1)


def size_stats(
    rows: list[dict], value: Callable[[dict], float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mean and standard deviation of a quantity at each number of qubits.

    Parameters
    ----------
    rows : list[dict]
        Successful rows of one backend.
    value : Callable[[dict], float]
        Gives the quantity of one row, e.g. its run time (s).

    Returns
    -------
    n : np.ndarray, shape (n_sizes,)
        Numbers of qubits, ascending.
    mean : np.ndarray, shape (n_sizes,)
        Mean over the executions, in the units of ``value``.
    std : np.ndarray, shape (n_sizes,)
        Standard deviation, same units; NaN if there is a single execution.
    """
    n = np.array(sorted({r["n_qubits"] for r in rows}))
    groups = [[value(r) for r in rows if r["n_qubits"] == size] for size in n]
    mean = np.array([np.mean(g) for g in groups])
    std = np.array([np.std(g, ddof=1) if len(g) > 1 else np.nan for g in groups])
    return n, mean, std


# =============================================================================
# 3. Figures
# =============================================================================


def _plot_line(
    ax: plt.Axes,
    backend: str,
    n: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
    broken: bool = False,
) -> None:
    """Draw one backend with error bars; broken lines have open markers."""
    ax.errorbar(
        n,
        y,
        yerr=yerr,
        color=COLOURS[backend],
        marker=MARKERS[backend],
        markerfacecolor="white" if broken else COLOURS[backend],
        linestyle="--" if broken else "-",
        markersize=7,
        capsize=3,
        label=LABELS[backend],
    )


def _format_axis(ax: plt.Axes, title: str, ylabel: str) -> None:
    """Titles, logarithmic y axis and integer qubit ticks."""
    ax.set_title(title)
    ax.set_xlabel("Number of qubits")
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


def time_figure(data: dict[str, list[dict]]) -> plt.Figure:
    """
    Run time per circuit (left) and wall time per circuit (right).

    Parameters
    ----------
    data : dict[str, list[dict]]
        Successful rows of each backend.

    Returns
    -------
    fig : plt.Figure
        Times in s. The wall time also has the waiting time, so the local and
        Qoro lines cross on the right.
    """
    fig, (ax_run, ax_wall) = plt.subplots(1, 2, figsize=FIGSIZE)
    for backend, rows in data.items():
        n, run, run_std = size_stats(rows, lambda r: per_circuit(r, "run_s"))
        _, wall, wall_std = size_stats(rows, lambda r: per_circuit(r, "wall_s"))
        _plot_line(ax_run, backend, n, run, run_std)
        _plot_line(ax_wall, backend, n, wall, wall_std, broken=True)
    _format_axis(ax_run, "Run time per circuit", "Time (s)")
    _format_axis(ax_wall, "Wall time per circuit", "Time (s)")
    ax_run.legend()
    fig.tight_layout()
    return fig


def credits_figure(data: dict[str, list[dict]]) -> plt.Figure:
    """
    Credits per circuit (left) and per second of run time (right).

    Parameters
    ----------
    data : dict[str, list[dict]]
        Successful rows of each Qoro backend, all with known credits.

    Returns
    -------
    fig : plt.Figure
        Credits, and credits/s. Qoro charges at least 0.01 credits per job, so
        the credits per second are high for very short circuits.
    """
    fig, (ax_circuit, ax_second) = plt.subplots(1, 2, figsize=FIGSIZE)
    for backend, rows in data.items():
        n, cost, cost_std = size_stats(rows, lambda r: per_circuit(r, "credits"))
        _, rate, rate_std = size_stats(rows, lambda r: r["credits"] / r["run_s"])
        _plot_line(ax_circuit, backend, n, cost, cost_std)
        _plot_line(ax_second, backend, n, rate, rate_std)
    _format_axis(ax_circuit, "Credits per circuit", "Credits")
    _format_axis(ax_second, "Credits per second", "Credits / s")
    for ax in (ax_circuit, ax_second):
        # these ranges are too short for powers of ten only
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax_circuit.legend()
    fig.tight_layout()
    return fig


# =============================================================================
# 4. Main
# =============================================================================


def main(path: Path = DATA_FILE, out: Path = FIGURE_DIR) -> None:
    """
    Write the figures for the backends that have data.

    Parameters
    ----------
    path : Path, optional
        Data file. Default DATA_FILE.
    out : Path, optional
        Folder of the figures. Default FIGURE_DIR.

    Notes
    -----
    Overwrites earlier figures of the same name. The credits figure is skipped
    if no Qoro backend has data.
    """
    rows = [r for r in load_rows(path) if r["status"] == "ok"]
    data = {b: stage_rows(rows, b) for b in LABELS}
    data = {b: selected for b, selected in data.items() if selected}
    if not data:
        print(
            f"No data for this computer with N_CIRCUITS = {N_CIRCUITS} in "
            f"{path.name}. Run first, for example:\n"
            "    python backend_test/run_statevector.py local_cpu"
        )
        return

    # the balance could not be read for rows without credits
    billed = {
        b: [r for r in selected if r["credits"] is not None]
        for b, selected in data.items()
        if b != "local_cpu"
    }
    billed = {b: selected for b, selected in billed.items() if selected}

    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE}):
        figures = {"statevector_time": time_figure(data)}
        if billed:
            figures["statevector_credits"] = credits_figure(billed)
        for name, fig in figures.items():
            for ext in ("png", "pdf"):
                fig.savefig(out / f"{name}.{ext}", dpi=200)
            plt.close(fig)
            print(f"written: {out / name}.png and .pdf")


if __name__ == "__main__":
    main()
