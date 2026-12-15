"""
Choose the Statevector backend from the number of qubits.

Set N_CPU and N_QORO to the limits read off the plots of
``plot_statevector.py`` (see README.md in this folder). Then, from a script in
the repository root::

    from backend_test.backend_selector import make_backend

    backend = make_backend(n_qubits)

Blocks
------
1. Limits   : the two values to edit.
2. Selector : the name of the backend, and the backend itself.
"""

# =============================================================================
# Imports
# =============================================================================

from divi.backends import JobConfig, MaestroConfig, MaestroSimulator, QoroService

# =============================================================================
# 1. Limits
# =============================================================================

N_CPU = 21  # local CPU up to this number of qubits
N_QORO = 25  # Qoro CPU up to this number of qubits, Qoro GPU above it


# =============================================================================
# 2. Selector
# =============================================================================


def select_backend(n_qubits: int) -> str:
    """
    Name of the backend to use for a circuit.

    Parameters
    ----------
    n_qubits : int
        Number of qubits of the circuit.

    Returns
    -------
    backend : str
        ``local_cpu`` up to N_CPU qubits, ``qoro_cpu`` up to N_QORO and
        ``qoro_gpu`` above it.

    Notes
    -----
    There is no upper limit here. Qoro refuses a Statevector circuit of 32
    qubits or more on its GPU when the job is submitted.
    """
    if n_qubits <= N_CPU:
        return "local_cpu"
    if n_qubits <= N_QORO:
        return "qoro_cpu"
    return "qoro_gpu"


def make_backend(n_qubits: int, shots: int = 1000) -> MaestroSimulator | QoroService:
    """
    Divi backend to use for a circuit, ready to pass as ``backend=``.

    Parameters
    ----------
    n_qubits : int
        Number of qubits of the circuit.
    shots : int, optional
        Number of samples when the circuit is measured; expectation values are
        exact and ignore it. Default 1000.

    Returns
    -------
    backend : MaestroSimulator | QoroService
        Local simulator, or Qoro service pinned to the chosen cluster.

    Raises
    ------
    ValueError
        If a Qoro backend is chosen and there is no QORO_API_KEY.
    """
    name = select_backend(n_qubits)
    # without a fixed method, Maestro can switch to MPS with no warning
    if name == "qoro_gpu":
        config = MaestroConfig(simulator_type="Gpu", simulation_type="Statevector")
    else:
        config = MaestroConfig(simulation_type="Statevector")
    if name == "local_cpu":
        return MaestroSimulator(shots=shots, maestro_config=config)
    return QoroService(
        job_config=JobConfig(shots=shots, simulator_cluster=name),
        maestro_config=config,
        # as in the measurements: a longer interval adds waiting time (s)
        polling_interval=1.0,
        # the user's saved defaults could change the cluster
        use_saved_defaults=False,
    )
