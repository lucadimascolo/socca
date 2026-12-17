"""CPUs and GPU of this process, set before jax starts (Linux)."""

import os
import pkgutil
import sys
import warnings

# set by common MPI launchers; SOCCA_MPI=1/0 forces MPI on/off
_MPI_ENV_VARS = [
    "OMPI_COMM_WORLD_SIZE",  # Open MPI
    "PMI_SIZE",  # MPICH / Intel MPI
    "PMIX_RANK",  # PMIx (srun --mpi=pmix, Open MPI 5)
    "MPI_LOCALNRANKS",  # MS-MPI
    "SLURM_MPI_TYPE",  # SLURM + MPI
]
LAUNCHED = os.environ.get("SOCCA_MPI") == "1" or (
    "SOCCA_MPI" not in os.environ
    and any(var in os.environ for var in _MPI_ENV_VARS)
)


def _linux(name):
    """Raise unless this system has CPU affinity calls (Linux)."""
    if not hasattr(os, "sched_setaffinity"):
        raise RuntimeError(f"{name} needs Linux (os.sched_setaffinity).")


def fast_cores(cpus=None):
    """One CPU per physical core of cpus, P-cores on hybrids.

    cpus defaults to those this process may use.
    """
    _linux("fast_cores")
    if cpus is None:
        cpus = os.sched_getaffinity(0)
    fast = set()
    try:
        with open("/sys/devices/cpu_core/cpus") as f:
            for part in f.read().strip().split(","):
                lo, _, hi = part.partition("-")
                fast.update(range(int(lo), int(hi or lo) + 1))
    except FileNotFoundError:
        pass
    cores = {}
    for cpu in sorted(fast & cpus or cpus):
        cores.setdefault(_core(cpu), cpu)
    return sorted(cores.values())


def _core(cpu):
    """Name the physical core of a CPU by the CPUs that share it."""
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    with open(path) as f:
        return f.read().strip()


def cpu_order(cpus=None):
    """List cpus (default: this process's), those of fast_cores() first."""
    _linux("cpu_order")
    if cpus is None:
        cpus = os.sched_getaffinity(0)
    fast = fast_cores(cpus)
    return fast + sorted(set(cpus) - set(fast))


def core_slices(n, cpus=None):
    """Split cpus (default: this process's) into n sets of whole cores.

    The cores are dealt in turn, fast_cores() first, which spreads the
    P-cores of a hybrid evenly. With more sets than cores, each set is
    one CPU of cpu_order(), repeating.
    """
    order = cpu_order(cpus)
    cores = {}
    for cpu in order:
        cores.setdefault(_core(cpu), set()).add(cpu)
    cores = list(cores.values())
    if n > len(cores):
        return [{order[i % len(order)]} for i in range(n)]
    return [set().union(*cores[i::n]) for i in range(n)]


def pin(cpus):
    """Pin every thread of this process to cpus, and fit thread pools to them."""
    _linux("pin")
    # os.sched_setaffinity(0, cpus) would pin the calling thread only
    for tid in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(tid), cpus)
    # pools sized before, e.g. numpy's OpenBLAS: 24 threads on 2 CPUs made
    # unbound MPI ranks 1.4x slower than bound ones
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        return
    controller = ThreadpoolController()
    for lib in controller.info():
        if lib["num_threads"] > len(cpus):
            controller.select(filepath=lib["filepath"]).limit(limits=len(cpus))


def _jax_cuda():
    """Whether a CUDA plugin of jax is installed, without importing jax."""
    try:
        import jax_plugins
    except ImportError:
        return False
    return any(
        m.name.startswith("xla_cuda")
        for m in pkgutil.iter_modules(jax_plugins.__path__)
    )


_xla = sys.modules.get("jax._src.xla_bridge")
if LAUNCHED and _xla is not None and _xla.backends_are_initialized():
    warnings.warn(
        "jax started before socca was imported: its threads and GPU are "
        "not set per MPI rank. Import socca first.",
        stacklevel=2,
    )

# without a CUDA plugin, jax runs on the CPU whatever the GPUs
if LAUNCHED and os.environ.get("JAX_PLATFORMS") != "cpu" and _jax_cuda():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else []
    if visible is None and os.path.isdir("/proc/driver/nvidia/gpus"):
        gpus = [
            str(i) for i in range(len(os.listdir("/proc/driver/nvidia/gpus")))
        ]
    # one GPU visible: the launcher's choice, kept
    if len(gpus) > 1 or (visible is None and gpus):
        local = next(
            (
                int(os.environ[var])
                # Open MPI; MPICH, Intel MPI and MS-MPI
                for var in ("OMPI_COMM_WORLD_LOCAL_SIZE", "MPI_LOCALNRANKS")
                if var in os.environ
            ),
            None,
        )
        if local is not None and local > len(gpus):
            raise RuntimeError(
                f"{local} MPI ranks on this node for {len(gpus)} GPU(s): "
                "run one rank per GPU, or set JAX_PLATFORMS=cpu."
            )
        rank = next(
            (
                int(os.environ[var])
                for var in (
                    "OMPI_COMM_WORLD_LOCAL_RANK",
                    "MPI_LOCALRANKID",
                    "SLURM_LOCALID",
                )
                if var in os.environ
            ),
            None,
        )
        if rank is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpus[rank % len(gpus)]
