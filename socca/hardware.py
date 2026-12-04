"""CPUs and GPU of this process, set before jax starts (Linux)."""

import os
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


def fast_cores():
    """One CPU per physical core this process may use, P-cores on hybrids."""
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
        path = (
            f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        )
        with open(path) as f:
            cores.setdefault(f.read().strip(), cpu)
    return sorted(cores.values())


def cpu_order():
    """List the CPUs of this process, those of fast_cores() first."""
    cpus = fast_cores()
    return cpus + sorted(os.sched_getaffinity(0) - set(cpus))


def pin(cpus):
    """Pin every thread of this process to cpus."""
    # os.sched_setaffinity(0, cpus) would pin the calling thread only
    for tid in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(tid), cpus)


_xla = sys.modules.get("jax._src.xla_bridge")
if LAUNCHED and _xla is not None and _xla.backends_are_initialized():
    warnings.warn(
        "jax started before socca was imported: its threads and GPU are "
        "not set per MPI rank. Import socca first.",
        stacklevel=2,
    )

if LAUNCHED and hasattr(os, "sched_setaffinity"):
    # jax sizes its thread pool when it starts, and is 3x slower when it
    # starts on two CPUs, as on the hyperthread pair of a default binding
    pin(fast_cores())

if LAUNCHED and os.environ.get("JAX_PLATFORMS") != "cpu":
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
