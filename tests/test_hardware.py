"""Tests for the CPU pinning and GPU assignment of socca.hardware."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

import socca
import socca.pool.mp as mp_mod
from socca.hardware import core_slices, cpu_order, fast_cores, pin
from socca.pool.mp import MultiPool

linux = pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="CPU affinity is Linux-only"
)
ROOT = os.path.dirname(os.path.dirname(socca.__file__))
HARDWARE = os.path.join(ROOT, "socca", "hardware.py")


def _siblings(cpu):
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    with open(path) as f:
        return f.read().strip()


def _threads_cpus(_=None):
    """Return the pid and the CPUs each thread of this process may use."""
    cpus = set()
    for tid in os.listdir("/proc/self/task"):
        cpus.add(frozenset(os.sched_getaffinity(int(tid))))
    return os.getpid(), cpus


@linux
def test_fast_cores_one_cpu_per_core():
    """fast_cores gives CPUs of this process, no two on the same core."""
    cores = fast_cores()
    assert cores and set(cores) <= os.sched_getaffinity(0)
    assert len({_siblings(c) for c in cores}) == len(cores)


@linux
def test_cpu_order_lists_every_cpu_fast_cores_first():
    """cpu_order is the affinity, fast_cores first."""
    order = cpu_order()
    assert sorted(order) == sorted(os.sched_getaffinity(0))
    assert order[: len(fast_cores())] == fast_cores()


@linux
def test_cpu_order_of_given_cpus():
    """cpu_order(cpus) orders those CPUs, not this process's."""
    cpus = set(cpu_order()[:2])
    assert sorted(cpu_order(cpus)) == sorted(cpus)
    assert set(fast_cores(cpus)) <= cpus


@linux
@pytest.mark.parametrize("n", [1, 2, 3, 1000])
def test_core_slices(n):
    """Split into n disjoint sets of whole cores, or one CPU each."""
    cpus = os.sched_getaffinity(0)
    slices = core_slices(n)
    assert len(slices) == n and set().union(*slices) <= cpus
    cores = {_siblings(c) for c in cpus}
    if n > len(cores):
        assert all(len(s) == 1 for s in slices)
        order = cpu_order()
        assert [s.pop() for s in slices] == [
            order[i % len(order)] for i in range(n)
        ]
        return
    assert set().union(*slices) == cpus
    assert sum(map(len, slices)) == len(cpus)
    for s in slices:
        # every CPU of a core in the same set as the others
        assert all(set(_cpus(_siblings(c))) & cpus <= s for c in s)
    # fast cores dealt in turn: one set has at most one more
    fast = [len(set(fast_cores()) & s) for s in slices]
    assert max(fast) - min(fast) <= 1


def _cpus(siblings):
    cpus = []
    for part in siblings.split(","):
        lo, _, hi = part.partition("-")
        cpus += range(int(lo), int(hi or lo) + 1)
    return cpus


@pytest.mark.parametrize(
    "func", [fast_cores, cpu_order, lambda: core_slices(2), lambda: pin({0})]
)
def test_clear_error_without_affinity_calls(monkeypatch, func):
    """Without CPU affinity calls (macOS), the helpers say they need Linux."""
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    with pytest.raises(RuntimeError, match="needs Linux"):
        func()


@linux
@pytest.mark.slow
def test_pin_lowers_larger_thread_pools():
    """pin() leaves no BLAS pool with more threads than its CPUs."""
    pytest.importorskip("threadpoolctl")
    code = (
        "import numpy, threadpoolctl\n"
        "from socca.hardware import pin\n"
        f"pin({{{cpu_order()[0]}}})\n"
        "print(max(i['num_threads'] for i in threadpoolctl.threadpool_info()))\n"
    )
    env = {
        k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")
    }
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=dict(env, PYTHONPATH=ROOT),
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-1] == "1"


@linux
@pytest.mark.slow
def test_pool_pins_every_thread_of_each_worker():
    """All threads of each worker run on its own share of the cores."""
    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("needs two CPUs")
    pool = MultiPool(2, abs)
    try:
        found = {}
        for _ in range(20):
            for pid, cpus in pool.map(_threads_cpus, range(8)):
                found[pid] = cpus
            if len(found) == 2:
                break
    finally:
        pool.close()
    assert len(found) == 2
    sets = [cpus.pop() for cpus in found.values() if len(cpus) == 1]
    assert sorted(sets, key=min) == sorted(
        map(frozenset, core_slices(2)), key=min
    )
    assert not sets[0] & sets[1]


@linux
@pytest.mark.slow
def test_pool_with_more_workers_than_cpus(monkeypatch):
    """With fewer CPUs than workers, workers share them and still run."""
    cpu = cpu_order()[0]
    monkeypatch.setattr(mp_mod, "core_slices", lambda n: [{cpu}] * n)
    pool = MultiPool(2, abs)
    try:
        results = pool.map(_threads_cpus, range(8))
    finally:
        pool.close()
    assert {frozenset({cpu})} == set().union(*(c for _, c in results))


MPIEXEC = shutil.which(
    "mpiexec",
    path=os.pathsep.join(
        [os.path.dirname(sys.executable), os.environ.get("PATH", "")]
    ),
)
_no_mpi = pytest.mark.skipif(
    MPIEXEC is None or importlib.util.find_spec("mpi4py") is None,
    reason="mpiexec or mpi4py is not available",
)


def mpi(test):
    """Mark a test run under mpiexec: slow, and skipped without MPI."""
    return pytest.mark.slow(pytest.mark.mpi(_no_mpi(test)))


# each rank prints its CPUs as launched, then once socca is imported
_RANKS = (
    "import os\n"
    "launched = sorted(os.sched_getaffinity(0))\n"
    "import socca\n"
    "from socca.pool.mpi import MPI_RANK\n"
    "print('RESULT', MPI_RANK, launched, sorted(os.sched_getaffinity(0)))\n"
)


def _ranks(tmp_path, binding, cpus=None):
    """Run two ranks; give the launched and the final CPUs of each."""
    version = subprocess.run(
        [MPIEXEC, "--version"], capture_output=True, text=True
    ).stdout
    openmpi = "Open MPI" in version or "OpenRTE" in version
    options = {
        (True, "none"): ["--bind-to", "none", "--oversubscribe"],
        (True, "core"): ["--bind-to", "core"],
        (False, "none"): ["-bind-to", "none"],
        (False, "core"): ["-bind-to", "core"],
    }[openmpi, binding]
    script = tmp_path / "ranks.py"
    script.write_text(_RANKS)
    command = [MPIEXEC, "-n", "2", *options, sys.executable, str(script)]
    # the launcher on those CPUs only
    launch = (
        f"import os; os.sched_setaffinity(0, {cpus or []} or "
        f"os.sched_getaffinity(0)); os.execv({MPIEXEC!r}, {command!r})"
    )
    out = subprocess.run(
        [sys.executable, "-c", launch],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=ROOT, JAX_PLATFORMS="cpu"),
        timeout=300,
    ).stdout
    ranks = [
        json.loads(
            "[" + line.split(maxsplit=2)[2].replace("] [", "], [") + "]"
        )
        for line in out.splitlines()
        if line.startswith("RESULT")
    ]
    assert len(ranks) == 2, out
    return ranks


@linux
@mpi
def test_unbound_ranks_take_distinct_cpus(tmp_path):
    """Unbound ranks spread over all the launcher's CPUs, not fast cores.

    On one core with two hyperthreads, fast_cores() is a single CPU: both
    ranks were pinned to it.
    """
    first = cpu_order()[0]
    pair = [
        c
        for c in sorted(os.sched_getaffinity(0))
        if _siblings(c) == _siblings(first)
    ]
    if len(pair) < 2:
        pair = cpu_order()[:2]
    if len(pair) < 2:
        pytest.skip("needs two CPUs")
    (_, a), (_, b) = _ranks(tmp_path, "none", pair[:2])
    assert a != b


@linux
@mpi
def test_bound_ranks_keep_their_cpus(tmp_path):
    """Ranks the launcher bound to a core keep all its CPUs."""
    if len(fast_cores()) < 2:
        pytest.skip("needs two cores")
    for launched, final in _ranks(tmp_path, "core"):
        assert launched == final


# GPUs: hardware.py run alone, as under a launcher, without starting jax
def _run_hardware(env, hide_plugins=False, plugins=None):
    code = "import sys, runpy\n"
    if hide_plugins:
        code += "sys.modules['jax_plugins'] = None\n"
    code += (
        f"runpy.run_path({HARDWARE!r})\n"
        "import os; print(os.environ.get('CUDA_VISIBLE_DEVICES'))\n"
    )
    env = (
        {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("OMPI_", "PMI", "MPI_", "SLURM_", "JAX_PLAT"))
        }
        | {"SOCCA_MPI": "1"}
        | env
    )
    if plugins is not None:
        env["PYTHONPATH"] = str(plugins)
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )


@pytest.fixture
def cuda_plugin(tmp_path):
    """Make a directory with a stand-in jax CUDA plugin (never loaded)."""
    os.makedirs(tmp_path / "jax_plugins" / "xla_cuda99")
    (tmp_path / "jax_plugins" / "xla_cuda99" / "__init__.py").write_text("")
    return tmp_path


def test_gpus_left_alone_without_cuda_jax():
    """With a CPU-only jax, more ranks than GPUs run on the CPU."""
    out = _run_hardware(
        {
            "CUDA_VISIBLE_DEVICES": "0,1",
            "OMPI_COMM_WORLD_LOCAL_SIZE": "4",
            "OMPI_COMM_WORLD_LOCAL_RANK": "3",
        },
        hide_plugins=True,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-1] == "0,1"


def test_more_ranks_than_gpus_raises(cuda_plugin):
    """With a CUDA jax, more ranks than GPUs on a node is refused."""
    out = _run_hardware(
        {
            "CUDA_VISIBLE_DEVICES": "0,1",
            "OMPI_COMM_WORLD_LOCAL_SIZE": "4",
            "OMPI_COMM_WORLD_LOCAL_RANK": "3",
        },
        plugins=cuda_plugin,
    )
    assert out.returncode != 0
    assert "4 MPI ranks on this node for 2 GPU(s)" in out.stderr


@pytest.mark.parametrize(
    "local",
    [
        ("OMPI_COMM_WORLD_LOCAL_SIZE", "OMPI_COMM_WORLD_LOCAL_RANK"),
        ("MPI_LOCALNRANKS", "MPI_LOCALRANKID"),
    ],
)
def test_one_gpu_per_rank(cuda_plugin, local):
    """Each rank on a node sees one GPU, by node rank (Open MPI, MPICH)."""
    out = _run_hardware(
        {"CUDA_VISIBLE_DEVICES": "0,1,2", local[0]: "3", local[1]: "2"},
        plugins=cuda_plugin,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-1] == "2"
