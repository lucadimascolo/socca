"""Tests for the CPU pinning and GPU assignment of socca.hardware."""

import os
import shutil
import subprocess
import sys

import pytest

import socca
import socca.pool.mp as mp_mod
from socca.hardware import cpu_order, fast_cores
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
def test_pool_pins_every_thread_of_each_worker():
    """Each worker and all its threads run on one CPU, not another's."""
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
    assert len(sets) == 2 and all(len(s) == 1 for s in sets)
    assert sets[0] != sets[1]


@linux
def test_pool_with_more_workers_than_cpus(monkeypatch):
    """With fewer CPUs than workers, workers share them and still run."""
    cpu = cpu_order()[0]
    monkeypatch.setattr(mp_mod, "cpu_order", lambda: [cpu])
    pool = MultiPool(2, abs)
    try:
        results = pool.map(_threads_cpus, range(8))
    finally:
        pool.close()
    assert {frozenset({cpu})} == set().union(*(c for _, c in results))


@linux
@pytest.mark.skipif(
    shutil.which(
        "mpiexec",
        path=os.pathsep.join(
            [os.path.dirname(sys.executable), os.environ.get("PATH", "")]
        ),
    )
    is None,
    reason="mpiexec is not available",
)
def test_unbound_ranks_take_distinct_cpus(tmp_path):
    """Unbound ranks spread over all the launcher's CPUs, not fast cores.

    On one core with two hyperthreads, fast_cores() is a single CPU: both
    ranks were pinned to it.
    """
    pytest.importorskip("mpi4py")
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
    mpiexec = shutil.which(
        "mpiexec",
        path=os.pathsep.join(
            [os.path.dirname(sys.executable), os.environ.get("PATH", "")]
        ),
    )
    version = subprocess.run(
        [mpiexec, "--version"], capture_output=True, text=True
    ).stdout
    if "Open MPI" in version or "OpenRTE" in version:
        unbound = ["--bind-to", "none", "--oversubscribe"]
    else:  # MPICH and Intel MPI do not bind by default
        unbound = ["-bind-to", "none"]
    script = tmp_path / "ranks.py"
    script.write_text(
        "import os, socca\n"
        "from socca.pool.mpi import MPI_RANK\n"
        "print('RESULT', MPI_RANK, sorted(os.sched_getaffinity(0)))\n"
    )
    env = dict(os.environ, PYTHONPATH=ROOT, JAX_PLATFORMS="cpu")
    # the launcher on those two CPUs only
    command = [mpiexec, "-n", "2", *unbound, sys.executable, str(script)]
    launch = (
        f"import os; os.sched_setaffinity(0, {pair[:2]}); "
        f"os.execv({mpiexec!r}, {command!r})"
    )
    out = subprocess.run(
        [sys.executable, "-c", launch],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    ).stdout
    cpus = [
        line.split(maxsplit=2)[2]
        for line in out.splitlines()
        if line.startswith("RESULT")
    ]
    assert len(cpus) == 2 and cpus[0] != cpus[1]
