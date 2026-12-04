"""Multiprocessing pool for parallel likelihood evaluation."""

import os

import dill
import numpy as np
from loky import ProcessPoolExecutor
import loky.process_executor as _loky_pe

# Raise loky's memory-leak threshold to 1 GB.  JAX JIT compilation
# legitimately allocates large buffers in each worker; the default
# 300 MB limit causes loky to kill and restart workers repeatedly.
_loky_pe._MAX_MEMORY_LEAK_SIZE = int(1e9)

_POOL_FUNC = None
_POOL_TRANSFORM = None


def _pool_init(func_bytes, transform_bytes):
    """Initialize worker with deserialized likelihood and prior transform."""
    os.environ["JAX_ENABLE_X64"] = "True"
    import jax

    jax.config.update("jax_enable_x64", True)
    global _POOL_FUNC, _POOL_TRANSFORM
    _POOL_FUNC = dill.loads(func_bytes)
    _POOL_TRANSFORM = dill.loads(transform_bytes)


class PoolFunctionTag:
    """Picklable proxy that invokes the pre-loaded likelihood.

    Analogous to :class:`~socca.pool.mpi.FunctionTag` for MPI.
    Each worker process pre-loads the likelihood via the pool
    initializer; this lightweight tag simply forwards calls to
    that pre-loaded function, avoiding re-serialization of the
    full fitter state at runtime.
    """

    def __init__(self, func=None):
        # the master's own function; workers use the pre-loaded one
        self._func = func

    def __call__(self, theta):  # noqa: D102
        return float((self._func or _POOL_FUNC)(theta))

    def __reduce__(self):  # noqa: D105
        return (PoolFunctionTag, ())


class PoolTransformTag:
    """Like :class:`PoolFunctionTag`, for the prior transform."""

    def __init__(self, func=None):
        self._func = func

    def __call__(self, u):  # noqa: D102
        return np.asarray((self._func or _POOL_TRANSFORM)(u))

    def __reduce__(self):  # noqa: D105
        return (PoolTransformTag, ())


class MultiPool:
    """Process pool for parallel likelihood evaluation.

    Uses loky for robust process management with cloudpickle
    serialization. Workers do not re-import ``__main__``, so no
    ``if __name__ == "__main__":`` guard is needed in user scripts.

    The likelihood is pre-loaded in each worker via the pool
    initializer for fast repeated evaluation. Other functions
    (e.g. nautilus neural network training) are serialized with
    cloudpickle transparently by loky.

    Parameters
    ----------
    processes : int
        Number of worker processes.
    likelihood : callable
        Likelihood function to evaluate in parallel.
    transform : callable, optional
        Prior transform to pre-load in the workers as well.
    """

    # pools not closed yet, shut down by fitter.run if a run fails
    _open = []

    def __init__(self, processes, likelihood, transform=None):
        self._likelihood, self._transform = likelihood, transform
        self._n_processes = processes
        self._executor = ProcessPoolExecutor(
            max_workers=processes,
            initializer=_pool_init,
            initargs=(dill.dumps(likelihood), dill.dumps(transform)),
            timeout=None,
            env={"SOCCA_MPI": "0"},
        )
        MultiPool._open.append(self)

    @property
    def size(self):
        """Return the number of worker processes."""
        return self._n_processes

    @property
    def likelihood(self):
        """Return a picklable proxy for the pre-loaded likelihood."""
        return PoolFunctionTag(self._likelihood)

    @property
    def transform(self):
        """Return a proxy for the pre-loaded prior transform, if any."""
        if self._transform is not None:
            return PoolTransformTag(self._transform)

    def map(self, func, iterable):
        """Map a function over an iterable in parallel."""
        return list(self._executor.map(func, iterable))

    def close(self, kill=False):
        """Shut down the worker pool, killing running tasks if kill."""
        if self in MultiPool._open:
            MultiPool._open.remove(self)
            self._executor.shutdown(wait=not kill, kill_workers=kill)


def close_pools(start):
    """Kill the pools opened after the first ``start`` ones."""
    for pool in MultiPool._open[start:]:
        pool.close(kill=True)
