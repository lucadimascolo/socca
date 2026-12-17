"""MPI pool for parallel likelihood evaluation."""

from functools import wraps

import dill
import numpy as np
import os
import sys
import traceback

from ..hardware import LAUNCHED, core_slices, pin

KWCAST = ["samples", "weights", "logw", "logz", "logz_prior"]


# Initialize MPI, only under a launcher: importing mpi4py initialises MPI
# --------------------------------------------------------
MPI_COMM, MPI_RANK, MPI_SIZE = None, 0, 1
if LAUNCHED:
    try:
        from mpi4py import MPI
    except ImportError as err:
        raise ImportError(
            "The process was launched with mpirun/mpiexec, but mpi4py is "
            "not installed: pip install mpi4py (or socca[mpi])."
        ) from err

    MPI.pickle.__init__(dill.dumps, dill.loads)

    MPI_COMM = MPI.COMM_WORLD
    MPI_RANK = MPI_COMM.Get_rank()
    MPI_SIZE = MPI_COMM.Get_size()

    # ranks sharing CPUs (no binding) take a share of the cores each, by
    # node rank, before jax sizes its thread pool; bound ranks are kept
    if hasattr(os, "sched_setaffinity"):
        node = MPI_COMM.Split_type(MPI.COMM_TYPE_SHARED)
        sets = node.allgather(os.sched_getaffinity(0))
        if sum(map(len, sets)) > len(set().union(*sets)):
            pin(core_slices(node.Get_size())[node.Get_rank()])
        node.Free()

    # an uncaught error on the root, e.g. before a run, would leave the
    # workers waiting for it: print it and end every rank
    if MPI_RANK == 0 and MPI_SIZE > 1:

        def _abort(*exc_info):
            sys.__excepthook__(*exc_info)
            sys.stderr.flush()
            MPI_COMM.Abort(1)

        sys.excepthook = _abort


# MPI-aware stdout wrapper
# --------------------------------------------------------
class _MPIStream:
    r"""Stdout wrapper that emulates ``\r`` overwriting through MPI pipes.

    MPI launchers forward pipe output line-by-line, so progress
    updates that end with ``\r`` (carriage return) are held in the
    pipe buffer until a ``\n`` arrives.  This wrapper converts
    ``\r`` to ``\n`` for immediate flushing, then uses ANSI escape
    codes (cursor-up + clear-line) on the next write to overwrite
    the previous line, preserving the visual effect of in-place
    updates.

    Two progress-output patterns are handled:

    * **Trailing** ``\r`` (nautilus): ``print(text, end='\\r')``
      produces ``write(text)`` then ``write('\\r')``.
    * **Leading** ``\r`` (dynesty): ``stderr.write('\\r' + text)``
      produces a single ``write('\\r...')``.
    """

    _UP_AND_CLEAR = "\033[A\033[2K\r"

    def __init__(self, stream):
        self._stream = stream
        self._cr_pending = False

    def write(self, text):
        r"""Write *text*, emulating ``\r`` via ANSI escapes."""
        if not text:
            return 0

        # Leading \r (dynesty pattern: "\r" + text)
        # Strip it and treat the write as an overwrite line.
        has_leading_cr = len(text) > 1 and text[0] == "\r" and text[1] != "\n"
        if has_leading_cr:
            text = text.lstrip("\r")
            if self._cr_pending:
                self._stream.write(self._UP_AND_CLEAR)
            text = text + "\n"
            self._cr_pending = True
            return self._stream.write(text)

        # Trailing \r (nautilus pattern: write(text) then write('\r'))
        if self._cr_pending:
            self._stream.write(self._UP_AND_CLEAR)
            self._cr_pending = False
        if text.endswith("\r"):
            text = text[:-1] + "\n"
            self._cr_pending = True
        return self._stream.write(text)

    def flush(self):
        """Flush the underlying stream."""
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


if MPI_SIZE > 1:
    sys.stdout.reconfigure(write_through=True)
    sys.stdout = _MPIStream(sys.stdout)

    sys.stderr.reconfigure(write_through=True)
    sys.stderr = _MPIStream(sys.stderr)


# MPI-aware function wrapper
# --------------------------------------------------------
class FunctionTag:
    """Picklable function wrapper for MPI transport.

    Each MPI rank sets the class-level ``_func`` to its own local
    function before entering the worker loop. When pickled,
    ``__reduce__`` reconstructs a new instance on the receiving
    rank that calls that rank's own ``_func``, avoiding
    serialization of the full fitter state.
    """

    _func = None

    def __call__(self, theta):  # noqa: D102
        out = np.asarray(FunctionTag._func(theta))
        return float(out) if out.ndim == 0 else out

    def __reduce__(self):  # noqa: D105
        return (FunctionTag, ())


class TransformTag:
    """Like :class:`FunctionTag`, for the prior transform."""

    _func = None

    def __call__(self, u):  # noqa: D102
        return np.asarray(TransformTag._func(u))

    def __reduce__(self):  # noqa: D105
        return (TransformTag, ())


# Custom MPI pool
# --------------------------------------------------------
class MPIPool:
    """MPI pool where all ranks evaluate tasks."""

    # pool of the run in progress on this rank, until its results are sent
    _active = None

    def __init__(self, comm=None):
        if comm is None:
            comm = MPI_COMM

        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.closed = False
        MPIPool._active = self

    def is_master(self):
        """Return True if this is the master rank."""
        return self.rank == 0

    def map(self, func, iterable):
        """Scatter tasks, evaluate on all ranks, gather results."""
        tasks = list(iterable)
        n = len(tasks)

        chunk_size = -(-n // self.size)
        padded = tasks + [None] * (chunk_size * self.size - n)
        # serialize before any message, so a failure here leaves workers idle
        func = dill.dumps(func)
        chunks = [
            dill.dumps(padded[i * chunk_size : (i + 1) * chunk_size])
            for i in range(self.size)
        ]

        self.comm.bcast(func, root=0)
        local_chunk = self.comm.scatter(chunks, root=0)
        try:
            results = _evaluate(func, local_chunk)
        finally:
            all_results = self.comm.gather(None, root=0)

        for chunk in all_results[1:]:
            if isinstance(chunk, _Failure):
                raise RuntimeError(f"An MPI worker failed:\n{chunk}")
            results.extend(dill.loads(chunk))
        return results[:n]

    def wait(self):
        """Block non-root ranks, processing batches until closed."""
        while True:
            func = self.comm.bcast(None, root=0)
            if not func:
                return

            local_chunk = self.comm.scatter(None, root=0)
            try:
                local_results = dill.dumps(_evaluate(func, local_chunk))
            except Exception:
                local_results = _Failure(traceback.format_exc())
            self.comm.gather(local_results, root=0)

    def close(self):
        """Signal workers to exit."""
        if not self.closed:
            self.closed = True
            self.comm.bcast(False, root=0)


class _Failure(str):
    """Error message sent between ranks in place of results."""

    error = None  # the pickled error, or its type, args and attributes


def _evaluate(func, chunk):
    """Evaluate a serialized function on a serialized chunk of tasks."""
    func, chunk = dill.loads(func), dill.loads(chunk)
    return [func(t) if t is not None else None for t in chunk]


def send_results(fitter, keys=KWCAST):
    """Send the results of a run from the master to the workers."""
    # serialize first, so a failure here still reaches the workers
    results = dill.dumps({key: getattr(fitter, key) for key in keys})
    MPIPool._active = None
    MPI_COMM.bcast(results, root=0)


def stop_ranks(error):
    """After a failed run, make waiting workers raise, or end all ranks."""
    pool, MPIPool._active = MPIPool._active, None
    if pool is None:
        return
    if not isinstance(error, Exception):
        print(
            f"\nRun interrupted on MPI rank {MPI_RANK}: ending all ranks.",
            file=sys.stderr,
            flush=True,
        )
        MPI_COMM.Abort(1)
    if pool.is_master():
        pool.close()
        # format_exception_only survives a __str__ that raises
        text = traceback.format_exception_only(type(error), error)
        failure = _Failure("".join(text).strip())
        try:
            failure.error = _pack(error)
        except Exception:
            pass  # the workers raise a RuntimeError
        MPI_COMM.bcast(failure, root=0)


def _pack(error):
    """Pickle an error, or its builtin args and state if it does not load."""
    try:
        pickled = dill.dumps(error)
        dill.loads(pickled)
        return pickled
    except Exception:
        pass
    # e.g. an __init__ or __reduce__ of its own: use the builtin ones
    base = next(b for b in type(error).__mro__ if b.__module__ == "builtins")
    args = base.__reduce__(error)[1]  # with OSError's filename
    state = dict(getattr(error, "__dict__", {}))
    for c in type(error).__mro__:
        for name in getattr(c, "__slots__", ()):
            try:
                state[name] = getattr(error, name)
            except Exception:
                pass
    try:
        return dill.dumps((type(error), base, args, state))
    except Exception:  # e.g. an unpicklable attribute
        return dill.dumps((type(error), base, args, {}))


def receive_results(fitter):
    """Set the results of a run on a worker, or raise if the master failed."""
    results = MPI_COMM.bcast(None, root=0)
    MPIPool._active = None
    if isinstance(results, _Failure):
        # the master's error, so that workers handle it the same way
        try:
            error = dill.loads(results.error)
            if isinstance(error, tuple):
                cls, base, args, state = error
                error = cls.__new__(cls, *args)
                # the builtin __init__ sets e.g. errno, not the custom one
                base.__init__(error, *args)
                for name, value in state.items():
                    try:
                        setattr(error, name, value)
                    except AttributeError:  # e.g. a read-only property
                        error.__dict__[name] = value
        except Exception:
            error = RuntimeError(f"The MPI master process failed: {results}")
        raise error
    for key, value in dill.loads(results).items():
        setattr(fitter, key, value)


# Root decorator for mpi-safe functions
# --------------------------------------------------------
def root_only(func):
    """Only execute on rank 0. Returns None on other ranks."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        if MPI_RANK == 0:
            return func(*args, **kwargs)

    return wrapper
