"""Tests for socca.pool parallelization module."""

import importlib.util
import io
import os
import shutil
import signal
import subprocess
import sys

import dill
import jax.numpy as jp
import numpy as np
import pytest

import socca
import socca.pool.mp as mp_mod

from socca.pool.mp import (
    MultiPool,
    close_pools,
    PoolFunctionTag,
    _pool_init,
    _POOL_FUNC,
)
from socca.pool.mpi import (
    FunctionTag,
    TransformTag,
    MPI_RANK,
    MPI_SIZE,
    MPI_COMM,
    KWCAST,
    _MPIStream,
    root_only,
)


# ========================================================
# MultiPool (multi-process parallelization)
# ========================================================
class TestMultiPool:
    """Tests for the loky-based MultiPool."""

    @staticmethod
    def _square(x):
        return float(x) ** 2

    def test_creation(self):
        """Test that MultiPool can be created."""
        pool = MultiPool(2, self._square)
        assert pool.size == 2
        pool.close()

    def test_refuses_gpu(self, monkeypatch):
        """With jax on a GPU, workers would all open it: refuse."""
        import jax

        monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
        with pytest.raises(ValueError, match="JAX_PLATFORMS=cpu"):
            MultiPool(2, self._square)

    @pytest.mark.skipif(
        not hasattr(os, "sched_setaffinity"), reason="reads /proc (Linux)"
    )
    @pytest.mark.slow
    def test_workers_start_together_with_a_large_likelihood(self):
        """A large likelihood does not make the workers start in turn.

        Sent in the initargs, each worker read it only after importing
        socca, while the master waited to send the next one.
        """
        big = np.zeros(10**6)

        def like(x, big=big):
            return float(x)

        def pid(_):
            return os.getpid()

        pool = MultiPool(4, like)
        try:
            pool.map(pid, range(8))
            path = pool._path
            assert os.path.getsize(path) > big.nbytes
            starts = []
            for p in pool._executor._processes:
                with open(f"/proc/{p}/stat") as f:
                    starts.append(int(f.read().rsplit(")", 1)[1].split()[19]))
        finally:
            pool.close()
        assert not os.path.exists(path)
        # clock ticks between the first and the last start, ~1 s each
        ticks = os.sysconf("SC_CLK_TCK")
        assert max(starts) - min(starts) < 2 * ticks

    def test_unpicklable_likelihood_leaves_no_file(self, monkeypatch):
        """A likelihood that does not pickle raises, and removes its file."""
        import tempfile

        made = []
        mkstemp = tempfile.mkstemp

        def record(*args, **kwargs):
            fd, path = mkstemp(*args, **kwargs)
            made.append(path)
            return fd, path

        def fail(*args, **kwargs):
            raise TypeError("cannot pickle")

        monkeypatch.setattr(mp_mod.tempfile, "mkstemp", record)
        monkeypatch.setattr(mp_mod.dill, "dump", fail)
        with pytest.raises(TypeError, match="cannot pickle"):
            MultiPool(2, self._square)
        assert made and not os.path.exists(made[0])

    @pytest.mark.slow
    def test_map_returns_correct_values(self):
        """Test that map evaluates the function correctly."""
        pool = MultiPool(2, self._square)
        inputs = [1.0, 2.0, 3.0, 4.0]
        results = pool.map(pool.likelihood, inputs)
        expected = [1.0, 4.0, 9.0, 16.0]
        np.testing.assert_allclose(results, expected)
        pool.close()

    @pytest.mark.slow
    def test_map_with_many_items(self):
        """Test map with more items than workers."""
        pool = MultiPool(2, self._square)
        inputs = list(range(20))
        results = pool.map(pool.likelihood, inputs)
        expected = [float(x) ** 2 for x in inputs]
        np.testing.assert_allclose(results, expected)
        pool.close()

    @pytest.mark.slow
    def test_map_transform(self):
        """The prior transform is pre-loaded and called through its tag."""
        pool = MultiPool(2, self._square, transform=jp.negative)
        results = pool.map(pool.transform, [np.ones(2), np.zeros(2)])
        np.testing.assert_allclose(results, [-np.ones(2), np.zeros(2)])
        assert all(type(r) is np.ndarray for r in results)
        assert type(pool.transform(np.ones(2))) is np.ndarray
        assert pool.likelihood(3.0) == 9.0
        pool.close()

    @pytest.mark.slow
    def test_close_pools_keeps_older_pools(self):
        """Only pools opened after the given count are killed."""
        older = MultiPool(2, self._square)
        start = len(MultiPool._open)
        newer = MultiPool(2, self._square)
        close_pools(start)
        assert newer not in MultiPool._open
        assert older.map(older.likelihood, [2.0]) == [4.0]
        older.close()

    def test_tags_call_their_own_pool(self):
        """Each pool's tags call its own functions, held by the pool."""
        older = MultiPool(1, self._square, transform=jp.negative)
        newer = MultiPool(1, abs)
        assert older.likelihood(3.0) == 9.0 and newer.likelihood(-3.0) == 3.0
        np.testing.assert_allclose(older.transform(np.ones(1)), -1.0)
        assert newer.transform is None
        assert mp_mod._POOL_FUNC is None and mp_mod._POOL_TRANSFORM is None
        older.close()
        newer.close()

    def test_likelihood_returns_pool_function_tag(self):
        """Test that likelihood property returns a PoolFunctionTag."""
        pool = MultiPool(2, self._square)
        assert isinstance(pool.likelihood, PoolFunctionTag)
        pool.close()

    def test_close_is_idempotent(self):
        """Test that closing the pool does not raise."""
        pool = MultiPool(2, self._square)
        pool.close()
        # Second close should not error.
        pool.close()


class TestPoolFunctionTag:
    """Tests for PoolFunctionTag picklability."""

    def test_picklable_roundtrip(self):
        """Test that PoolFunctionTag survives dill serialization."""
        tag = PoolFunctionTag()
        data = dill.dumps(tag)
        restored = dill.loads(data)
        assert isinstance(restored, PoolFunctionTag)

    def test_calls_global_pool_func(self):
        """Test that __call__ invokes the worker-local function."""
        import socca.pool.mp as mp_mod

        original = mp_mod._POOL_FUNC
        try:
            mp_mod._POOL_FUNC = lambda x: float(x) * 3.0
            tag = PoolFunctionTag()
            assert tag(5.0) == 15.0
        finally:
            mp_mod._POOL_FUNC = original


class TestPoolInit:
    """Tests for the _pool_init worker initializer."""

    def test_sets_global_func(self, tmp_path):
        """Test that _pool_init loads the file into _POOL_FUNC."""
        original = mp_mod._POOL_FUNC, mp_mod._POOL_TRANSFORM
        try:
            func = lambda x: float(x) + 1.0  # noqa: E731
            path = tmp_path / "pool.pkl"
            path.write_bytes(dill.dumps((func, None)))
            _pool_init(str(path), None, None, None)
            assert mp_mod._POOL_FUNC(4.0) == 5.0
            assert mp_mod._POOL_TRANSFORM is None
        finally:
            mp_mod._POOL_FUNC, mp_mod._POOL_TRANSFORM = original


# ========================================================
# MPI module (non-MPI environment defaults)
# ========================================================
class TestMPIDefaults:
    """Tests for MPI state in a non-MPI environment."""

    def test_rank_is_zero(self):
        """MPI_RANK should be 0 when not under MPI."""
        assert MPI_RANK == 0

    def test_size_is_one(self):
        """MPI_SIZE should be 1 when not under MPI."""
        assert MPI_SIZE == 1

    def test_kwcast_keys(self):
        """KWCAST should contain the expected result attributes."""
        expected = {"samples", "weights", "logw", "logz", "logz_prior"}
        assert set(KWCAST) == expected


class TestFunctionTag:
    """Tests for the MPI FunctionTag wrapper."""

    def test_picklable_roundtrip(self):
        """Test that FunctionTag survives dill serialization."""
        tag = FunctionTag()
        data = dill.dumps(tag)
        restored = dill.loads(data)
        assert isinstance(restored, FunctionTag)

    def test_calls_class_func(self):
        """Test that __call__ uses the class-level _func."""
        original = FunctionTag._func
        try:
            FunctionTag._func = lambda x: float(x) * 2.0
            tag = FunctionTag()
            assert tag(7.0) == 14.0
        finally:
            FunctionTag._func = original

    def test_transform_tag(self):
        """TransformTag pickles by reference and calls the local transform."""
        original = TransformTag._func
        try:
            TransformTag._func = jp.negative
            tag = dill.loads(dill.dumps(TransformTag()))
            np.testing.assert_allclose(tag(np.ones(2)), -np.ones(2))
            assert type(tag(np.ones(2))) is np.ndarray
        finally:
            TransformTag._func = original


class TestRootOnly:
    """Tests for the root_only decorator."""

    def test_executes_on_rank_zero(self):
        """Function should execute normally when MPI_RANK is 0."""

        @root_only
        def greet():
            return "hello"

        # MPI_RANK is 0 in non-MPI environment.
        assert greet() == "hello"

    def test_passes_arguments(self):
        """Decorated function should receive positional and kw args."""

        @root_only
        def add(a, b, offset=0):
            return a + b + offset

        assert add(2, 3, offset=10) == 15


class TestMPIStream:
    """Tests for the _MPIStream stdout wrapper."""

    def test_plain_text_passthrough(self):
        """Regular text should pass through unchanged."""
        buf = io.StringIO()
        stream = _MPIStream(buf)
        stream.write("hello\n")
        assert buf.getvalue() == "hello\n"

    def test_trailing_cr_converted_to_newline(self):
        r"""Trailing \r should be replaced with \n."""
        buf = io.StringIO()
        stream = _MPIStream(buf)
        stream.write("progress 50%\r")
        assert "\n" in buf.getvalue()
        assert "\r" not in buf.getvalue().rstrip("\r")

    def test_leading_cr_converted(self):
        r"""Leading \r (dynesty pattern) should produce a newline."""
        buf = io.StringIO()
        stream = _MPIStream(buf)
        stream.write("\rupdate line")
        assert "\n" in buf.getvalue()

    def test_flush_delegates(self):
        """flush() should delegate to the underlying stream."""
        buf = io.StringIO()
        stream = _MPIStream(buf)
        stream.write("data")
        stream.flush()
        # No error means flush was forwarded.

    def test_getattr_delegates(self):
        """Attribute access should fall through to underlying stream."""
        buf = io.StringIO()
        stream = _MPIStream(buf)
        # StringIO has a getvalue method; _MPIStream should expose it.
        stream.write("test")
        assert stream.getvalue() == "test"


# ========================================================
# Sampler pool/ncores argument validation
# ========================================================
class TestSamplerPoolValidation:
    """Tests for ncores/pool argument handling in sampler methods."""

    @pytest.fixture
    def simple_fitter(self, simple_hdu, gaussian_psf):
        """Create a minimal fitter for argument validation tests."""
        import socca.data as data
        import socca.fitting as fitting
        import socca.models as models
        import socca.noise as noise
        import socca.priors as priors

        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))

        xc = simple_hdu.header["CRVAL1"]
        yc = simple_hdu.header["CRVAL2"]

        gaussian = models.Gaussian(
            xc=priors.uniform(xc - 0.01, xc + 0.01),
            yc=priors.uniform(yc - 0.01, yc + 0.01),
            rs=0.005,
            Is=10.0,
        )
        mod = models.Model(gaussian)
        return fitting.fitter(img=img, mod=mod)

    def test_nautilus_ncores_and_pool_raises(self, simple_fitter):
        """Nautilus should reject ncores + pool together."""
        with pytest.raises(ValueError, match="Cannot specify both"):
            simple_fitter.run(method="nautilus", ncores=2, pool=2)

    def test_dynesty_ncores_and_pool_raises(self, simple_fitter):
        """Dynesty should reject ncores + pool together."""
        with pytest.raises(ValueError, match="Cannot specify both"):
            simple_fitter.run(method="dynesty", ncores=2, pool=2)

    def test_pocomc_ncores_and_pool_raises(self, simple_fitter):
        """PocoMC should reject ncores + pool together."""
        with pytest.raises(ValueError, match="Cannot specify both"):
            simple_fitter.run(method="pocomc", ncores=2, pool=2)

    def test_ncores_under_mpi_raises(self, monkeypatch):
        """Passing ncores under MPI raises."""
        import socca.fitting.methods.utils as utils

        monkeypatch.setattr(utils, "MPI_SIZE", 2)
        with pytest.raises(ValueError, match="under MPI"):
            utils.get_pool({"ncores": 2})

    @pytest.mark.parametrize("ncores", [0, 1])
    def test_one_core_runs_in_process(self, ncores):
        """Fewer than 2 cores start no pool."""
        from socca.fitting.methods.utils import get_pool

        assert get_pool({"ncores": ncores}) == (None, None)
        assert get_pool({"pool": 3}) == (None, 3)

    @pytest.mark.slow
    def test_optimizer_starts_in_parallel(self, simple_fitter):
        """The starts on ncores processes match the serial ones."""
        kwargs = dict(method="optimizer", nstarts=3, seed=1)
        simple_fitter.run(**kwargs)
        serial = [r.x for r in simple_fitter.optima]
        simple_fitter.run(ncores=2, **kwargs)
        assert len(simple_fitter.optima) == 3
        for r, x in zip(simple_fitter.optima, serial):
            np.testing.assert_allclose(r.x, x, rtol=1e-8)

    def test_optimizer_user_pool(self, simple_fitter):
        """The starts run on a pool of the user, which stays open."""
        from multiprocessing.pool import ThreadPool

        with ThreadPool(2) as pool:
            simple_fitter.run(method="optimizer", nstarts=2, pool=pool)
            assert pool.map(abs, [-1]) == [1]
        assert len(simple_fitter.optima) == 2


# ========================================================
# Integration tests: parallel sampling
# ========================================================
@pytest.mark.slow
class TestParallelSamplingIntegration:
    """Integration tests running samplers with ncores > 1.

    Marked as slow; skip with ``pytest -m "not slow"``.
    """

    @pytest.fixture
    def multi_param_fitter(self, simple_hdu, gaussian_psf):
        """Create a fitter with 2 free parameters."""
        import socca.data as data
        import socca.fitting as fitting
        import socca.models as models
        import socca.noise as noise
        import socca.priors as priors

        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))

        xc = simple_hdu.header["CRVAL1"]
        yc = simple_hdu.header["CRVAL2"]

        gaussian = models.Gaussian(
            xc=priors.uniform(xc - 0.01, xc + 0.01),
            yc=priors.uniform(yc - 0.01, yc + 0.01),
            rs=0.005,
            Is=10.0,
        )
        mod = models.Model(gaussian)
        return fitting.fitter(img=img, mod=mod)

    def test_failed_run_kills_workers(self, multi_param_fitter):
        """A run that fails in its workers leaves no worker running."""
        psutil = pytest.importorskip("psutil")

        def fail(theta):
            import multiprocessing

            # finite in the main process, which checks the likelihood first
            if multiprocessing.parent_process() is None:
                return 0.0
            raise ZeroDivisionError("likelihood failed")

        multi_param_fitter._log_likelihood = fail
        with pytest.raises(Exception, match="likelihood failed"):
            multi_param_fitter.run(
                method="nautilus", n_live=50, n_like_max=200, ncores=2
            )
        workers = []
        for child in psutil.Process().children(recursive=True):
            try:
                cmdline = " ".join(child.cmdline())
            except psutil.Error:
                continue
            if "loky" in cmdline and "resource_tracker" not in cmdline:
                workers.append(child)
        _, alive = psutil.wait_procs(workers, timeout=5)
        assert not alive

    def test_nautilus_parallel(self, multi_param_fitter, tmp_path):
        """Nautilus should produce valid output with ncores=2."""
        checkpoint = tmp_path / "nautilus_par.hdf5"
        multi_param_fitter.run(
            method="nautilus",
            ncores=2,
            n_live=1000,
            n_like_max=5000,
            checkpoint=str(checkpoint),
            verbose=False,
            resume=False,
        )

        assert multi_param_fitter.samples.shape[0] > 0
        assert multi_param_fitter.samples.shape[1] == 2
        assert np.isfinite(multi_param_fitter.logz)
        assert np.isclose(multi_param_fitter.weights.sum(), 1.0)

    def test_dynesty_tasks_are_small(
        self, multi_param_fitter, monkeypatch, tmp_path
    ):
        """Tasks sent to dynesty workers carry tags, also on resume."""
        sizes = []
        limit = len(dill.dumps(multi_param_fitter)) / 10
        original = MultiPool.map

        def spy(pool, func, iterable):
            tasks = list(iterable)
            sizes.append(max(len(dill.dumps(x)) for x in [func, *tasks]))
            return original(pool, func, tasks)

        monkeypatch.setattr(MultiPool, "map", spy)
        for resume in [False, True]:
            sizes.clear()
            multi_param_fitter.run(
                method="dynesty",
                ncores=2,
                nlive=50,
                maxiter=100,
                checkpoint=str(tmp_path / "d.h5"),
                resume=resume,
            )
            assert sizes and max(sizes) < limit

    def test_dynesty_own_pool(self, multi_param_fitter):
        """Dynesty runs with a user's pool, and leaves it open."""
        pool = MultiPool(2, multi_param_fitter._log_likelihood)
        multi_param_fitter.run(
            method="dynesty", pool=pool, nlive=50, maxiter=100, resume=False
        )
        assert multi_param_fitter.samples.shape[1] == 2
        assert pool in MultiPool._open
        pool.close()

    def test_dynesty_parallel(self, multi_param_fitter):
        """Dynesty should produce valid output with ncores=2."""
        multi_param_fitter.run(
            method="dynesty",
            ncores=2,
            nlive=500,
            maxiter=3000,
            resume=False,
        )

        assert multi_param_fitter.samples.shape[0] > 0
        assert multi_param_fitter.samples.shape[1] == 2
        assert np.isfinite(multi_param_fitter.logz)
        assert np.isclose(multi_param_fitter.weights.sum(), 1.0)

    def test_nautilus_pool_int(self, multi_param_fitter, tmp_path):
        """Nautilus should accept pool=<int> as alias for ncores."""
        checkpoint = tmp_path / "nautilus_pool.hdf5"
        multi_param_fitter.run(
            method="nautilus",
            pool=2,
            n_live=1000,
            n_like_max=5000,
            checkpoint=str(checkpoint),
            verbose=False,
            resume=False,
        )

        assert multi_param_fitter.samples.shape[0] > 0
        assert np.isfinite(multi_param_fitter.logz)


# ========================================================
# Runs under mpiexec
# ========================================================
_MPI_SCRIPT = """
import sys
import time
import numpy as np
from astropy.io import fits
from socca import data, fitting, models, noise, priors
from socca.pool.mpi import MPI_RANK

method, checkpoint, mode = sys.argv[1:]


class MyOS(OSError):
    def __init__(self, path):
        super().__init__(2, "No such file", path)


class Slot(ValueError):
    __slots__ = ("x",)

    def __init__(self, a, b):
        super().__init__(a)
        self.x = b

    def __str__(self):
        return f"slot {self.x}"


class Reduce(ValueError):
    def __reduce__(self):
        raise TypeError("cannot pickle")


ERRORS = dict(
    myos=lambda: MyOS("f.txt"), slot=lambda: Slot(1, 2), reduce=lambda: Reduce("r")
)

header = fits.Header()
header.update(NAXIS=2, NAXIS1=16, NAXIS2=16, CRPIX1=8.5, CRPIX2=8.5,
              CRVAL1=180.0, CRVAL2=0.0, CDELT1=-1 / 3600, CDELT2=1 / 3600,
              CTYPE1="RA---TAN", CTYPE2="DEC--TAN")
y, x = np.mgrid[:16, :16]
image = np.exp(-((x - 8) ** 2 + (y - 8) ** 2) / 8.0)
scale = 2.0 if mode == "changed" else 1.0
gaussian = models.Gaussian(xc=priors.uniform(179.999, 180.001), yc=0.0,
                           rs=1e-3, Is=priors.uniform(0.1, 2.0))
fit = fitting.fitter(
    img=data.Image(fits.PrimaryHDU(image * scale, header),
                   noise=noise.Normal(sigma=0.1)),
    mod=models.Model(gaussian),
)
if mode.startswith("raise") and MPI_RANK == 1:
    def fail(pp):
        raise ZeroDivisionError("likelihood failed")
    fit._log_likelihood = fail
if mode == "late" and MPI_RANK == 1:
    time.sleep(5)
if mode == "root" and MPI_RANK == 1:
    checkpoint = None
if mode == "unpicklable" and MPI_RANK == 0:
    from socca.fitting.methods import nautilus
    from socca.pool import mpi
    fit.generator = (i for i in [])
    nautilus.send_results = lambda f: mpi.send_results(
        f, mpi.KWCAST + ["generator"]
    )
if mode in ERRORS and MPI_RANK == 0:
    from socca.fitting.methods import nautilus
    def fail(f):
        raise ERRORS[mode]()
    nautilus.send_results = fail
kwargs = dict(emcee=dict(nsteps=10, nwalkers=4, progress=False),
              nautilus=dict(nlive=20, n_like_max=200, verbose=False),
              dynesty=dict(nlive=20, maxiter=50),
              optimizer=dict(nstarts=3, seed=1))[method]
if mode.endswith("vectorize") or mode == "plain":
    kwargs.update(seed=1, vectorize=mode.endswith("vectorize"))
try:
    fit.run(method=method, checkpoint=checkpoint,
            resume=mode == "changed", **kwargs)
    if method == "optimizer":
        out = f"{len(fit.optima)}:{fit.results.fun:.10e}"
    elif mode in ("plain", "vectorize"):
        out = fit.logz
    else:
        out = len(fit.samples)
    print(f"RESULT {MPI_RANK} {out}", flush=True)
except Exception as error:
    name = type(error).__name__
    if mode in ERRORS:
        name += ":" + str(error).replace(" ", "_")
    print(f"RESULT {MPI_RANK} {name}", flush=True)
"""


_MPI_POOL_SCRIPT = """
from socca.pool.mpi import MPI_RANK, MPIPool


class Unpicklable:
    def __call__(self, x):
        return x

    def __reduce__(self):
        raise TypeError("cannot pickle")


class Unloadable(Unpicklable):
    def __reduce__(self):
        return (Unloadable, (), {})

    def __setstate__(self, state):
        raise TypeError("cannot unpickle")


pool = MPIPool()
if not pool.is_master():
    pool.wait()
    print(f"RESULT {MPI_RANK} closed", flush=True)
else:
    for func in [Unpicklable(), Unloadable()]:
        try:
            pool.map(func, [1, 2, 3])
        except TypeError as error:
            print(f"RESULT {MPI_RANK} {error}".replace("cannot ", "cannot_"))
    print(f"RESULT {MPI_RANK} {sum(pool.map(abs, [-1, -2, -3]))}", flush=True)
    pool.close()
"""


_MPI_ROOT_ERROR_SCRIPT = """
from socca.pool.mpi import MPI_RANK, MPIPool

pool = MPIPool()
if MPI_RANK == 0:
    print("RESULT 0 raising", flush=True)
    raise ValueError("the root failed before the run")
pool.wait()
print(f"RESULT {MPI_RANK} returned", flush=True)
"""


@pytest.mark.slow
def test_serial_import_leaves_mpi_alone():
    """Without a launcher, importing socca does not initialise MPI."""
    from socca.hardware import _MPI_ENV_VARS

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _MPI_ENV_VARS and k != "SOCCA_MPI"
    }
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(socca.__file__))
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, socca; print('mpi4py' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout
    assert out.split()[-1] == "False"


@pytest.mark.skipif(
    importlib.util.find_spec("mpi4py") is None,
    reason="mpi4py is not installed",
)
@pytest.mark.slow
@pytest.mark.mpi
class TestMPIRun:
    """Runs under mpiexec finish, or fail on every rank, without hanging."""

    @staticmethod
    def _mpiexec(tmp_path, *args, script=_MPI_SCRIPT):
        # the launcher next to this python matches mpi4py's MPI
        path = os.pathsep.join(
            [os.path.dirname(sys.executable), os.environ.get("PATH", "")]
        )
        mpiexec = shutil.which("mpiexec", path=path)
        if mpiexec is None:
            pytest.skip("mpiexec is not available")

        path = tmp_path / "run.py"
        path.write_text(script)
        root = os.path.dirname(os.path.dirname(socca.__file__))
        # on the CPU: more ranks than GPUs is refused
        env = dict(os.environ, PYTHONPATH=root, JAX_PLATFORMS="cpu")
        process = subprocess.Popen(
            [mpiexec, "-n", "2", sys.executable, str(path), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            out, _ = process.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            pytest.fail("the MPI run hung")
        lines = [line.split() for line in out.splitlines()]
        return [
            (int(line[1]), line[2]) for line in lines if line[:1] == ["RESULT"]
        ]

    def test_emcee_checkpoint(self, tmp_path):
        """An emcee run with a checkpoint finishes under MPI."""
        results = dict(
            self._mpiexec(tmp_path, "emcee", str(tmp_path / "e.h5"), "fresh")
        )
        assert results.keys() == {0, 1}
        assert len(set(results.values())) == 1
        assert results[0].isdigit()

    def test_dynesty(self, tmp_path):
        """A dynesty run finishes under MPI."""
        results = dict(
            self._mpiexec(tmp_path, "dynesty", str(tmp_path / "d.h5"), "fresh")
        )
        assert results.keys() == {0, 1}
        assert results[0].isdigit() and results[0] == results[1]

    def test_optimizer(self, tmp_path):
        """The optimizer starts are spread over the ranks."""
        results = dict(
            self._mpiexec(tmp_path, "optimizer", str(tmp_path / "o"), "fresh")
        )
        assert results.keys() == {0, 1}
        assert results[0].startswith("3:") and results[0] == results[1]

    def test_late_worker(self, tmp_path):
        """A worker that starts after the master created the checkpoint."""
        results = dict(
            self._mpiexec(tmp_path, "emcee", str(tmp_path / "e.h5"), "late")
        )
        assert results.keys() == {0, 1}
        assert results[0].isdigit() and results[0] == results[1]

    def test_refused_resume(self, tmp_path):
        """A refused resume stops the workers too."""
        checkpoint = str(tmp_path / "n.h5")
        self._mpiexec(tmp_path, "nautilus", checkpoint, "fresh")
        results = dict(
            self._mpiexec(tmp_path, "nautilus", checkpoint, "changed")
        )
        assert results == {0: "ValueError", 1: "ValueError"}

    @pytest.mark.parametrize("mode", ["raise", "raise-vectorize"])
    def test_worker_error(self, tmp_path, mode):
        """An error on a worker stops every rank."""
        results = dict(
            self._mpiexec(tmp_path, "nautilus", str(tmp_path / "n.h5"), mode)
        )
        assert results == {0: "RuntimeError", 1: "RuntimeError"}

    def test_vectorize(self, tmp_path):
        """A vectorized run gives the same result on every rank as without."""
        results = [
            dict(self._mpiexec(tmp_path, "nautilus", str(tmp_path / m), m))
            for m in ["plain", "vectorize"]
        ]
        assert results[0].keys() == {0, 1}
        assert results[0] == results[1]
        assert len(set(results[0].values())) == 1
        # The run must succeed: logz is a finite number, not an error name.
        assert np.isfinite(float(results[0][0]))

    def test_emcee_bad_checkpoint(self, tmp_path):
        """A checkpoint that cannot be created stops the workers too."""
        results = dict(
            self._mpiexec(
                tmp_path, "emcee", str(tmp_path / "missing" / "e.h5"), "fresh"
            )
        )
        assert results == {0: "FileNotFoundError", 1: "FileNotFoundError"}

    def test_root_checkpoint(self, tmp_path):
        """A checkpoint given on the master only."""
        results = dict(
            self._mpiexec(tmp_path, "emcee", str(tmp_path / "e.h5"), "root")
        )
        assert results.keys() == {0, 1}
        assert results[0].isdigit() and results[0] == results[1]

    def test_unpicklable_results(self, tmp_path):
        """Results that cannot be sent stop the workers too."""
        results = dict(
            self._mpiexec(
                tmp_path, "nautilus", str(tmp_path / "n.h5"), "unpicklable"
            )
        )
        assert results == {0: "TypeError", 1: "TypeError"}

    @pytest.mark.parametrize(
        "mode, error",
        [
            ("myos", "MyOS:[Errno_2]_No_such_file:_'f.txt'"),
            ("slot", "Slot:slot_2"),
            ("reduce", "Reduce:r"),
        ],
    )
    def test_master_error_type(self, tmp_path, mode, error):
        """Workers raise the master's error, even if it does not unpickle."""
        results = dict(
            self._mpiexec(tmp_path, "nautilus", str(tmp_path / "n.h5"), mode)
        )
        assert results == {0: error, 1: error}

    def test_root_error_ends_workers(self, tmp_path):
        """An uncaught error on the root ends the workers waiting for it."""
        results = self._mpiexec(tmp_path, script=_MPI_ROOT_ERROR_SCRIPT)
        assert results == [(0, "raising")]

    def test_unpicklable_tasks(self, tmp_path):
        """Tasks that fail to (un)pickle raise and keep the ranks in step."""
        results = self._mpiexec(tmp_path, script=_MPI_POOL_SCRIPT)
        assert sorted(results) == [
            (0, "6"),
            (0, "cannot_pickle"),
            (0, "cannot_unpickle"),
            (1, "closed"),
        ]
