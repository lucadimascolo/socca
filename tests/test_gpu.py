"""Tests on the GPU, run in their own processes; skipped without a GPU."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits

from socca import data, fitting, models, noise, priors

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# conftest.py sets JAX_PLATFORMS=cpu for this process; these runs choose
GPU_ENV = {k: v for k, v in os.environ.items() if k != "JAX_PLATFORMS"}
GPU_ENV["PYTHONPATH"] = ROOT


def run_python(code):
    """Run code in a new Python process and return its standard output."""
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=GPU_ENV,
        cwd=ROOT,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout


@pytest.fixture(scope="module")
def gpus():
    """Count the GPUs jax sees when left to choose; skip without one."""
    out = run_python(
        "import jax; print(jax.default_backend(), jax.device_count())"
    ).split()
    if out[-2] != "gpu":
        pytest.skip("jax sees no GPU")
    return int(out[-1])


def _fitter(kind):
    """Make a fitter of a 64x64 image with a PSF, for a model of a kind."""
    n = 64
    header = fits.Header()
    for key, value in dict(
        NAXIS=2,
        NAXIS1=n,
        NAXIS2=n,
        CRPIX1=n / 2 + 0.5,
        CRPIX2=n / 2 + 0.5,
        CRVAL1=180.0,
        CRVAL2=45.0,
        CDELT1=-1e-4,
        CDELT2=1e-4,
        CTYPE1="RA---TAN",
        CTYPE2="DEC--TAN",
    ).items():
        header[key] = value
    rng = np.random.default_rng(1)
    hdu = fits.PrimaryHDU(1.0 + rng.normal(0.0, 0.1, (n, n)), header)
    img = data.Image(hdu, noise=noise.Normal(sigma=0.1))
    y, x = np.mgrid[:11, :11] - 5
    img.addpsf(np.exp(-(x**2 + y**2) / 8.0))

    pos = dict(
        xc=priors.uniform(179.999, 180.001), yc=priors.uniform(44.999, 45.001)
    )
    if kind == "sersic":
        comp = models.Sersic(
            re=priors.loguniform(5e-4, 1e-2),
            Ie=priors.loguniform(0.5, 50.0),
            ns=priors.uniform(0.5, 4.0),
            **pos,
        )
    elif kind == "gnfw":
        comp = models.gNFW(
            rc=priors.loguniform(5e-4, 1e-2),
            Ic=priors.loguniform(0.5, 50.0),
            **pos,
        )
    else:
        comp = models.Disk(
            radial=models.Sersic(
                re=priors.loguniform(5e-4, 1e-2), Ie=1.0, ns=1.0, **pos
            ),
            vertical=models.disk.vertical.HyperSecantHeight(
                zs=5e-4, inc=priors.uniform(0.1, 1.4)
            ),
        )
    mod = models.Model(comp)
    mod.addcomponent(models.Background(a0=priors.uniform(-1.0, 1.0)))
    return fitting.fitter(img=img, mod=mod)


def _evaluate(kind):
    """Return likelihoods, batched likelihoods and a gradient, as a dict."""
    import jax

    fit = _fitter(kind)
    fit.batch_size = 4
    uu = np.random.default_rng(0).uniform(size=(6, len(fit.labels)))
    pp = np.array([np.asarray(fit._prior_transform(u)) for u in uu])
    first = fit._log_likelihood(pp[0])
    return dict(
        platform=next(iter(first.devices())).platform,
        loop=[float(fit._log_likelihood(p)) for p in pp],
        batch=fit._log_likelihood_batch(pp).tolist(),
        grad=np.asarray(jax.grad(fit._log_likelihood)(pp[0])).tolist(),
    )


def _fit():
    """Run a short vectorized nautilus fit; return its samples' shape, log Z."""
    fit = _fitter("sersic")
    fit.run(
        method="nautilus",
        vectorize=True,
        seed=1,
        nlive=50,
        n_like_max=500,
        verbose=False,
    )
    return list(fit.samples.shape), float(fit.logz)


def _on_gpu(name, *args):
    """Call a function of this module on the GPU, in a new process."""
    code = (
        f"import json; from tests.test_gpu import {name}; "
        f"print(json.dumps({name}(*{args!r})))"
    )
    return json.loads(run_python(code).splitlines()[-1])


@pytest.mark.parametrize("kind", ["sersic", "gnfw", "disk"])
def test_likelihood_matches_cpu(gpus, kind):
    """The likelihood, batched or not, and its gradient match the CPU."""
    gpu = _on_gpu("_evaluate", kind)
    cpu = _evaluate(kind)
    assert gpu["platform"] == "gpu" and cpu["platform"] == "cpu"
    assert np.isfinite(cpu["loop"]).all()
    np.testing.assert_allclose(gpu["batch"], gpu["loop"], rtol=1e-12)
    np.testing.assert_allclose(gpu["loop"], cpu["loop"], rtol=1e-9)
    # the GPU sums the gradient's pixel terms in another order
    np.testing.assert_allclose(gpu["grad"], cpu["grad"], rtol=1e-7)


def test_pool_refuses_gpu(gpus):
    """Several workers on the GPU are refused with the way out."""
    out = run_python(
        "from socca.pool.mp import MultiPool\n"
        "try:\n"
        "    MultiPool(2, abs)\n"
        "except ValueError as error:\n"
        "    print(error)\n"
    )
    assert "JAX_PLATFORMS=cpu" in out


def test_vectorized_fit(gpus):
    """A vectorized nautilus fit runs on the GPU."""
    shape, logz = _on_gpu("_fit")
    assert shape[1] == 6 and np.isfinite(logz)


@pytest.mark.mpi
class TestMPI:
    """Under mpiexec, each rank gets its own GPU, or the run is refused."""

    SCRIPT = (
        "import os, socca, jax\n"
        "print('RESULT', jax.default_backend(), "
        "os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)\n"
    )

    @classmethod
    def _mpiexec(cls, ranks):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and len(visible.split(",")) == 1:
            pytest.skip("one GPU set by CUDA_VISIBLE_DEVICES: kept for all")
        path = os.pathsep.join(
            [os.path.dirname(sys.executable), os.environ.get("PATH", "")]
        )
        mpiexec = shutil.which("mpiexec", path=path)
        if mpiexec is None:
            pytest.skip("mpiexec is not available")
        return subprocess.run(
            [mpiexec, "-n", str(ranks), sys.executable, "-c", cls.SCRIPT],
            capture_output=True,
            text=True,
            env=GPU_ENV,
            timeout=120,
        )

    def test_one_gpu_per_rank(self, gpus):
        """Each rank runs on a different GPU."""
        out = self._mpiexec(gpus)
        lines = [line.split() for line in out.stdout.splitlines()]
        results = [line[1:] for line in lines if line[:1] == ["RESULT"]]
        assert len(results) == gpus, out.stderr
        assert {r[0] for r in results} == {"gpu"}
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        ids = visible.split(",") if visible else map(str, range(gpus))
        assert sorted(r[1] for r in results) == sorted(ids)

    def test_more_ranks_than_gpus_raises(self, gpus):
        """More ranks than GPUs on a node is refused."""
        out = self._mpiexec(gpus + 1)
        assert out.returncode != 0
        assert f"{gpus + 1} MPI ranks on this node for {gpus} GPU(s)" in (
            out.stderr
        )
