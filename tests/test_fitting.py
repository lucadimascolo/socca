"""Tests for socca.fitting module."""

import os
import re
from pathlib import Path
from unittest.mock import patch
import subprocess
import sys
import warnings

import jax
import jax.numpy as jp
import numpy as np
import pytest
from astropy.io import fits

import socca.data as data
import socca.fitting as fitting
import socca.fitting.methods.pocomc as pocomc_backend
from socca.fitting.methods.pocomc import _Sampler, _latest_state
from socca.fitting.methods.utils import (
    check_resume,
    circular_quantile,
    circular_recenter,
    get_imp_weights,
    weighted_quantile,
)
import socca.models as models
import socca.noise as noise
import socca.priors as priors
from socca.pool.mp import MultiPool


class TestGetImpWeights:
    """Tests for get_imp_weights function."""

    def test_basic_computation(self):
        """Test basic importance weight computation."""
        logw = np.array([0.0, -1.0, -2.0])
        weights = get_imp_weights(logw)
        assert weights.shape == logw.shape
        assert np.isclose(weights.sum(), 1.0)

    def test_with_logz(self):
        """Test with explicit log-evidence."""
        logw = np.array([0.0, -1.0, -2.0])
        logz = 0.0
        weights = get_imp_weights(logw, logz=logz)
        assert weights.shape == logw.shape
        assert np.isclose(weights.sum(), 1.0)

    def test_with_logz_list(self):
        """Test with log-evidence as list."""
        logw = np.array([0.0, -1.0, -2.0])
        logz = [0.0, 0.1]
        weights = get_imp_weights(logw, logz=logz)
        assert weights.shape == logw.shape
        assert np.isclose(weights.sum(), 1.0)

    def test_uniform_weights(self):
        """Test that equal log-weights give uniform weights."""
        logw = np.array([0.0, 0.0, 0.0])
        weights = get_imp_weights(logw)
        np.testing.assert_allclose(weights, 1 / 3, rtol=1e-5)

    def test_weights_sum_to_one(self):
        """Test that weights sum to 1.0."""
        np.random.seed(42)
        logw = np.random.randn(100)
        weights = get_imp_weights(logw)
        assert np.isclose(weights.sum(), 1.0)


class TestWeightedQuantile:
    """Tests for weighted_quantile (NumPy<2.0-compatible weighted quantile)."""

    def test_uniform_weights_matches_unweighted_quantile(self):
        """Uniform weights must reproduce the plain inverted_cdf quantile."""
        rng = np.random.default_rng(0)
        a = rng.normal(size=500)
        weights = np.ones(500)
        result = weighted_quantile(a, [0.16, 0.50, 0.84], weights)
        expected = np.quantile(a, [0.16, 0.50, 0.84], method="inverted_cdf")
        np.testing.assert_allclose(result, expected)

    def test_nonuniform_weights_shift_the_quantile(self):
        """Heavily up-weighting the low tail should pull the median down."""
        a = np.arange(10.0)
        weights = np.ones(10)
        weights[0] = 100.0
        result = weighted_quantile(a, 0.50, weights)
        assert result < 2.0

    def test_scalar_quantile_returns_scalar_shape(self):
        """A scalar `quantiles` input should drop the leading axis, like np.quantile."""
        a = np.arange(10.0)
        weights = np.ones(10)
        result = weighted_quantile(a, 0.50, weights)
        assert np.asarray(result).shape == ()

    def test_axis0_on_2d_array(self):
        """axis=0 on a 2D array reduces over samples per column independently."""
        rng = np.random.default_rng(1)
        a = rng.normal(size=(300, 4))
        weights = rng.uniform(0.1, 1.0, size=300)
        result = weighted_quantile(a, 0.50, weights, axis=0)
        assert result.shape == (4,)
        for k in range(4):
            expected = weighted_quantile(a[:, k], 0.50, weights)
            assert result[k] == pytest.approx(float(expected))


class TestCircularQuantile:
    """Tests for circular_recenter/circular_quantile (periodic statistics)."""

    def test_wrapped_boundary_quantile(self):
        """A posterior clustered at the wrap point must not be reported as a spurious ~half-period-wide spread by a naive quantile."""
        rng = np.random.default_rng(0)
        n = 20000
        theta = rng.normal(0.0, 0.15, n) % np.pi
        weights = np.ones(n) / n

        naive = weighted_quantile(theta, [0.16, 0.50, 0.84], weights)
        circ = circular_quantile(theta, weights, np.pi, [0.16, 0.50, 0.84])

        # Naive quantile spuriously spans most of the period.
        assert naive[2] - naive[0] > 1.0
        # Circular quantile correctly recovers a tight interval, wrapping
        # through the 0/pi boundary.
        upper = (circ[2] - circ[1] + np.pi / 2.00) % np.pi - np.pi / 2.00
        lower = (circ[1] - circ[0] + np.pi / 2.00) % np.pi - np.pi / 2.00
        assert upper == pytest.approx(0.15, abs=0.02)
        assert lower == pytest.approx(0.15, abs=0.02)

    def test_non_wrapping_matches_naive_quantile(self):
        """Away from the wrap boundary, circular and naive quantiles must agree (circular handling shouldn't distort the ordinary case)."""
        rng = np.random.default_rng(0)
        n = 20000
        theta = rng.normal(np.pi / 2.00, 0.15, n) % np.pi
        weights = np.ones(n) / n

        naive = weighted_quantile(theta, [0.16, 0.50, 0.84], weights)
        circ = circular_quantile(theta, weights, np.pi, [0.16, 0.50, 0.84])

        np.testing.assert_allclose(circ, naive, atol=1e-6)

    def test_recenter_returns_mean_in_range(self):
        """circular_recenter's returned mean must lie in [0, period)."""
        rng = np.random.default_rng(1)
        n = 5000
        theta = rng.normal(0.0, 0.10, n) % np.pi
        weights = np.ones(n) / n

        recentered, mean = circular_recenter(theta, weights, np.pi)
        assert 0.00 <= mean < np.pi
        # Recentered samples no longer straddle the wrap boundary.
        assert recentered.max() - recentered.min() < 1.0

    def test_origin(self):
        """Quantiles and mean are wrapped into [origin, origin + period)."""
        theta = np.random.default_rng(2).normal(-0.02, 0.01, 5000)
        weights = np.ones_like(theta) / theta.size
        q = circular_quantile(theta, weights, np.pi, [0.5], -np.pi / 2)
        assert q[0] == pytest.approx(-0.02, abs=1e-3)
        _, mean = circular_recenter(theta, weights, np.pi, -np.pi / 2)
        assert mean == pytest.approx(-0.02, abs=1e-3)


class TestFitter:
    """Tests for fitter class."""

    @pytest.fixture
    def simple_fitter(self, simple_hdu, gaussian_psf):
        """Create a simple fitter for testing."""
        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        img.addpsf(gaussian_psf)

        xc = simple_hdu.header["CRVAL1"]
        yc = simple_hdu.header["CRVAL2"]

        gaussian = models.Gaussian(
            xc=priors.uniform(xc - 0.01, xc + 0.01),
            yc=priors.uniform(yc - 0.01, yc + 0.01),
            rs=0.005,
            Is=10.0,
        )
        mod = models.Model(gaussian)
        return fitting.fitter(img, mod)

    def test_model_change_detected_without_resync(self, simple_fitter):
        """The fitter notices a model change made after its creation."""
        simple_fitter.mod.components[0].rs = 0.006
        with pytest.raises(ValueError, match="model changed"):
            simple_fitter.getmodel()
        with pytest.raises(ValueError, match="model changed"):
            simple_fitter.parameters()

    def test_array_values_compared_by_value(self, simple_fitter):
        """Fixed array values are compared by value, not by identity."""
        comp = simple_fitter.mod.components[0]
        value = np.array(0.005)
        comp.rs = value
        fit = fitting.fitter(simple_fitter.img, simple_fitter.mod)
        comp.rs = np.array(0.005)  # equal, so not a change
        fit._checkmodel()
        comp.rs = value
        value[...] = 0.006
        with pytest.raises(ValueError, match="model changed"):
            fit._checkmodel()

    def test_old_fit_refused(self, simple_fitter, tmp_path, monkeypatch):
        """Fits from socca 1.4.0 raise a clear error when loaded."""
        getstate = models.base.Component.__getstate__

        def old(self):
            state = getstate(self)
            del state["_format"]  # as socca 1.4.0 pickled it
            return state

        monkeypatch.setattr(models.base.Component, "__getstate__", old)
        simple_fitter.dump(tmp_path / "old.pickle")
        monkeypatch.undo()
        with pytest.raises(ValueError, match="socca 1.4.0 or earlier"):
            fitting.load(tmp_path / "old.pickle")

    def test_unreadable_fit_message(self, tmp_path, monkeypatch):
        """Fits that fail to unpickle point to socca 1.4.0."""
        import dill

        def gone():
            pass

        gone.__module__, gone.__qualname__ = "socca.models", "Model._gone"
        monkeypatch.setattr(models.Model, "_gone", gone, raising=False)
        with open(tmp_path / "old.pickle", "wb") as f:
            dill.dump({"f": gone}, f, byref=True)
        monkeypatch.undo()
        with pytest.raises(ValueError, match="pip install socca==1.4.0"):
            fitting.load(tmp_path / "old.pickle")

    def test_unrelated_load_errors_unchanged(self, simple_fitter, tmp_path):
        """A corrupt file raises its own error, without the 1.4.0 hint."""
        import pickle

        simple_fitter.dump(tmp_path / "fit.pickle")
        data = (tmp_path / "fit.pickle").read_bytes()
        (tmp_path / "cut.pickle").write_bytes(data[: len(data) // 2])
        with pytest.raises(Exception) as err:
            fitting.load(tmp_path / "cut.pickle")
        assert "1.4.0" not in str(err.value)
        assert isinstance(err.value, (EOFError, pickle.UnpicklingError))

    def test_truncation_swap_detected(self, simple_fitter):
        """Swapping a truncation for another type is a model change."""
        trunc = models.radial.truncation
        comp = simple_fitter.mod.components[0]
        comp.truncation = trunc.HyperTangent(rt=0.01, wt=0.001)
        fit = fitting.fitter(simple_fitter.img, simple_fitter.mod)
        comp.truncation = trunc.Exponential(rt=0.01, wt=0.001)
        with pytest.raises(ValueError, match="model changed"):
            fit._checkmodel()

    def test_loaded_fitter_matches_its_model(self, simple_fitter, tmp_path):
        """A dumped and loaded fitter does not see its model as changed."""
        simple_fitter.dump(tmp_path / "fit.pickle")
        fitting.load(tmp_path / "fit.pickle")._checkmodel()

    def test_loaded_fitter_with_lambda(self, simple_fitter, tmp_path):
        """A loaded fitter with a lambda tie does not see its model as changed."""
        comp = simple_fitter.mod.components[0]
        tied = models.Gaussian(
            xc=lambda comp_00_xc: comp_00_xc, yc=comp.yc, rs=0.005, Is=1.0
        )
        simple_fitter.mod.addcomponent(tied)
        fit = fitting.fitter(simple_fitter.img, simple_fitter.mod)
        fit.dump(tmp_path / "fit.pickle")
        fitting.load(tmp_path / "fit.pickle")._checkmodel()

    def test_initialization(self, simple_fitter):
        """Test fitter initialization."""
        assert simple_fitter.img is not None
        assert simple_fitter.mod is not None
        assert simple_fitter.mask is not None
        assert simple_fitter.pdfnoise is not None

    def test_labels_extracted(self, simple_fitter):
        """Test that parameter labels are extracted."""
        assert len(simple_fitter.labels) > 0
        assert all(isinstance(label, str) for label in simple_fitter.labels)

    def test_units_extracted(self, simple_fitter):
        """Test that parameter units are extracted."""
        assert len(simple_fitter.units) > 0
        assert len(simple_fitter.units) == len(simple_fitter.labels)

    def test_plotter_created(self, simple_fitter):
        """Test that Plotter instance is created."""
        from socca.plotting import Plotter

        assert isinstance(simple_fitter.plot, Plotter)

    def test_getmodel(self, simple_fitter):
        """Test _getmodel method."""
        pp = [
            simple_fitter.img.hdu.header["CRVAL1"],
            simple_fitter.img.hdu.header["CRVAL2"],
        ]
        result = simple_fitter._getmodel(pp)
        assert len(result) == 4
        mraw, msmo, mbkg, mneg = result
        assert mraw.shape == simple_fitter.img.data.shape
        assert msmo.shape == simple_fitter.img.data.shape

    def test_log_likelihood_returns_scalar(self, simple_fitter):
        """Test that _log_likelihood returns a scalar."""
        pp = jp.array(
            [
                simple_fitter.img.hdu.header["CRVAL1"],
                simple_fitter.img.hdu.header["CRVAL2"],
            ]
        )
        logL = simple_fitter._log_likelihood(pp)
        assert jp.isscalar(logL) or logL.shape == ()

    def test_log_likelihood_finite(self, simple_fitter):
        """Test that log-likelihood is finite for valid parameters."""
        pp = jp.array(
            [
                simple_fitter.img.hdu.header["CRVAL1"],
                simple_fitter.img.hdu.header["CRVAL2"],
            ]
        )
        logL = simple_fitter._log_likelihood(pp)
        assert jp.isfinite(logL)

    def test_prior_transform(self, simple_fitter):
        """Test _prior_transform method."""
        pp = jp.array([0.5])
        transformed = simple_fitter._prior_transform(pp)
        assert transformed.shape == pp.shape

    def test_prior_transform_bounds(self, simple_fitter):
        """Test that prior transform respects bounds."""
        pp_low = jp.array([0.0])
        pp_high = jp.array([1.0])
        transformed_low = simple_fitter._prior_transform(pp_low)
        transformed_high = simple_fitter._prior_transform(pp_high)
        assert float(transformed_low[0]) < float(transformed_high[0])

    def test_log_prior(self, simple_fitter):
        """Test _log_prior method."""
        theta = jp.array(
            [
                simple_fitter.img.hdu.header["CRVAL1"],
                simple_fitter.img.hdu.header["CRVAL2"],
            ]
        )
        log_prob = simple_fitter._log_prior(theta)
        assert jp.isfinite(log_prob)


class TestFitterWithMultipleParameters:
    """Tests for fitter with multiple free parameters."""

    @pytest.fixture
    def multi_param_fitter(self, simple_hdu, gaussian_psf):
        """Create a fitter with multiple free parameters."""
        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        img.addpsf(gaussian_psf)

        xc = simple_hdu.header["CRVAL1"]
        yc = simple_hdu.header["CRVAL2"]

        beta = models.Beta(
            xc=priors.uniform(xc - 0.01, xc + 0.01),
            yc=priors.uniform(yc - 0.01, yc + 0.01),
            rc=priors.loguniform(0.001, 0.01),
            Ic=1.0,
            beta=0.5,
        )
        mod = models.Model(beta)
        return fitting.fitter(img, mod)

    def test_multiple_labels(self, multi_param_fitter):
        """Test that multiple labels are extracted."""
        assert len(multi_param_fitter.labels) == 3

    def test_prior_transform_multiple(self, multi_param_fitter):
        """Test prior transform with multiple parameters."""
        pp = jp.array([0.5, 0.5, 0.5])
        transformed = multi_param_fitter._prior_transform(pp)
        assert transformed.shape == pp.shape

    def test_log_likelihood_multiple(self, multi_param_fitter):
        """Test log-likelihood with multiple parameters."""
        xc = multi_param_fitter.img.hdu.header["CRVAL1"]
        yc = multi_param_fitter.img.hdu.header["CRVAL2"]
        rc = 0.005
        pp = jp.array([xc, yc, rc])
        logL = multi_param_fitter._log_likelihood(pp)
        assert jp.isfinite(logL)


class TestFitterWithBackground:
    """Tests for fitter with background component."""

    @pytest.fixture
    def fitter_with_background(self, simple_hdu, gaussian_psf):
        """Create a fitter with background component."""
        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        img.addpsf(gaussian_psf)

        xc = simple_hdu.header["CRVAL1"]
        yc = simple_hdu.header["CRVAL2"]

        beta = models.Beta(
            xc=xc,
            yc=yc,
            rc=0.005,
            Ic=priors.loguniform(0.1, 10.0),
            beta=0.5,
        )
        bkg = models.Background(a0=priors.uniform(-1.0, 1.0))

        mod = models.Model(beta)
        mod.addcomponent(bkg)
        return fitting.fitter(img, mod)

    def test_background_parameter_in_labels(self, fitter_with_background):
        """Test that background parameter is in labels."""
        assert any("a0" in label for label in fitter_with_background.labels)

    def test_log_likelihood_with_background(self, fitter_with_background):
        """Test log-likelihood with background component."""
        pp = jp.array([1.0, 0.0])
        logL = fitter_with_background._log_likelihood(pp)
        assert jp.isfinite(logL)


class TestFitterRunMethod:
    """Tests for fitter.run method (without actually running samplers)."""

    @pytest.fixture
    def simple_fitter(self, simple_hdu, gaussian_psf):
        """Create a simple fitter for testing."""
        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        img.addpsf(gaussian_psf)

        xc = simple_hdu.header["CRVAL1"]
        yc = simple_hdu.header["CRVAL2"]

        beta = models.Beta(
            xc=priors.uniform(xc - 0.01, xc + 0.01),
            yc=yc,
            rc=0.005,
            Ic=1.0,
            beta=0.5,
        )
        mod = models.Model(beta)
        return fitting.fitter(img, mod)

    def test_invalid_method_raises_error(self, simple_fitter):
        """Test that invalid method raises ValueError."""
        with pytest.raises(ValueError, match="Unknown sampling method"):
            simple_fitter.run(method="invalid_method")


class TestPeriodicAutoDetection:
    """Tests for automatic periodic-prior detection in fitter.run()."""

    @pytest.fixture
    def periodic_fitter(self, simple_hdu, gaussian_psf):
        """Fitter with a free theta prior spanning a full (pi) period."""
        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        xc = simple_hdu.header["CRVAL1"]
        yc = simple_hdu.header["CRVAL2"]

        gaussian = models.Gaussian(
            xc=priors.uniform(xc - 0.01, xc + 0.01),
            yc=priors.uniform(yc - 0.01, yc + 0.01),
            rs=0.005,
            Is=10.0,
            theta=priors.uniform(0.00, np.pi),
        )
        mod = models.Model(gaussian)
        return fitting.fitter(img=img, mod=mod)

    def test_fit_periodic_populated(self, periodic_fitter):
        """fit.periodic is parallel to fit.labels: pi at theta's position, None everywhere else."""
        assert len(periodic_fitter.periodic) == len(periodic_fitter.labels)
        theta_idx = periodic_fitter.labels.index("comp_00_theta")
        assert periodic_fitter.periodic[theta_idx] == pytest.approx(np.pi)
        assert all(
            p is None
            for i, p in enumerate(periodic_fitter.periodic)
            if i != theta_idx
        )

    def test_getquantiles_uses_circular_for_periodic_columns(
        self, periodic_fitter
    ):
        """fitter.getquantiles dispatches per column: circular_quantile for periodic parameters, plain weighted quantile otherwise."""
        rng = np.random.default_rng(0)
        n = 2000
        theta_idx = periodic_fitter.labels.index("comp_00_theta")
        n_free = len(periodic_fitter.labels)

        samples = rng.normal(0.5, 0.05, (n, n_free))
        samples[:, theta_idx] = rng.normal(0.0, 0.10, n) % np.pi
        weights = np.ones(n) / n

        periodic_fitter.samples = samples
        periodic_fitter.weights = weights

        qvals = periodic_fitter.getquantiles([0.16, 0.50, 0.84])
        assert qvals.shape == (n_free, 3)

        expected_theta = circular_quantile(
            samples[:, theta_idx], weights, np.pi, [0.16, 0.50, 0.84]
        )
        np.testing.assert_allclose(qvals[theta_idx], expected_theta)

        other_idx = 0 if theta_idx != 0 else 1
        expected_other = weighted_quantile(
            samples[:, other_idx], [0.16, 0.50, 0.84], weights
        )
        np.testing.assert_allclose(qvals[other_idx], expected_other)

    @pytest.mark.parametrize(
        "low, high, circular",
        [
            (-np.pi / 2, np.pi / 2, True),
            (-0.3, 0.3, False),
            (0.0, 3.1416, False),
        ],
    )
    def test_periodic_median_in_prior_range(
        self, simple_hdu, low, high, circular
    ):
        """A theta posterior just below 0 keeps its sign, wrapping or not."""
        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        gaussian = models.Gaussian(
            xc=simple_hdu.header["CRVAL1"],
            yc=simple_hdu.header["CRVAL2"],
            rs=0.005,
            Is=10.0,
            theta=priors.uniform(low, high),
        )
        fit = fitting.fitter(img=img, mod=models.Model(gaussian))
        theta = np.random.default_rng(3).normal(-0.02, 0.01, 4000)
        if low >= 0:
            theta = theta % np.pi
        fit.samples, fit.weights = theta[:, None], np.ones(4000) / 4000
        assert (fit._circular()[0] is not None) == circular
        median = fit.getquantiles([0.5])[0, 0]
        expected = np.pi - 0.02 if low >= 0 else -0.02
        assert median == pytest.approx(expected, abs=2e-3)

        with patch("socca.plotting.corner.corner") as corner_mock:
            with patch("socca.plotting.plt.show"):
                fit.plot.corner()
        plotted = corner_mock.call_args.kwargs["data"][:, 0]
        assert np.median(plotted) == pytest.approx(expected, abs=2e-3)

    def test_nautilus_auto_injects_periodic(self, periodic_fitter):
        """A full-period theta prior gets forwarded as periodic=[...] to nautilus.Sampler, without warning again at run() time (the warning already fired when theta's prior was set)."""
        import socca.fitting.methods.nautilus as nautilus_mod

        theta_idx = periodic_fitter.labels.index("comp_00_theta")
        n_free = len(periodic_fitter.labels)

        with patch.object(
            nautilus_mod.nautilus, "Sampler", autospec=True
        ) as mock_cls:
            inst = mock_cls.return_value
            inst.posterior.return_value = (
                np.zeros((5, n_free)),
                np.zeros(5),
                None,
            )
            inst.log_z = -1.0
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                periodic_fitter.run(method="nautilus", n_live=10)
            msgs = [str(wi.message) for wi in w]

        assert not any("periodic" in m.lower() for m in msgs)
        assert mock_cls.call_args.kwargs["periodic"] == [theta_idx]

    @pytest.mark.parametrize("turns, wraps", [(2.0, True), (1.5, False)])
    def test_auto_periodic_needs_whole_periods(self, simple_hdu, turns, wraps):
        """Only priors spanning whole periods wrap onto equivalent values."""
        import socca.fitting.methods.nautilus as nautilus_mod

        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        gaussian = models.Gaussian(
            xc=simple_hdu.header["CRVAL1"],
            yc=simple_hdu.header["CRVAL2"],
            rs=0.005,
            Is=priors.uniform(0.0, 20.0),
            theta=priors.uniform(0.0, turns * np.pi),
        )
        fit = fitting.fitter(img=img, mod=models.Model(gaussian))
        n_free = len(fit.labels)
        with patch.object(
            nautilus_mod.nautilus, "Sampler", autospec=True
        ) as mock_cls:
            inst = mock_cls.return_value
            inst.posterior.return_value = (
                np.zeros((5, n_free)),
                np.zeros(5),
                None,
            )
            inst.log_z = -1.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit.run(method="nautilus", n_live=10)
        assert ("periodic" in mock_cls.call_args.kwargs) == wraps

    def test_explicit_periodic_overrides_auto_detection(self, periodic_fitter):
        """Passing periodic= explicitly suppresses auto-detection and is forwarded as-is."""
        import socca.fitting.methods.nautilus as nautilus_mod

        n_free = len(periodic_fitter.labels)

        with patch.object(
            nautilus_mod.nautilus, "Sampler", autospec=True
        ) as mock_cls:
            inst = mock_cls.return_value
            inst.posterior.return_value = (
                np.zeros((5, n_free)),
                np.zeros(5),
                None,
            )
            inst.log_z = -1.0
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                periodic_fitter.run(method="nautilus", n_live=10, periodic=[])
            msgs = [str(wi.message) for wi in w]

        assert not any("periodic" in m.lower() for m in msgs)
        assert mock_cls.call_args.kwargs["periodic"] == []

    def test_explicit_periodic_accepts_parameter_names(self, periodic_fitter):
        """periodic=[...] accepts fit.labels parameter names, resolved to indices before being forwarded to the sampler."""
        import socca.fitting.methods.nautilus as nautilus_mod

        theta_idx = periodic_fitter.labels.index("comp_00_theta")
        n_free = len(periodic_fitter.labels)

        with patch.object(
            nautilus_mod.nautilus, "Sampler", autospec=True
        ) as mock_cls:
            inst = mock_cls.return_value
            inst.posterior.return_value = (
                np.zeros((5, n_free)),
                np.zeros(5),
                None,
            )
            inst.log_z = -1.0
            periodic_fitter.run(
                method="nautilus",
                n_live=10,
                periodic=["comp_00_theta"],
            )

        assert mock_cls.call_args.kwargs["periodic"] == [theta_idx]

    def test_explicit_periodic_rejects_unknown_name(self, periodic_fitter):
        """An unknown parameter name in periodic=[...] raises a clear error instead of silently mis-indexing."""
        with pytest.raises(ValueError, match="not a free parameter"):
            periodic_fitter.run(
                method="nautilus", n_live=10, periodic=["not_a_real_param"]
            )

    def test_numpyro_never_receives_periodic(self, periodic_fitter):
        """Backend gating: numpyro must never get an auto-injected periodic kwarg -- run_numpyro forwards leftover kwargs straight into mcmc.run(), which would TypeError on an unrecognized one."""
        import socca.fitting.methods.numpyro as numpyro_mod

        with patch.object(
            numpyro_mod.numpyro.infer, "MCMC", autospec=True
        ) as mock_mcmc_cls:
            inst = mock_mcmc_cls.return_value
            inst.get_samples.return_value = {
                label: np.zeros(5) for label in periodic_fitter.labels
            }
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                periodic_fitter.run(
                    method="numpyro", num_warmup=5, num_samples=5
                )
            msgs = [str(wi.message) for wi in w]

        assert not any("periodic" in m.lower() for m in msgs)
        assert "periodic" not in inst.run.call_args.kwargs


class TestNumpyroDevices:
    """Tests for running numpyro chains on several CPU devices."""

    def test_set_host_device_count_after_import(self):
        """Importing socca leaves the CPU device count to the user."""
        code = (
            "import socca, numpyro; numpyro.set_host_device_count(2); "
            "import jax; print(jax.local_device_count())"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=dict(os.environ, JAX_PLATFORMS="cpu"),
        )
        assert out.stdout.split()[-1] == "2", out.stderr


class TestFitterIntegration:
    """Integration tests for the full fitting workflow (light tests)."""

    @pytest.fixture
    def mock_data_and_model(self, simple_hdu, gaussian_psf):
        """Create mock data and model for integration testing."""
        np.random.seed(42)
        shape = simple_hdu.data.shape

        y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
        cx, cy = shape[1] / 2, shape[0] / 2
        sigma = 5.0
        mock_source = 10.0 * np.exp(
            -((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2)
        )
        mock_noise = np.random.normal(0, 0.5, shape)
        mock_data = mock_source + mock_noise

        hdu = fits.PrimaryHDU(
            data=mock_data.astype(np.float64), header=simple_hdu.header
        )
        img = data.Image(hdu, noise=noise.Normal(sigma=0.5))
        img.addpsf(gaussian_psf)

        xc = hdu.header["CRVAL1"]
        yc = hdu.header["CRVAL2"]

        beta = models.Beta(
            xc=xc,
            yc=yc,
            rc=0.005,
            Ic=priors.loguniform(1.0, 100.0),
            beta=0.5,
        )
        mod = models.Model(beta)
        return fitting.fitter(img, mod)

    def test_can_create_fitter(self, mock_data_and_model):
        """Test that fitter can be created with mock data."""
        assert mock_data_and_model is not None

    def test_likelihood_evaluates(self, mock_data_and_model):
        """Test that likelihood can be evaluated on mock data."""
        pp = jp.array([10.0])
        logL = mock_data_and_model._log_likelihood(pp)
        assert jp.isfinite(logL)

    def test_prior_transform_evaluates(self, mock_data_and_model):
        """Test that prior transform can be evaluated."""
        pp = jp.array([0.5])
        transformed = mock_data_and_model._prior_transform(pp)
        assert jp.isfinite(transformed[0])


class TestFitterResponseAndExposure:
    """Tests for fitter with response and exposure maps."""

    @pytest.fixture
    def fitter_with_resp_exp(self, simple_hdu, gaussian_psf):
        """Create a fitter with non-uniform response and exposure."""
        resp_map = np.ones(simple_hdu.data.shape) * 0.9
        exp_map = np.ones(simple_hdu.data.shape) * 100.0

        header = simple_hdu.header.copy()
        resp_hdu = fits.PrimaryHDU(data=resp_map, header=header)
        exp_hdu = fits.PrimaryHDU(data=exp_map, header=header)

        img = data.Image(
            simple_hdu,
            response=resp_hdu,
            exposure=exp_hdu,
            noise=noise.Normal(sigma=0.1),
        )
        img.addpsf(gaussian_psf)

        xc = simple_hdu.header["CRVAL1"]
        yc = simple_hdu.header["CRVAL2"]

        beta = models.Beta(
            xc=priors.uniform(xc - 0.01, xc + 0.01),
            yc=yc,
            rc=0.005,
            Ic=1.0,
            beta=0.5,
        )
        mod = models.Model(beta)
        return fitting.fitter(img, mod)

    def test_response_applied(self, fitter_with_resp_exp):
        """Test that response is considered in model evaluation."""
        assert not np.all(np.array(fitter_with_resp_exp.img.response) == 1.0)

    def test_exposure_applied(self, fitter_with_resp_exp):
        """Test that exposure is considered in model evaluation."""
        assert not np.all(np.array(fitter_with_resp_exp.img.exposure) == 1.0)

    def test_getmodel_with_resp_exp(self, fitter_with_resp_exp):
        """Test _getmodel with response and exposure."""
        pp = [fitter_with_resp_exp.img.hdu.header["CRVAL1"]]
        result = fitter_with_resp_exp._getmodel(pp)
        assert len(result) == 4


@pytest.mark.slow
class TestSamplerIntegration:
    """Integration tests that run actual samplers with minimal iterations.

    These tests are marked as slow and can be skipped with:
        pytest -m "not slow"

    To run only these tests:
        pytest -m slow
    """

    @pytest.fixture
    def multi_param_fitter(self, simple_hdu, gaussian_psf):
        """Create a fitter with 2+ parameters for sampler testing.

        Note: Nautilus requires at least 2 parameters.
        Uses Gaussian model to match the Gaussian data in simple_hdu fixture.
        """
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

    def test_nautilus_sampler(self, multi_param_fitter, tmp_path):
        """Test that nautilus sampler runs and produces valid output."""
        checkpoint = tmp_path / "nautilus_test.hdf5"
        multi_param_fitter.run(
            method="nautilus",
            n_live=1000,
            n_like_max=5000,
            checkpoint=str(checkpoint),
            verbose=False,
            resume=False,
        )

        assert hasattr(multi_param_fitter, "samples")
        assert hasattr(multi_param_fitter, "weights")
        assert hasattr(multi_param_fitter, "logz")
        assert multi_param_fitter.samples.shape[0] > 0
        assert multi_param_fitter.samples.shape[1] == 2
        assert (
            len(multi_param_fitter.weights)
            == multi_param_fitter.samples.shape[0]
        )
        assert np.isfinite(multi_param_fitter.logz)

    def test_dynesty_sampler(self, multi_param_fitter):
        """Test that dynesty sampler runs and produces valid output."""
        multi_param_fitter.run(
            method="dynesty",
            nlive=1000,
            maxiter=5000,
            resume=False,
        )

        assert hasattr(multi_param_fitter, "samples")
        assert hasattr(multi_param_fitter, "weights")
        assert hasattr(multi_param_fitter, "logz")
        assert multi_param_fitter.samples.shape[0] > 0
        assert multi_param_fitter.samples.shape[1] == 2
        assert (
            len(multi_param_fitter.weights)
            == multi_param_fitter.samples.shape[0]
        )
        assert np.isfinite(multi_param_fitter.logz)

    @pytest.mark.xfail(
        reason="pocomc's Student-t fitting can fail in pytest due to "
        "environment-specific random state issues. Works in standalone scripts.",
        raises=ValueError,
    )
    def test_pocomc_sampler(self, multi_param_fitter):
        """Test that pocomc sampler runs and produces valid output."""
        multi_param_fitter.run(
            method="pocomc", n_effective=1000, n_active=500, resume=False
        )

        assert hasattr(multi_param_fitter, "samples")
        assert hasattr(multi_param_fitter, "weights")
        assert hasattr(multi_param_fitter, "logz")
        assert multi_param_fitter.samples.shape[0] > 0
        assert multi_param_fitter.samples.shape[1] == 2
        assert (
            len(multi_param_fitter.weights)
            == multi_param_fitter.samples.shape[0]
        )
        assert np.isfinite(multi_param_fitter.logz)

    def test_emcee_sampler(self, multi_param_fitter, tmp_path):
        """Test that emcee sampler runs and produces valid output."""
        checkpoint = tmp_path / "emcee_test.hdf5"
        multi_param_fitter.run(
            method="emcee",
            nwalkers=20,
            nsteps=500,
            discard=100,
            thin=1,
            checkpoint=str(checkpoint),
            progress=False,
            resume=False,
        )

        assert hasattr(multi_param_fitter, "samples")
        assert hasattr(multi_param_fitter, "weights")
        assert hasattr(multi_param_fitter, "sampler")
        assert multi_param_fitter.samples.shape[0] > 0
        assert multi_param_fitter.samples.shape[1] == 2
        assert (
            len(multi_param_fitter.weights)
            == multi_param_fitter.samples.shape[0]
        )
        assert np.allclose(multi_param_fitter.weights, 1.0)

    def test_emcee_with_convergence(self, multi_param_fitter, tmp_path):
        """Test emcee with convergence checking enabled."""
        checkpoint = tmp_path / "emcee_converge_test.hdf5"
        multi_param_fitter.run(
            method="emcee",
            nwalkers=20,
            nsteps=1000,
            converge=True,
            check_every=100,
            tau_factor=10,
            checkpoint=str(checkpoint),
            progress=False,
            resume=False,
        )

        assert hasattr(multi_param_fitter, "samples")
        assert hasattr(multi_param_fitter, "tau_history")
        assert multi_param_fitter.samples.shape[0] > 0

    def test_emcee_resume(self, multi_param_fitter, tmp_path):
        """Test emcee checkpoint and resume functionality."""
        checkpoint = tmp_path / "emcee_resume_test.hdf5"

        multi_param_fitter.run(
            method="emcee",
            nwalkers=20,
            nsteps=200,
            discard=0,
            checkpoint=str(checkpoint),
            progress=False,
            resume=False,
        )
        initial_iterations = multi_param_fitter.sampler.iteration

        multi_param_fitter.run(
            method="emcee",
            nwalkers=20,
            nsteps=400,
            discard=0,
            checkpoint=str(checkpoint),
            progress=False,
            resume=True,
        )
        final_iterations = multi_param_fitter.sampler.iteration

        assert final_iterations > initial_iterations
        assert final_iterations == 400

    def test_emcee_nwalkers_minimum(self, multi_param_fitter, tmp_path):
        """Test that emcee enforces minimum nwalkers = 2 * ndim."""
        checkpoint = tmp_path / "emcee_nwalkers_test.hdf5"
        ndim = 2

        multi_param_fitter.run(
            method="emcee",
            nwalkers=1,
            nsteps=100,
            discard=0,
            checkpoint=str(checkpoint),
            progress=False,
            resume=False,
        )

        assert multi_param_fitter.sampler.nwalkers >= 2 * ndim

    def test_sampler_results_reasonable(
        self, simple_hdu, gaussian_psf, tmp_path
    ):
        """Test that sampler finds approximately correct parameter values."""
        xc_true = simple_hdu.header["CRVAL1"]
        yc_true = simple_hdu.header["CRVAL2"]

        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        img.addpsf(gaussian_psf)

        beta = models.Beta(
            xc=priors.uniform(xc_true - 0.01, xc_true + 0.01),
            yc=priors.uniform(yc_true - 0.01, yc_true + 0.01),
            rc=0.005,
            Ic=1.0,
            beta=0.5,
        )
        mod = models.Model(beta)
        fit = fitting.fitter(img, mod)

        checkpoint = tmp_path / "test_reasonable.hdf5"
        fit.run(
            method="nautilus",
            n_live=2000,
            n_like_max=5000,
            checkpoint=str(checkpoint),
            verbose=False,
            resume=False,
        )

        xc_mean = np.average(fit.samples[:, 0], weights=fit.weights)
        yc_mean = np.average(fit.samples[:, 1], weights=fit.weights)
        assert abs(xc_mean - xc_true) < 0.01
        assert abs(yc_mean - yc_true) < 0.01


def _gaussian_fitter(hdu, scale=1.0, width=0.01, positive=False, shift=0.0):
    """Fitter for a Gaussian with a free centre."""
    hdu = fits.PrimaryHDU(data=hdu.data * scale, header=hdu.header)
    img = data.Image(hdu, noise=noise.Normal(sigma=0.1))
    xc, yc = hdu.header["CRVAL1"] + shift, hdu.header["CRVAL2"]
    gaussian = models.Gaussian(
        xc=priors.uniform(xc - width, xc + width),
        yc=priors.uniform(yc - width, yc + width),
        rs=0.005,
        Is=priors.uniform(-10.0, 20.0) if positive else 10.0,
    )
    return fitting.fitter(
        img=img, mod=models.Model(gaussian, positive=positive)
    )


class TestResume:
    """Resuming uses the current options, likelihood and prior."""

    @staticmethod
    def _dynesty(tmp_path, **kwargs):
        checkpoint = str(tmp_path / "d")
        return dict(kwargs, method="dynesty", nlive=50, checkpoint=checkpoint)

    def test_check_resume(self):
        """Matching saved values pass, others raise, nothing saved passes."""
        points = np.arange(12.0).reshape(6, 2)
        saved = points.sum(1)
        check_resume("ckpt", np.sum, points, saved)
        check_resume("ckpt", np.sum, points[:0], saved[:0])
        with pytest.raises(ValueError, match="ckpt was made with"):
            check_resume("ckpt", np.sum, points, saved + 1e-3)
        with pytest.raises(ValueError, match="ckpt was made with"):
            check_resume("ckpt", np.sum, points * 1e-12, saved * 2e-12)
        with pytest.raises(ValueError, match="ckpt was made with"):
            check_resume("ckpt", np.sum, points, (saved + 1) * (1 + 1e-9))
        check_resume("ckpt", lambda p: -np.inf, points, np.full(6, -1e300))
        check_resume("ckpt", lambda p: np.nan, points, np.full(6, np.nan))
        with pytest.raises(ValueError, match="Cannot evaluate .* ckpt"):
            check_resume("ckpt", lambda p: p[3], points, saved)

    @pytest.mark.parametrize(
        "change, ncores",
        [
            ({"scale": 2.0}, None),
            pytest.param({"width": 0.02}, 2, marks=pytest.mark.slow),
        ],
    )
    def test_dynesty(self, simple_hdu, tmp_path, change, ncores):
        """A dynesty run resumes the same model and refuses a changed one."""
        kwargs = self._dynesty(tmp_path, ncores=ncores)
        first = _gaussian_fitter(simple_hdu)
        first.run(maxiter=100, add_live=False, resume=False, **kwargs)
        with pytest.raises(ValueError, match="different model"):
            _gaussian_fitter(simple_hdu, **change).run(**kwargs)
        fit = _gaussian_fitter(simple_hdu)
        fit.run(**kwargs)
        assert len(fit.samples) > len(first.samples)
        assert np.isfinite(fit.logz)

    def test_dynesty_finished(self, simple_hdu, tmp_path):
        """A finished dynesty run continues to a stricter dlogz."""
        kwargs = self._dynesty(tmp_path)
        first = _gaussian_fitter(simple_hdu)
        first.run(dlogz=50.0, resume=False, **kwargs)
        same = _gaussian_fitter(simple_hdu)
        same.run(dlogz=50.0, **kwargs)
        assert len(same.samples) == len(first.samples)
        fit = _gaussian_fitter(simple_hdu)
        fit.run(**kwargs)
        assert len(fit.samples) > len(first.samples)
        assert np.isfinite(fit.logz)

    def test_dynesty_infinite_likelihood(self, simple_hdu, tmp_path):
        """Live points at -inf likelihood do not block resuming."""
        kwargs = self._dynesty(tmp_path)
        _gaussian_fitter(simple_hdu, positive=True).run(
            maxiter=5, add_live=False, resume=False, **kwargs
        )
        fit = _gaussian_fitter(simple_hdu, positive=True)
        fit.run(maxiter=50, **kwargs)
        assert np.isfinite(fit.logz)

    def test_dynesty_uses_current_fitter(self, simple_hdu, tmp_path):
        """A resumed dynesty run evaluates the current fitter, not a copy."""
        import dynesty

        restored = []
        restore = dynesty.NestedSampler.restore

        def capture(*args, **kwargs):
            restored.append(restore(*args, **kwargs))
            return restored[-1]

        kwargs = self._dynesty(tmp_path)
        _gaussian_fitter(simple_hdu).run(maxiter=100, resume=False, **kwargs)
        fit = _gaussian_fitter(simple_hdu)
        with patch.object(dynesty.NestedSampler, "restore", capture):
            fit.run(maxiter=200, **kwargs)
        sampler = restored[0]
        for func in [
            sampler.loglikelihood.loglikelihood.func,
            sampler.prior_transform.func,
        ]:
            assert func.__closure__[0].cell_contents is fit

    @pytest.mark.parametrize("first, then", [(2, None), (None, 2)])
    @pytest.mark.slow
    def test_dynesty_pool_switch(self, simple_hdu, tmp_path, first, then):
        """A dynesty run resumes after switching between serial and a pool."""
        kwargs = self._dynesty(tmp_path)
        _gaussian_fitter(simple_hdu).run(
            maxiter=100, resume=False, ncores=first, **kwargs
        )
        fit = _gaussian_fitter(simple_hdu)
        fit.run(maxiter=200, ncores=then, **kwargs)
        assert np.isfinite(fit.logz)

    @pytest.mark.parametrize("change", [{"scale": 2.0}, {"width": 0.02}])
    def test_emcee(self, simple_hdu, tmp_path, change):
        """An emcee run resumes the same model and refuses a changed one."""
        kwargs = dict(
            method="emcee",
            nwalkers=8,
            checkpoint=str(tmp_path / "emcee.hdf5"),
            progress=False,
        )
        _gaussian_fitter(simple_hdu).run(nsteps=20, resume=False, **kwargs)
        fit = _gaussian_fitter(simple_hdu)
        fit.run(nsteps=40, **kwargs)
        assert fit.sampler.iteration == 40
        with pytest.raises(ValueError, match="different model"):
            _gaussian_fitter(simple_hdu, **change).run(nsteps=60, **kwargs)

    @pytest.mark.parametrize("change", [{"scale": 2.0}, {"shift": 0.001}])
    @pytest.mark.slow
    def test_pocomc(self, simple_hdu, tmp_path, change):
        """A pocomc run resumes the same model and refuses a changed one."""
        kwargs = dict(
            method="pocomc",
            nlive=50,
            n_total=100,
            n_evidence=100,
            save_every=2,
            checkpoint=str(tmp_path / "p[1]"),
        )
        _gaussian_fitter(simple_hdu).run(**kwargs)
        (tmp_path / "p[1]_pocomc_dump" / "pmc_final.state").unlink()
        with pytest.raises(ValueError, match="different model"):
            _gaussian_fitter(simple_hdu, **change).run(**kwargs)
        fit = _gaussian_fitter(simple_hdu)
        fit.run(**kwargs)
        assert np.isfinite(fit.logz)

    @pytest.mark.parametrize("change", [{"scale": 2.0}, {"width": 0.02}])
    def test_nautilus(self, simple_hdu, tmp_path, change):
        """A nautilus run resumes the same model and refuses a changed one."""
        kwargs = dict(
            method="nautilus",
            n_live=100,
            checkpoint=str(tmp_path / "nautilus.hdf5"),
            verbose=False,
        )
        _gaussian_fitter(simple_hdu).run(
            n_like_max=500, resume=False, **kwargs
        )
        _gaussian_fitter(simple_hdu).run(n_like_max=1000, **kwargs)
        with pytest.raises(ValueError, match="different model"):
            _gaussian_fitter(simple_hdu, **change).run(
                n_like_max=1500, **kwargs
            )

    def test_no_default_checkpoint(self, simple_hdu, tmp_path, monkeypatch):
        """Without a checkpoint, emcee writes and resumes nothing."""
        monkeypatch.chdir(tmp_path)
        _gaussian_fitter(simple_hdu).run(
            method="emcee", nwalkers=8, nsteps=5, progress=False
        )
        assert not list(tmp_path.iterdir())

    def test_pocomc_latest_state(self, tmp_path):
        """Resuming pocomc takes the latest iteration, then the final state."""
        for tag in ["10", "90", "110"]:
            (tmp_path / f"pmc_{tag}.state").touch()
        assert _latest_state(str(tmp_path)).endswith("pmc_110.state")
        (tmp_path / "pmc_final.state").touch()
        assert _latest_state(str(tmp_path)).endswith("pmc_final.state")
        assert _latest_state(str(tmp_path / "missing")) is None

    def test_pocomc_load_state(self, tmp_path):
        """A loaded pocomc state keeps the current functions."""
        prior = priors.pocomcPrior(
            [priors.uniform(0.0, 1.0), priors.uniform(0.0, 1.0)]
        )
        old = _Sampler(likelihood=lambda x: 0.0, prior=prior, n_active=10)
        old.t = 7
        old.pbar = None
        old.save_state(tmp_path / "pmc_7.state")
        new = _Sampler(likelihood=lambda x: 1.0, prior=prior, n_active=10)
        new.load_state(tmp_path / "pmc_7.state")
        assert new.t == 7
        assert new.log_likelihood(np.zeros(2)) == 1.0

    @pytest.mark.parametrize(
        "method, kwargs",
        [
            ("emcee", dict(nwalkers=8, nsteps=5, progress=False)),
            pytest.param(
                "pocomc",
                dict(nlive=50, n_total=100, n_evidence=100),
                marks=pytest.mark.slow,
            ),
        ],
    )
    @pytest.mark.parametrize("path", [str, Path, os.fsencode])
    def test_existing_checkpoint_raises(
        self, simple_hdu, tmp_path, method, kwargs, path
    ):
        """With resume=False, an existing checkpoint is kept and refused."""
        kwargs = dict(
            kwargs, method=method, checkpoint=path(tmp_path / "c[1]")
        )
        _gaussian_fitter(simple_hdu).run(**kwargs)
        files = sorted(tmp_path.rglob("*"))
        with pytest.raises(ValueError, match="exists: resume it"):
            _gaussian_fitter(simple_hdu).run(resume=False, **kwargs)
        assert sorted(tmp_path.rglob("*")) == files

    @pytest.mark.slow
    def test_pocomc_output_dir(self, simple_hdu, tmp_path, monkeypatch):
        """A resumed pocomc run writes to the current checkpoint."""
        kwargs = dict(method="pocomc", nlive=50, n_total=100, n_evidence=100)
        monkeypatch.chdir(tmp_path)
        _gaussian_fitter(simple_hdu).run(
            checkpoint="c", save_every=2, **kwargs
        )
        (tmp_path / "c_pocomc_dump" / "pmc_final.state").unlink()
        (tmp_path / "other").mkdir()
        monkeypatch.chdir(tmp_path / "other")
        _gaussian_fitter(simple_hdu).run(
            checkpoint=str(tmp_path / "c"), save_every=2, **kwargs
        )
        assert not (tmp_path / "other" / "c_pocomc_dump").exists()
        assert (tmp_path / "c_pocomc_dump" / "pmc_final.state").exists()

    @pytest.mark.slow
    def test_pocomc_suffix(self, simple_hdu, tmp_path):
        """Only trailing extensions are taken off a pocomc checkpoint."""
        (tmp_path / "a.h5dir").mkdir()
        _gaussian_fitter(simple_hdu).run(
            method="pocomc",
            nlive=50,
            n_total=100,
            n_evidence=100,
            checkpoint=str(tmp_path / "a.h5dir" / "r.h5"),
        )
        assert (tmp_path / "a.h5dir" / "r_pocomc_dump").is_dir()


@pytest.mark.slow
class TestPocoMC:
    """pocomc results."""

    def test_pocomc_infinite_likelihood(self, simple_hdu):
        """Prior draws with -inf likelihood do not stop pocomc."""
        fit = _gaussian_fitter(simple_hdu, positive=True)
        fit.run(method="pocomc", nlive=100, progress=False)
        assert np.isfinite(fit.logz)

    def test_pocomc_log_weights(self, simple_hdu, monkeypatch):
        """Results of pocomc use its log-weights, exponentiated once."""
        logw = np.log(np.array([0.1, 0.2, 0.7]))

        class Fake:
            def __init__(self, **kwargs):
                pass

            def run(self, **kwargs):
                pass

            def posterior(self, return_logw=False):
                weights = logw if return_logw else np.exp(logw)
                return np.zeros((3, 2)), weights, None, None

            def evidence(self):
                return 0.0, 0.0

        monkeypatch.setattr(pocomc_backend, "_Sampler", Fake)
        fit = _gaussian_fitter(simple_hdu)
        fit.run(method="pocomc", progress=False)
        np.testing.assert_allclose(fit.weights, [0.1, 0.2, 0.7])

    def test_pocomc_seed(self, simple_hdu):
        """Runs of pocomc with the same seed return the same samples."""
        kwargs = dict(method="pocomc", nlive=50, n_total=100, n_evidence=100)
        samples = []
        for extra in [{}, {}, {"random_state": 1}]:
            fit = _gaussian_fitter(simple_hdu)
            fit.run(progress=False, seed=3, **kwargs, **extra)
            samples.append(fit.samples)
        np.testing.assert_array_equal(samples[0], samples[1])
        assert not np.array_equal(samples[0], samples[2])

    def test_pocomc_random_state(self, simple_hdu):
        """Runs of pocomc with the same random_state are reproducible."""
        kwargs = dict(method="pocomc", nlive=50, n_total=100, n_evidence=100)
        samples = []
        for _ in range(2):
            fit = _gaussian_fitter(simple_hdu)
            fit.run(progress=False, random_state=5, **kwargs)
            samples.append(fit.samples)
        np.testing.assert_array_equal(samples[0], samples[1])

    def test_pocomc_default_seed(self, simple_hdu):
        """Without a seed, pocomc leaves the global random state alone."""
        kwargs = dict(method="pocomc", nlive=50, n_total=100, n_evidence=100)
        draws = []
        for state in [1, 2]:
            np.random.seed(state)
            _gaussian_fitter(simple_hdu).run(progress=False, **kwargs)
            draws.append(np.random.rand())
        assert draws[0] != draws[1]


class TestKeywords:
    """Keyword arguments of the backends."""

    def test_unknown_keyword_warns(self, simple_hdu):
        """Keyword arguments a backend does not use are reported."""
        with pytest.warns(UserWarning, match="method='optimizer': bogus") as w:
            _gaussian_fitter(simple_hdu).run(method="optimizer", bogus=1)
        assert w[0].filename == __file__

    def test_optimizer_starts(self, simple_hdu):
        """The best of nstarts starts is kept, the same for the same seed."""
        fit = _gaussian_fitter(simple_hdu)
        fit.run(method="optimizer", pinits="random", nstarts=3, seed=4)
        first = [r.x for r in fit.optima]
        assert len(first) == 3
        assert fit.results.fun == min(r.fun for r in fit.optima)
        fit.run(method="optimizer", pinits="random", nstarts=3, seed=4)
        np.testing.assert_array_equal([r.x for r in fit.optima], first)

    @pytest.mark.parametrize("nstarts", [0, 1.5])
    def test_optimizer_bad_nstarts(self, simple_hdu, nstarts):
        """Nstarts must be a positive integer."""
        with pytest.raises(ValueError, match="nstarts"):
            _gaussian_fitter(simple_hdu).run(
                method="optimizer", nstarts=nstarts
            )

    def test_optimizer_debug_nans_is_scoped(self, simple_hdu):
        """debug_nans=True applies to the optimisation only."""
        fit = _gaussian_fitter(simple_hdu)
        fit.run(method="optimizer", debug_nans=True)
        assert not jax.config.jax_debug_nans
        with jax.debug_nans(True):
            fit.run(method="optimizer")
            assert jax.config.jax_debug_nans

    @pytest.mark.parametrize("verbose", [True, False])
    def test_nautilus_verbose(self, simple_hdu, capsys, verbose):
        """Progress of nautilus is printed only when verbose."""
        _gaussian_fitter(simple_hdu).run(
            method="nautilus", n_live=100, n_like_max=500, verbose=verbose
        )
        assert ("Status" in capsys.readouterr().out) == verbose

    @pytest.mark.parametrize(
        "n_like_max", [500, pytest.param(np.inf, marks=pytest.mark.slow)]
    )
    def test_nautilus_warns_unconverged(self, simple_hdu, n_like_max):
        """A nautilus run stopped by n_like_max warns."""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _gaussian_fitter(simple_hdu).run(
                method="nautilus",
                n_live=100,
                n_like_max=n_like_max,
                verbose=False,
            )
        stopped = ["before converging" in str(w.message) for w in caught]
        assert any(stopped) == np.isfinite(n_like_max)

    def test_dynesty_seed(self, simple_hdu):
        """The dynesty backend takes seed like the other backends."""
        samples = []
        for seed in [1, 1, 2]:
            fit = _gaussian_fitter(simple_hdu)
            fit.run(method="dynesty", nlive=50, maxiter=100, seed=seed)
            samples.append(fit.samples)
        np.testing.assert_array_equal(samples[0], samples[1])
        assert not np.array_equal(samples[0], samples[2])

    def test_emcee_seed(self, simple_hdu):
        """The emcee seed also sets the moves, not only the start."""
        samples = []
        for seed, state in [(1, 1), (1, 2), (2**40, 1)]:
            fit = _gaussian_fitter(simple_hdu)
            np.random.seed(state)
            fit.run(
                method="emcee",
                nwalkers=8,
                nsteps=20,
                progress=False,
                seed=seed,
            )
            samples.append(fit.samples)
        np.testing.assert_array_equal(samples[0], samples[1])
        assert not np.array_equal(samples[0], samples[2])


@pytest.mark.slow
class TestPools:
    """Runs with worker pools."""

    def test_dynesty_after_nautilus(self, simple_hdu):
        """A pooled dynesty run follows a pooled nautilus run."""
        fit = _gaussian_fitter(simple_hdu)
        fit.run(method="nautilus", n_live=100, n_like_max=500, ncores=2)
        fit.run(method="dynesty", nlive=50, maxiter=50, ncores=2)
        assert np.isfinite(fit.logz)


class TestVectorize:
    """Tests for vectorize=True, with and without ncores."""

    @pytest.fixture
    def simple_fitter(self, simple_hdu):
        """Create a fitter whose likelihood is -inf for negative fluxes."""
        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        xc = simple_hdu.header["CRVAL1"]
        yc = simple_hdu.header["CRVAL2"]
        gaussian = models.Gaussian(
            xc=priors.uniform(xc - 0.01, xc + 0.01),
            yc=priors.uniform(yc - 0.01, yc + 0.01),
            rs=0.005,
            Is=priors.uniform(-5.0, 15.0),
        )
        mod = models.Model(gaussian, positive=True)
        return fitting.fitter(img=img, mod=mod)

    def test_batches_match_points(self, simple_fitter):
        """Batched evaluation matches per-point, compiling once."""
        fit = simple_fitter
        fit.batch_size = 8
        uu = np.random.default_rng(0).uniform(size=(33, 3))
        pp = np.array([fit._prior_transform(u) for u in uu])
        ll = np.array([float(fit._log_likelihood(p)) for p in pp])
        assert np.isinf(ll).any() and np.isfinite(ll).any()
        cache = type(fit)._vmap._cache_size()
        for n in [1, 5, 8, 33]:
            np.testing.assert_allclose(
                fit._log_likelihood_batch(pp[:n]), ll[:n]
            )
        assert type(fit)._vmap._cache_size() == cache + 1
        np.testing.assert_allclose(fit._prior_transform_batch(uu), pp)
        lp = [float(fit._log_prior(p)) for p in pp]
        np.testing.assert_allclose(fit._log_prior_batch(pp), lp)

    @pytest.mark.parametrize("ncores", [None, 2])
    @pytest.mark.parametrize("method", ["nautilus", "pocomc"])
    @pytest.mark.slow
    def test_runs_match(self, simple_fitter, method, ncores):
        """Seeded runs give the same samples with and without vectorize."""
        kwargs = dict(
            nautilus=dict(nlive=50, n_like_max=500, verbose=False),
            pocomc=dict(nlive=50, n_total=100, n_evidence=100, progress=False),
        )[method]
        samples = []
        for vectorize in [False, True]:
            simple_fitter.run(
                method=method,
                seed=1,
                ncores=ncores,
                vectorize=vectorize,
                **kwargs,
            )
            samples.append(simple_fitter.samples)
        np.testing.assert_array_equal(samples[0], samples[1])
        assert not MultiPool._open

    @pytest.mark.parametrize(
        "ncores", [None, pytest.param(2, marks=pytest.mark.slow)]
    )
    def test_emcee(self, simple_fitter, ncores):
        """Vectorized emcee stores the per-point log-posterior."""
        fit = simple_fitter
        fit.run(
            method="emcee",
            nwalkers=8,
            nsteps=20,
            progress=False,
            ncores=ncores,
            vectorize=True,
        )
        chain = fit.sampler.get_chain(flat=True)
        lp = [float(fit._log_prior(p) + fit._log_likelihood(p)) for p in chain]
        np.testing.assert_allclose(fit.sampler.get_log_prob(flat=True), lp)

    @pytest.mark.slow
    def test_nautilus_getzprior_small_batch(self, simple_fitter):
        """Vectorized nautilus runs with getzprior and n_batch < ncores."""
        simple_fitter.run(
            method="nautilus",
            nlive=50,
            n_like_max=500,
            n_batch=1,
            ncores=2,
            vectorize=True,
            getzprior=True,
            verbose=False,
        )
        assert np.isfinite(simple_fitter.logz_prior)

    @pytest.mark.slow
    def test_pocomc_checkpoint_ncores(self, simple_fitter, tmp_path):
        """Vectorized pocomc with ncores saves and resumes its state."""
        kwargs = dict(
            method="pocomc",
            nlive=50,
            n_total=100,
            n_evidence=100,
            save_every=1,
            progress=False,
            ncores=2,
            vectorize=True,
            checkpoint=str(tmp_path / "p"),
        )
        simple_fitter.run(**kwargs)
        assert _latest_state(str(tmp_path / "p_pocomc_dump")) is not None
        simple_fitter.run(**kwargs)

    @pytest.mark.parametrize("method", ["nautilus", "pocomc", "emcee"])
    def test_pool_object_raises(self, simple_fitter, method):
        """vectorize=True with a pool object raises."""
        pool = MultiPool(1, simple_fitter._log_likelihood)
        try:
            with pytest.raises(ValueError, match="not with a pool object"):
                simple_fitter.run(method=method, pool=pool, vectorize=True)
        finally:
            pool.close()


@pytest.mark.slow
class TestEmceeSpecific:
    """Specific tests for emcee sampler functionality."""

    @pytest.fixture
    def multi_param_fitter(self, simple_hdu, gaussian_psf):
        """Create a fitter with 2+ parameters for sampler testing."""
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

    def test_emcee_seed_reproducibility(self, multi_param_fitter, tmp_path):
        """Test that emcee produces reproducible results with same seed."""
        checkpoint1 = tmp_path / "emcee_seed1.hdf5"
        checkpoint2 = tmp_path / "emcee_seed2.hdf5"

        multi_param_fitter.run(
            method="emcee",
            nwalkers=10,
            nsteps=100,
            discard=0,
            seed=42,
            checkpoint=str(checkpoint1),
            progress=False,
            resume=False,
        )
        samples1 = multi_param_fitter.samples.copy()

        multi_param_fitter.run(
            method="emcee",
            nwalkers=10,
            nsteps=100,
            discard=0,
            seed=42,
            checkpoint=str(checkpoint2),
            progress=False,
            resume=False,
        )
        samples2 = multi_param_fitter.samples.copy()

        np.testing.assert_allclose(samples1, samples2, rtol=1e-10)

    def test_emcee_discard_thin_params(self, multi_param_fitter, tmp_path):
        """Test emcee discard and thin parameters."""
        checkpoint = tmp_path / "emcee_discard_thin.hdf5"

        nwalkers = 20
        nsteps = 500
        discard = 100
        thin = 5

        multi_param_fitter.run(
            method="emcee",
            nwalkers=nwalkers,
            nsteps=nsteps,
            discard=discard,
            thin=thin,
            checkpoint=str(checkpoint),
            progress=False,
            resume=False,
        )

        expected_samples = nwalkers * ((nsteps - discard) // thin)
        assert multi_param_fitter.samples.shape[0] == expected_samples

    def test_emcee_auto_thin_discard_with_converge(
        self, multi_param_fitter, tmp_path
    ):
        """Test emcee auto-sets thin and discard with converge=True."""
        checkpoint = tmp_path / "emcee_auto_thin.hdf5"

        multi_param_fitter.run(
            method="emcee",
            nwalkers=20,
            nsteps=2000,
            converge=True,
            check_every=200,
            tau_factor=10,
            checkpoint=str(checkpoint),
            progress=False,
            resume=False,
        )

        assert hasattr(multi_param_fitter, "tau")
        assert hasattr(multi_param_fitter, "tau_history")

    def test_emcee_alternative_param_names(self, multi_param_fitter, tmp_path):
        """Test emcee accepts alternative parameter names."""
        checkpoint = tmp_path / "emcee_alt_params.hdf5"

        multi_param_fitter.run(
            method="emcee",
            nwalkers=10,
            n_steps=200,
            n_burn=50,
            checkpoint=str(checkpoint),
            progress=False,
            resume=False,
        )

        assert multi_param_fitter.samples.shape[0] > 0

    def test_emcee_uniform_weights(self, multi_param_fitter, tmp_path):
        """Test that emcee produces uniform weights (all ones)."""
        checkpoint = tmp_path / "emcee_weights.hdf5"

        multi_param_fitter.run(
            method="emcee",
            nwalkers=10,
            nsteps=200,
            discard=50,
            checkpoint=str(checkpoint),
            progress=False,
            resume=False,
        )

        assert np.all(multi_param_fitter.weights == 1.0)
        assert len(multi_param_fitter.weights) == len(
            multi_param_fitter.samples
        )

    def test_emcee_sampler_attribute(self, multi_param_fitter, tmp_path):
        """Test that emcee sampler object is stored."""
        import emcee

        checkpoint = tmp_path / "emcee_sampler_attr.hdf5"

        multi_param_fitter.run(
            method="emcee",
            nwalkers=10,
            nsteps=100,
            discard=0,
            checkpoint=str(checkpoint),
            progress=False,
            resume=False,
        )

        assert isinstance(multi_param_fitter.sampler, emcee.EnsembleSampler)
        assert multi_param_fitter.sampler.iteration == 100
        assert multi_param_fitter.sampler.nwalkers == 10


def test_parameters_grouped_by_id(simple_hdu, capsys):
    """fit.parameters groups by component id, even with underscores."""
    import types

    img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
    comp = models.Gaussian(
        name="my_core", xc=180.0, yc=45.0, rs=0.005, Is=priors.uniform(0, 1)
    )
    comp.addparameter("rs_scale", priors.uniform(0.0, 1.0))
    fit = fitting.fitter(img, models.Model(comp))
    fit.method = "optimizer"
    fit.results = types.SimpleNamespace(parameters=np.array([0.5, 0.25]))
    fit.parameters()
    out = capsys.readouterr().out
    assert "Gaussian (my_core)" in out
    assert "rs_scale" in out


def test_corner_selection_by_owner(simple_hdu):
    """Selecting a component does not pick others sharing its prefix."""
    from socca.plotting import _component_indices

    img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
    disk = models.Beta(name="disk", xc=priors.uniform(179.9, 180.1), yc=45.0)
    bar = models.Beta(
        name="disk_bar", xc=priors.uniform(179.9, 180.1), yc=45.0
    )
    for comp in (disk, bar):
        comp.rc, comp.Ic = 0.01, 1.0
    mod = models.Model(disk)
    mod.addcomponent(bar)
    fit = fitting.fitter(img, mod)
    assert list(_component_indices(fit, mod._comp_filter("disk"))) == [0]
    assert list(_component_indices(fit, mod._comp_filter("disk_bar"))) == [1]


class TestLikelihoodWithPSF:
    """End-to-end checks of the likelihood with a PSF."""

    @staticmethod
    def _hdu(shape, data):
        header = fits.Header()
        header["CRPIX1"] = shape[1] // 2 + 1
        header["CRPIX2"] = shape[0] // 2 + 1
        header["CRVAL1"] = 150.0
        header["CRVAL2"] = 2.0
        header["CDELT1"] = -1.0 / 3600
        header["CDELT2"] = 1.0 / 3600
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        return fits.PrimaryHDU(data, header=header)

    @staticmethod
    def _model(img, point):
        ra, dec = img.wcs.all_pix2world(img.data.shape[1] // 2 + 1.3, 9.8, 0)
        mod = models.Model(
            models.Sersic(
                xc=float(ra),
                yc=float(dec),
                theta=0.3,
                e=0.3,
                re=3.0 / 3600,
                Ie=1.0,
                ns=1.0,
            )
        )
        ra, dec = img.wcs.all_pix2world(point[1], point[0], 0)
        mod.addcomponent(
            models.Point(
                xc=float(ra), yc=float(dec), Ic=priors.uniform(0.0, 10.0)
            )
        )
        return mod

    @pytest.mark.parametrize("shape", [(24, 31), (32, 32)])
    def test_normal_matches_direct_convolution(self, shape, monkeypatch):
        """Masked, responded and exposed likelihood matches a reference."""
        monkeypatch.setattr(models.config.Profile, "core", 0.0)
        from scipy.signal import fftconvolve

        rng = np.random.default_rng(3)
        sky = rng.normal(size=shape)
        resp, expo = 0.5 + rng.random(shape), 1.0 + rng.random(shape)
        hdu = self._hdu(shape, sky)
        img = data.Image(
            hdu,
            response=fits.PrimaryHDU(resp, header=hdu.header),
            exposure=fits.PrimaryHDU(expo, header=hdu.header),
            noise=noise.Normal(sigma=0.7),
        )
        k = np.arange(-3.0, 4.0)[:, None], np.arange(-4.0, 5.0)[None, :]
        psf = np.exp(-0.5 * ((k[1] / 1.4) ** 2 + (k[0] / 1.1) ** 2))
        psf /= psf.sum()
        img.addpsf(psf, normalize=False)
        mask = np.ones(shape, int)
        mask[3:7, 5:12] = 0
        img.addmask([mask])

        point = (shape[0] // 2 + 3, shape[1] // 2 - 4)
        mod = self._model(img, point)
        fit = fitting.fitter(img, mod)
        pp = jp.array([3.0])

        raw = np.asarray(mod.getmodel(img, pp, component=0)[0]) * resp
        raw[point] += 3.0 * resp[point]
        ref = fftconvolve(raw, psf, mode="same") * expo
        sel = np.asarray(fit.mask)
        expected = float(img.noise.logpdf(jp.asarray(ref[sel])))
        assert np.isclose(float(fit._log_likelihood(pp)), expected, atol=1e-4)

    def test_normalri_matches_direct_convolution(self):
        """The NormalRI likelihood matches a reference with a dirty beam."""
        from scipy.signal import fftconvolve

        shape = (32, 32)
        sky = np.random.default_rng(4).normal(size=shape)
        img = data.Image(
            self._hdu(shape, sky), noise=noise.NormalRI(sigma=1.0)
        )
        y, x = np.indices(shape) - 16.0
        r = np.hypot(x, y)
        beam = np.exp(-0.5 * r**2 / 2.0**2)
        beam -= 0.1 * np.exp(-0.5 * ((r - 8.0) / 2.0) ** 2)
        img.addpsf(beam, normalize=False)
        assert img.convolve.center == (16, 16)

        point = (18, 13)
        mod = self._model(img, point)
        fit = fitting.fitter(img, mod)
        pp = jp.array([2.0])

        raw = np.array(mod.getmodel(img, pp, component=0)[0])
        raw[point] += 2.0
        smo = fftconvolve(raw, beam[1:, 1:], mode="same")
        sel = np.asarray(fit.mask).astype(bool)
        expected = -0.5 * np.sum((smo - 2.0 * sky)[sel] * raw[sel])
        assert np.isclose(float(fit._log_likelihood(pp)), expected, atol=1e-4)

    def test_gradients_through_psf(self):
        """Gradients in the source position and flux match finite differences."""
        import jax

        shape = (30, 37)
        sky = np.random.default_rng(5).normal(size=shape)
        img = data.Image(self._hdu(shape, sky), noise=noise.Normal(sigma=1.0))
        k = np.arange(-5.0, 6.0)
        img.addpsf(np.exp(-0.5 * (k[:, None] ** 2 / 3.0 + k**2 / 2.0)))
        ra, dec = img.wcs.all_pix2world(17.3, 14.6, 0)
        point = models.Point(
            xc=priors.uniform(ra - 1e-3, ra + 1e-3),
            yc=priors.uniform(dec - 1e-3, dec + 1e-3),
            Ic=priors.uniform(0.0, 10.0),
        )
        fit = fitting.fitter(img, models.Model(point))

        pp = np.array(
            [
                {"comp_00_xc": ra, "comp_00_yc": dec, "comp_00_Ic": 5.0}[p]
                for p in fit.labels
            ],
            dtype=float,
        )
        grad = np.asarray(jax.grad(fit._log_likelihood)(jp.asarray(pp)))
        step = {"comp_00_xc": 1e-6, "comp_00_yc": 1e-6, "comp_00_Ic": 1e-4}
        for i, p in enumerate(fit.labels):
            dp = np.zeros_like(pp)
            dp[i] = step[p]
            fd = (
                float(fit._log_likelihood(jp.asarray(pp + dp)))
                - float(fit._log_likelihood(jp.asarray(pp - dp)))
            ) / (2.0 * step[p])
            assert np.isclose(grad[i], fd, rtol=1e-4)

        jitted = jax.jit(fit._log_likelihood)(jp.asarray(pp))
        assert np.isclose(
            jitted, fit._log_likelihood(jp.asarray(pp)), rtol=1e-12
        )


class TestRunState:
    """What a run checks and clears before it starts."""

    def test_earlier_results_cleared(self, simple_hdu):
        """A run drops the samples and samplers of an earlier one."""
        fit = _gaussian_fitter(simple_hdu)
        fit.run(method="nautilus", n_live=100, n_like_max=500, verbose=False)
        assert hasattr(fit, "samples") and fit.sampler is not None
        fit.run(method="optimizer")
        assert not hasattr(fit, "samples")
        assert not hasattr(fit, "sampler")
        assert fit.logz_prior is None

    def test_nan_likelihood_is_minus_inf(self, simple_hdu):
        """A NaN log-likelihood reads as -inf."""
        fit = _gaussian_fitter(simple_hdu)
        fit._noise_pure = lambda *args, **kwargs: jp.nan
        theta = fit._prior_transform(np.full(len(fit.labels), 0.5))
        assert fit._log_likelihood(theta) == -np.inf

    def test_never_finite_likelihood_raises(self, simple_hdu):
        """A run refuses a likelihood that is not finite anywhere."""
        fit = _gaussian_fitter(simple_hdu)
        fit._log_likelihood = lambda theta: jp.nan
        with pytest.raises(ValueError, match="not finite at any of 64"):
            fit.run(method="nautilus", verbose=False)


class TestRepr:
    """print(fit) lists the priors and the results of the last run."""

    def test_before_run(self, simple_hdu):
        """Before a run: the priors, with no results."""
        text = repr(_gaussian_fitter(simple_hdu))
        assert text.startswith("socca fitter: 1 component(s), 2 free")
        assert "results" not in text
        assert "comp_00_rs [deg]" in text and "Uniform [" in text

    def test_optimizer(self, simple_hdu):
        """After the optimizer: the best of the starts."""
        fit = _gaussian_fitter(simple_hdu)
        fit.run(method="optimizer", nstarts=2, seed=0)
        text = repr(fit)
        assert "optimizer, best of 2 start(s), converged" in text
        assert f"{fit.results.parameters[0]:.4E}" in text

    def test_samples(self, simple_hdu):
        """After a sampler: median, 16-84% range, ESS and log Z."""
        fit = _gaussian_fitter(simple_hdu)
        fit.method, fit.logz = "nautilus", -1.234
        fit.samples = np.random.default_rng(0).normal(180.0, 1.0, (400, 2))
        fit.weights = np.r_[np.ones(200), np.zeros(200)]
        text = repr(fit)
        assert "nautilus, 400 samples, ESS 200, log Z = -1.23" in text
        p50, upper, _ = fit._intervals()[0]
        assert f"{p50:.4E} +{upper:.2E}/-" in text

    def test_kpc(self, simple_hdu, capsys):
        """With a model redshift, radii are also given in kpc."""
        hdu = simple_hdu
        img = data.Image(hdu, noise=noise.Normal(sigma=0.1))
        comp = models.Gaussian(xc=180.0, yc=45.0, Is=1.0)
        comp.rs = priors.uniform(1.0, 30.0)
        comp.set_units(rs="arcsec")
        mod = models.Model(comp)
        fit = fitting.fitter(img, mod)
        fit.method = "nautilus"
        fit.samples = np.random.default_rng(0).normal(10.0, 1.0, (400, 1))
        fit.weights = np.ones(400)
        assert "kpc" not in repr(fit)
        mod.set_cosmology(z=0.5)
        p50, upper, lower = fit._intervals()[0]
        kpc = p50 * mod._kpc("comp_00_rs")
        assert f"{p50:.4E} +{upper:.2E}/-{lower:.2E} ({kpc:.4E} +" in repr(fit)
        fit.parameters()
        assert f"({kpc:.4E} +" in capsys.readouterr().out


class TestCorner:
    """corner(show=False) and corner_compare."""

    @staticmethod
    def _fit(simple_hdu, shift=0.0, seed=0):
        fit = _gaussian_fitter(simple_hdu)
        rng = np.random.default_rng(seed)
        centre = np.array([simple_hdu.header["CRVAL1"], 0.0]) + shift
        fit.method = "nautilus"
        fit.samples = rng.normal(centre, 1e-4, (500, 2))
        fit.weights = np.ones(500) / 500
        return fit

    def test_show_false_returns_figure(self, simple_hdu, tmp_path):
        """With show=False the figure is returned open, and saved if named."""
        import matplotlib.pyplot as plt

        fit = self._fit(simple_hdu)
        fig = fit.plot.corner(name=str(tmp_path / "c"), fmt="png", show=False)
        assert plt.fignum_exists(fig.number)
        assert (tmp_path / "c.png").exists()
        plt.close(fig)

    def test_compare(self, simple_hdu):
        """The fits share one figure, with axes covering both."""
        import matplotlib.pyplot as plt
        from socca.plotting import corner_compare

        fits = [self._fit(simple_hdu), self._fit(simple_hdu, 1e-3, 1)]
        fig = corner_compare(fits, labels=["a", "b"], show=False)
        assert len(fig.axes) == 4
        low, high = fig.axes[0].get_xlim()
        assert low <= fits[0].samples[:, 0].min()
        assert high >= fits[1].samples[:, 0].max()
        assert [t.get_text() for t in fig.legends[0].get_texts()] == ["a", "b"]
        plt.close(fig)

    def test_titles(self, simple_hdu):
        """The 1D panels show the median to two digits of the error."""
        import matplotlib.pyplot as plt
        from socca.plotting import corner_compare

        fit = self._fit(simple_hdu)
        fit.samples[:, 1] = np.random.default_rng(2).normal(0.0, 0.0155, 500)
        fig = fit.plot.corner(show=False)
        titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
        # errors ~1e-4 and ~1.5e-2: 6 and 3 decimals
        assert titles[0].startswith("comp_00_xc [deg] = ${")
        assert re.fullmatch(r".*\{\d+\.\d{6}\}_\{-0\.0000\d\d\}.*", titles[0])
        assert re.fullmatch(r".*\{-?\d\.\d{3}\}_\{-0\.0\d\d\}.*", titles[1])
        plt.close(fig)
        fig = corner_compare([fit, self._fit(simple_hdu)], show=False)
        assert not any(ax.get_title() for ax in fig.axes)
        plt.close(fig)

    def test_compare_other_parameters(self, simple_hdu):
        """Fits of different parameters are refused."""
        from socca.plotting import corner_compare

        other = self._fit(simple_hdu)
        other.labels = other.labels[::-1]
        with pytest.raises(ValueError, match="same free parameters"):
            corner_compare([self._fit(simple_hdu), other], show=False)


class TestMarginalModel:
    """getmodel(usebest=False) takes the median of nsamples draws."""

    def test_systematic_draws(self):
        """Each sample is drawn about n times its weight, the same each call."""
        from socca.fitting.methods.utils import systematic_draws

        weights = np.array([0.0, 0.1, 0.6, 0.3, 0.0])
        draws = systematic_draws(weights, 100)
        counts = np.bincount(draws, minlength=5)
        assert np.all(np.abs(counts - 100 * weights) <= 1)
        np.testing.assert_array_equal(draws, systematic_draws(weights, 100))

    def test_nsamples_models(self, simple_hdu):
        """Only nsamples models are computed, and fewer than 1 raises."""
        fit = _gaussian_fitter(simple_hdu)
        fit.method = "nautilus"
        centre = [simple_hdu.header["CRVAL1"], simple_hdu.header["CRVAL2"]]
        fit.samples = np.random.default_rng(0).normal(centre, 1e-4, (1000, 2))
        fit.weights = np.ones(1000) / 1000
        calls = []
        original = fit.mod._getmodel

        def count(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        with patch.object(fit.mod, "_getmodel", count):
            mraw, msmo, mbkg = fit.getmodel(usebest=False, nsamples=20)
        assert len(calls) == 20
        assert mraw.shape == fit.img.data.shape
        best = fit.getmodel()[0]
        np.testing.assert_allclose(mraw, best, atol=1e-2 * np.max(best))
        with pytest.raises(ValueError, match="nsamples is 0"):
            fit.getmodel(usebest=False, nsamples=0)

    def test_raw_cusp_sampled(self, simple_hdu, gaussian_psf):
        """The raw model of a cusp is sampled; the convolved has the core."""
        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        img.addpsf(gaussian_psf)
        xc, yc = simple_hdu.header["CRVAL1"], simple_hdu.header["CRVAL2"]
        sersic = models.Sersic(
            xc=priors.uniform(xc - 0.01, xc + 0.01),
            yc=yc,
            re=0.005,
            Ie=1.0,
            ns=4.0,
        )
        fit = fitting.fitter(img=img, mod=models.Model(sersic))
        fit.method = "nautilus"
        fit.samples, fit.weights = np.full((10, 1), xc), np.ones(10) / 10
        raw, smo = fit.getmodel(what=["raw", "smo"])
        fixed = models.Sersic(xc=xc, yc=yc, re=0.005, Ie=1.0, ns=4.0)
        np.testing.assert_allclose(raw, fixed.getmap(img), atol=1e-12)
        np.testing.assert_allclose(
            smo, fixed.getmap(img, convolve=True), atol=1e-12
        )


class TestAliasing:
    """After a fit, the model grid is checked for aliasing."""

    @staticmethod
    def _fit(hdu, rs):
        img = data.Image(hdu, noise=noise.Normal(sigma=0.1))
        xc, yc = hdu.header["CRVAL1"], hdu.header["CRVAL2"]
        gaussian = models.Gaussian(
            xc=xc, yc=yc, rs=rs, Is=priors.uniform(0.0, 20.0)
        )
        fit = fitting.fitter(img=img, mod=models.Model(gaussian))
        fit.run(method="optimizer")
        return fit

    def test_undersampled_warns(self, simple_hdu):
        """A source narrower than a pixel aliases."""
        with pytest.warns(UserWarning, match="aliases"):
            self._fit(simple_hdu, 3e-4)

    def test_resolved_is_quiet(self, simple_hdu, recwarn):
        """A well-resolved source does not warn."""
        self._fit(simple_hdu, 0.01)
        assert not [w for w in recwarn if "aliases" in str(w.message)]

    def test_sampled_cusp_warns(self, simple_hdu):
        """Without a PSF a cusp is sampled, and checked."""
        img = data.Image(simple_hdu, noise=noise.Normal(sigma=0.1))
        xc, yc = simple_hdu.header["CRVAL1"], simple_hdu.header["CRVAL2"]
        sersic = models.Sersic(
            xc=xc, yc=yc, re=3e-4, ns=4.0, Ie=priors.uniform(0.0, 20.0)
        )
        fit = fitting.fitter(img=img, mod=models.Model(sersic))
        with pytest.warns(UserWarning, match="aliases"):
            fit.run(method="optimizer")

    def test_failure_warns(self, simple_hdu, monkeypatch):
        """A failing check warns, and does not lose the fit."""
        fit = self._fit(simple_hdu, 0.01)

        def fail(*args, **kwargs):
            raise MemoryError("out of memory")

        monkeypatch.setattr(fit.mod, "_getmodel", fail)
        with pytest.warns(UserWarning, match="not checked.*out of memory"):
            fit._check_subgrid()
