"""Generalized Navarro-Frenk-White profile."""

import jax
import jax.numpy as jp
import numpy as np

from ... import config
from ...base import _warn_range
from ..base import Profile
from .model import bounds, getzero, integral

__all__ = ["gNFW"]


def _flavor(family=None, flavor=None):
    """Check a family and flavor, and return them with their parameters."""
    cfg = config.SelfSimilar
    family = cfg.family if family is None else family
    if family not in cfg.families:
        raise ValueError(f"Unknown family {family!r}: see gNFW.families().")
    if flavor is None:
        flavors = cfg.families[family]["flavors"]
        flavor = cfg.flavor if cfg.flavor in flavors else next(iter(flavors))
    if flavor not in cfg.families[family]["flavors"]:
        raise ValueError(
            f"Unknown flavor {flavor!r} for {family}: see gNFW.families()."
        )
    return family, flavor, cfg.families[family]["flavors"][flavor]


class gNFW(Profile):
    """
    Generalized Navarro-Frenk-White (gNFW) profile.

    The gNFW profile is a flexible three-parameter model commonly used to
    describe the surface brightness distribution of galaxy clusters.
    It generalizes the NFW profile with adjustable inner (gamma),
    intermediate (alpha), and outer (beta) slopes.

    By default the projected surface brightness is computed via numerical
    Abel integration (a fixed Gauss-Legendre rule, accurate to about 1e-10)
    on a 1D radial grid that is then interpolated onto the image pixels.
    Adaptive quadrature, direct per-pixel integration and a pre-trained MLP
    emulator are also available. A gamma of 1 or more, where the central
    brightness Ic is infinite, gives a zero map.

    Parameters
    ----------
    family : str, optional
        A family of ``gNFW.families()``, whose slopes are the defaults of
        alpha, beta and gamma. Default is ``config.SelfSimilar.family``.
    flavor : str, optional
        A flavor of that family. Default is ``config.SelfSimilar.flavor``
        if the family has it, else its first flavor.
    emulator : bool or str or None, optional
        Controls whether to use the MLP emulator instead of numerical
        integration. Pass ``True`` to use the bundled pre-trained model,
        a file-system path (``str`` or :class:`~pathlib.Path`) to load a
        custom one (its weights, ``.npz``, or a training checkpoint, which
        requires the ``flax`` version that saved it), or ``None`` (default)
        or ``False`` to use numerical integration. The bundled emulator
        needs JAX alone; it is accurate to about 3e-4 of Ic and 0.5% in its
        gradients for realistic slopes (alpha 0.7-2.5, beta 3-6, gamma
        0-0.8), up to about 1e-2 of Ic and 10% in its gradients at large
        alpha with beta near 2 and along gamma = -5, and to a few % below
        1e-3 of the peak. It warns outside its training domain (alpha
        0.05-10, beta 2-10, gamma -5 to 0.999).
    quadrature : str, optional
        Numerical integration without the emulator: ``"fixed"`` (default),
        a Gauss-Legendre rule, or ``"adaptive"``, adaptive Gauss-Kronrod
        quadrature to the relative tolerance ``eps`` (slower).
    eps : float, optional
        Relative tolerance of the adaptive quadrature. Default is 1e-8.
    interpolate : bool, optional
        Selects the evaluation strategy. If ``True`` (default) the profile
        is computed on a 1D radial grid and the result is interpolated to
        the image pixels. If ``False`` the profile is evaluated directly at
        every pixel (slower but free from interpolation error). Applies to
        both the numerical integration and emulator paths.
    rz : array-like, optional
        Radial grid (in units of rc) for the interpolation path. Only used
        when ``interpolate`` is True. Its first and last values and its
        size set a log-spaced grid, widened (with or without the emulator) to where
        the profile follows its inner and outer power laws. Default is
        logspace(-7, 2, 1000). It is stored read-only: assign a new grid
        to change it.

    Notes
    -----
    emulator, quadrature, eps, interpolate and rz can also be set after
    creation,
    which recompiles the profile. Inside a Disk or Ellipsoid the 3D gNFW
    density, equal to Ic at rc, is used instead of its projection, so
    these settings do not apply there.
    """

    _scale_radius = "rc"
    _cusp = True
    _scale_amp = "Ic"

    @classmethod
    def families(cls):
        """Print the available families and flavors, their parameters and references."""
        for family, entry in config.SelfSimilar.families.items():
            print(f"{family}  {entry['reference']}")
            flavors = entry["flavors"]
            keys = list(dict.fromkeys(k for v in flavors.values() for k in v))
            print(f"       {'flavor':8s}" + "".join(f"{k:>8s}" for k in keys))
            for flavor, v in flavors.items():
                print(
                    f"       {flavor:8s}"
                    + "".join(
                        f"{v[k]:8.5g}" if k in v else 8 * " " for k in keys
                    )
                )

    def __init__(self, family=None, flavor=None, **kwargs):
        super().__init__(**kwargs)
        self.rc = kwargs.get("rc", config.gNFW.rc)
        self.Ic = kwargs.get("Ic", config.gNFW.Ic)

        self.family, self.flavor, values = _flavor(family, flavor)
        if any(
            k not in kwargs and any(f"{k[0]}{x}" in values for x in "mez")
            for k in ("alpha", "beta", "gamma")
        ):
            raise ValueError(
                f"The slopes of {self.family} {self.flavor} scale with M500 "
                "and z: to use this model, please use SelfSimilar."
            )
        self.alpha = kwargs.get("alpha", values["alpha"])
        self.beta = kwargs.get("beta", values["beta"])
        self.gamma = kwargs.get("gamma", values["gamma"])

        self.rz = kwargs.get("rz", np.logspace(-7, 2, 1000))
        self.interpolate = kwargs.get("interpolate", True)
        self.quadrature = kwargs.get("quadrature", "fixed")
        self.eps = kwargs.get("eps", 1.00e-08)

        self.emulator = kwargs.get("emulator", None)

        self.units.update(
            dict(rc="deg", alpha="", beta="", gamma="", Ic="image")
        )

        self.description.update(
            dict(
                rc="Scale radius",
                Ic="Characteristic surface brightness",
                alpha="Intermediate slope",
                beta="Outer slope",
                gamma="Inner slope",
            )
        )

        self._rebuild_profile()
        self._initialized = True

    @staticmethod
    def _bundled_path():
        """Return the path to the bundled pre-trained checkpoint."""
        from pathlib import Path

        return Path(__file__).parent / "emulator" / "pretrained" / "gnfw.npz"

    @staticmethod
    def _load_emulator(path):
        """Load a pre-trained gNFW emulator.

        Parameters
        ----------
        path : bool or str or pathlib.Path
            ``True`` loads the bundled emulator; a path loads a custom one,
            either its weights (``.npz``, see ``emulator.weights``) or a
            training checkpoint (a dill file, which requires the ``flax``
            version that saved it).

        Returns
        -------
        Weights or MLP
            Trained emulator ready for inference.

        Notes
        -----
        Module aliases for ``emulate.*`` are temporarily injected into
        ``sys.modules`` so that checkpoints created by the standalone
        gnfw training script (which used ``import emulate``) can be
        loaded transparently.
        """
        import sys
        import types
        from pathlib import Path

        if path is True:
            path = gNFW._bundled_path()
        if Path(path).suffix == ".npz":
            from .emulator.weights import Weights

            return Weights.load(path)

        try:
            from flax import nnx  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "A gNFW emulator checkpoint requires 'flax'. "
                "Install with: pip install socca[emulator]"
            ) from e

        from .emulator import emulator as _emulator_mod
        from .emulator import config as _config_mod
        from .emulator import io as _io_mod
        from . import model as _model_mod
        from .emulator.io import load_checkpoint

        # Temporarily expose old 'emulate.*' module paths so that dill
        # can deserialise checkpoints that were saved before the code was
        # moved into socca.
        _fake = types.ModuleType("emulate")
        _fake.emulator = _emulator_mod
        _fake.config = _config_mod
        _fake.model = _model_mod
        _fake.io = _io_mod

        _aliases = {
            "emulate": _fake,
            "emulate.emulator": _emulator_mod,
            "emulate.config": _config_mod,
            "emulate.model": _model_mod,
            "emulate.io": _io_mod,
        }
        _saved = {k: sys.modules.get(k) for k in _aliases}
        sys.modules.update(_aliases)
        try:
            checkpoint = load_checkpoint(path)
        finally:
            for k, v in _saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        return checkpoint["model"]

    def _check_emulator(self, *names):
        """Warn if a slope, with the emulator, leaves its training domain."""
        if self.__dict__.get("_emulator_model") is None:
            return
        from .emulator.config import Profile as box

        for name in names or ("alpha", "beta", "gamma"):
            low, high = getattr(box, name)
            _warn_range(
                getattr(self, name, None),
                name,
                lower=low,
                upper=high,
                note="The gNFW emulator was trained on "
                f"{name} in [{low:g}, {high:g}].",
            )

    def _rebuild_profile(self):
        """Build (or rebuild) the JIT-compiled profile from current code."""
        model = self._emulator_model

        if not self.interpolate:
            self.profile = jax.jit(
                lambda r, Ic, rc, alpha, beta, gamma: gNFW._profile_switch(
                    r,
                    Ic,
                    rc,
                    alpha,
                    beta,
                    gamma,
                    emul_model=model,
                    eps=self.eps,
                    quadrature=self.quadrature,
                )
            )
            return

        n = self.rz.size
        lnrz = np.log(self.rz[[0, -1]])

        def _profile(r, Ic, rc, alpha, beta, gamma):
            # gamma >= 1: zero, projected with a finite gamma for gradients
            finite = gamma < 1.00
            gamma = jp.where(finite, gamma, 0.50)
            lo, hi = bounds(alpha, beta, gamma, *lnrz)
            rz = jp.exp(jax.lax.stop_gradient(jp.linspace(lo, hi, n)))
            if model is None:
                line = integral(
                    rz, alpha, beta, gamma, self.eps, self.quadrature
                )
                line = line / getzero(alpha, beta, gamma)
            else:
                line = model(rz, alpha, beta, gamma, log=False)

            x = r / rc
            # logs apart: rz[-1] / rz[0] overflows past e^709.8
            cells = (n - 1) / (jp.log(rz[-1]) - jp.log(rz[0]))
            u = (jp.log(jp.clip(x, rz[0], rz[-1])) - jp.log(rz[0])) * cells
            i = jp.clip(jp.floor(u).astype(int), 0, n - 2)
            s = u - i
            # cubic Hermite in ln J against ln x, slopes per cell
            y = jp.log(line)
            d = jp.gradient(y)
            mz = (
                (1.00 - 3.00 * s**2 + 2.00 * s**3) * y[i]
                + (s - 2.00 * s**2 + s**3) * d[i]
                + (3.00 * s**2 - 2.00 * s**3) * y[i + 1]
                + (s**3 - s**2) * d[i + 1]
            )
            # past rz[-1], ln J goes on along its last slope, capped at 0
            far = (jp.log(jp.maximum(x, rz[-1])) - jp.log(rz[-1])) * cells
            mz = jp.exp(mz + jp.minimum(d[-1], 0.00) * far)
            # below rz[0], 1 - J/J(0) goes as x^(1 - gamma), or x^2 for
            # gamma < -1
            z = jp.minimum(x / rz[0], 1.00)
            pos = z > 0.00
            f = jp.where(
                pos,
                jp.where(pos, z, 1.00) ** jp.minimum(1.00 - gamma, 2.00),
                0.00,
            )
            mz = jp.where(z < 1.00, 1.00 - (1.00 - line[0]) * f, mz)
            return jp.where(finite, Ic * mz, 0.00)

        self.profile = jax.jit(_profile)

    def __getstate__(self):
        """Drop the compiled profile, rebuilt on unpickling."""
        state = super().__getstate__()
        state["profile"] = None
        return state

    def __setstate__(self, state):
        """Restore state and rebuild profile from current source."""
        state.setdefault("_quadrature", "fixed")
        state.setdefault("_eps", 1.00e-08)
        state.setdefault("family", None)
        state.setdefault("flavor", None)
        super().__setstate__(state)
        rz = np.array(self.rz)
        rz.flags.writeable = False  # unpickled arrays are writable again
        self.__dict__["_rz"] = rz
        if self.emulator and state.get("_emulator_model") is None:
            self._emulator_model = gNFW._load_emulator(self.emulator)
        self._rebuild_profile()

    def _numerics(self, name, value):
        """Set a numerical setting, recompiling the profile if built."""
        self.__dict__[f"_{name}"] = value
        if "profile" in self.__dict__:
            self._rebuild_profile()

    @property
    def emulator(self):  # noqa: D102
        return self._emulator

    @emulator.setter
    def emulator(self, value):  # noqa: D102
        # False, like None, means no emulator (open(False) reads stdin)
        model = gNFW._load_emulator(value) if value else None
        self.__dict__["_emulator_model"] = model
        self._numerics("emulator", value)
        self._check_emulator()

    def _numerics_key(self):
        """Return the settings that change the profile but are not parameters."""
        return (
            self.interpolate,
            self.rz.tobytes(),
            self.emulator,
            self.quadrature,
            self.eps,
        )

    @property
    def quadrature(self):  # noqa: D102
        return self._quadrature

    @quadrature.setter
    def quadrature(self, value):  # noqa: D102
        if value not in ("fixed", "adaptive"):
            raise ValueError(
                f"Unknown quadrature {value!r}: use 'fixed' or 'adaptive'."
            )
        self._numerics("quadrature", value)

    @property
    def eps(self):  # noqa: D102
        return self._eps

    @eps.setter
    def eps(self, value):  # noqa: D102
        self._numerics("eps", value)

    @property
    def rz(self):  # noqa: D102
        return self._rz

    @rz.setter
    def rz(self, value):  # noqa: D102
        rz = np.array(value, dtype=np.float64)
        rz.flags.writeable = False  # edits in place would not recompile
        self._numerics("rz", rz)

    @property
    def interpolate(self):  # noqa: D102
        return self._interpolate

    @interpolate.setter
    def interpolate(self, value):  # noqa: D102
        self._numerics("interpolate", value)

    @property
    def rc(self):  # noqa: D102
        return self._rc

    @rc.setter
    def rc(self, value):  # noqa: D102
        _warn_range(
            value,
            "rc",
            lower=0,
            lower_strict=True,
            note="The scale radius must be strictly positive.",
        )
        self._rc = value

    @property
    def alpha(self):  # noqa: D102
        return self._alpha

    @alpha.setter
    def alpha(self, value):  # noqa: D102
        _warn_range(
            value,
            "alpha",
            lower=0,
            lower_strict=True,
            note="This might lead to unphysical models.",
        )
        self._alpha = value
        self._check_emulator("alpha")

    @property
    def beta(self):  # noqa: D102
        return self._beta

    @beta.setter
    def beta(self, value):  # noqa: D102
        _warn_range(
            value,
            "beta",
            lower=3,
            note="This might lead to unphysical models.",
        )
        self._beta = value
        self._check_emulator("beta")

    @property
    def gamma(self):  # noqa: D102
        return self._gamma

    @gamma.setter
    def gamma(self, value):  # noqa: D102
        _warn_range(
            value,
            "gamma",
            upper=1,
            upper_strict=True,
            note="The map is zero there (Ic would be infinite).",
        )
        self._gamma = value
        self._check_emulator("gamma")

    @staticmethod
    def _density(r, Ic, rc, alpha, beta, gamma):
        """3D gNFW density, equal to Ic at r = rc; used by Disk and Ellipsoid."""
        x = r / rc
        lx = jp.log(jp.where(x > 0, x, 1.00))
        k = (beta - gamma) / alpha
        log = -gamma * lx - k * (jp.log1p(jp.exp(alpha * lx)) - jp.log(2.00))
        zero = jp.where(gamma > 0, jp.inf, jp.where(gamma < 0, 0.00, 2.00**k))
        return Ic * jp.where(x > 0, jp.exp(log), zero)

    @staticmethod
    def _profile_switch(
        r,
        Ic,
        rc,
        alpha,
        beta,
        gamma,
        emul_model=None,
        eps=1.00e-08,
        quadrature="fixed",
    ):
        """
        Compute projected gNFW surface brightness.

        Parameters
        ----------
        r : ndarray
            Projected elliptical radius in degrees.
        Ic : float
            Characteristic surface brightness (same units as image).
        rc : float
            Scale radius in degrees.
        alpha : float
            Intermediate slope parameter.
        beta : float
            Outer slope parameter.
        gamma : float
            Inner slope parameter.
        emul_model : MLP, optional
            Pre-trained emulator instance. If None, the profile is computed
            via numerical Abel integration. Default is None.
        eps : float, optional
            Relative tolerance of the adaptive quadrature.
        quadrature : str, optional
            ``"fixed"`` or ``"adaptive"`` numerical integration.

        Returns
        -------
        ndarray
            Projected surface brightness at radius r, same shape as r.

        Notes
        -----
        The r=0 case is handled analytically via the Euler beta function
        (see :func:`~socca.models.radial.gnfw.model.getzero`).
        """
        shape = r.shape
        finite = gamma < 1.00
        gamma = jp.where(finite, gamma, 0.50)
        x = (r / rc).ravel()
        safe_x = jp.where(x > 0, x, jp.ones_like(x))
        if emul_model is None:
            y0 = getzero(alpha, beta, gamma)
            mz = integral(safe_x, alpha, beta, gamma, eps, quadrature) / y0
        else:
            mz = emul_model(safe_x, alpha, beta, gamma, log=False)
        mz = jp.where(finite, Ic * jp.where(x > 0, mz, 1.00), 0.00)
        return mz.reshape(shape)
