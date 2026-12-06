"""Base class for 2D radial surface brightness profiles."""

from abc import abstractmethod
import copy
from functools import partial
import inspect
import warnings

import jax
import jax.numpy as jp
import numpy as np

from .. import config
from ..base import Component, _outside, _subkeys, _subprofile, _warn_range
from .truncation import Truncation, HyperTangent
from ...utils import _local_frame


def _safe_power(x, p):
    """Return x**p for x >= 0 and p > 0, with finite gradients at x = 0."""
    safe = jp.where(x > 0, x, 1.00)
    return jp.where(x > 0, jp.power(safe, p), 0.00)


_TRUNCATION = dict(rt="radius", wt="width")

# nodes x = t^4 in [0, 1] of the core's Hankel transform, cusps absorbed
_T, _W = np.polynomial.legendre.leggauss(96)
_X, _DX = ((_T + 1.00) / 2.00) ** 4, ((_T + 1.00) / 2.00) ** 3 * 2.00 * _W


def _j0(x):
    """Bessel J0, to 5e-9 (Numerical Recipes, 6.5)."""
    ax = jp.abs(x)
    y = x * x
    small = jp.polyval(
        jp.array(
            [
                -184.9052456,
                77392.33017,
                -11214424.18,
                651619640.7,
                -13362590354.0,
                57568490574.0,
            ]
        ),
        y,
    ) / jp.polyval(
        jp.array(
            [
                1.00,
                267.8532712,
                59272.64853,
                9494680.718,
                1029532985.0,
                57568490411.0,
            ]
        ),
        y,
    )
    bx = jp.maximum(ax, 8.00)
    z = 8.00 / bx
    p = jp.polyval(
        jp.array(
            [
                0.2093887211e-6,
                -0.2073370639e-5,
                0.2734510407e-4,
                -0.1098628627e-2,
                1.00,
            ]
        ),
        z * z,
    )
    q = jp.polyval(
        jp.array(
            [
                -0.934935152e-7,
                0.7621095161e-6,
                -0.6911147651e-5,
                0.1430488765e-3,
                -0.1562499995e-1,
            ]
        ),
        z * z,
    )
    phase = bx - 0.785398164
    big = jp.sqrt(0.636619772 / bx) * (
        jp.cos(phase) * p - z * jp.sin(phase) * q
    )
    return jp.where(ax < 8.00, small, big)


def _check_names(names):
    """Reject parameter names reserved for the truncation."""
    for name in names:
        if name in ("rt", "wt"):
            raise ValueError(
                f"'{name}' is reserved for the profile's truncation: give "
                "this parameter another name."
            )


class Profile(Component):
    """
    Base class for 2D surface brightness profiles.

    This class extends Component to provide common coordinate transformation
    and projection parameters (position, orientation, ellipticity, boxiness)
    for all 2D surface brightness profiles.

    Parameters
    ----------
    **kwargs : dict
        Keyword arguments for profile initialization including:

        xc : float, optional
            Right ascension of profile centroid (deg).
        yc : float, optional
            Declination of profile centroid (deg).
        theta : float, optional
            Position angle measured east from north (rad).
        e : float, optional
            Ellipticity, defined as 1 - b/a where b/a is axis ratio (0 <= e < 1).
        cbox : float, optional
            Boxiness parameter (0 = elliptical, >0 = boxy, <0 = disky).
        positive : bool, optional
            Whether to enforce positivity constraint.
        truncation : Truncation, bool or None, optional
            Truncation multiplying the profile: True for a default
            HyperTangent, a Truncation instance, or None/False (default)
            for none. It adds the parameters rt and wt.

    Attributes
    ----------
    xc, yc : float
        Centroid coordinates in celestial degrees.
    theta : float
        Position angle in radians.
    e : float
        Ellipticity parameter.
    cbox : float
        Boxiness/diskyness parameter.

    Raises
    ------
    ValueError
        If rt or wt is not strictly positive and finite, or the
        truncation is not a Truncation, True, False or None.

    Notes
    -----
    All Profile subclasses must implement the abstract profile() method that
    defines the radial surface brightness distribution.

    rt and wt are reserved for the truncation. Setting a new truncation
    takes its rt and wt as native values: units declared for them with
    set_units are reset.
    """

    _periods = {"theta": jp.pi}
    _scale_radius = None
    _scale_amp = None
    _cusp = False

    def __init__(self, **kwargs):
        """
        Initialize a profile with standard coordinate and shape parameters.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments including xc, yc, theta, e, cbox, positive.
            See class docstring for parameter descriptions.
        """
        _check_names(inspect.signature(type(self).profile).parameters)
        super().__init__(**kwargs)
        self.xc = kwargs.get("xc", config.Profile.xc)
        self.yc = kwargs.get("yc", config.Profile.yc)

        self.theta = kwargs.get("theta", config.Profile.theta)
        self.e = kwargs.get("e", config.Profile.e)
        self.cbox = kwargs.get("cbox", config.Profile.cbox)

        self.units.update(dict(xc="deg", yc="deg", theta="rad", e="", cbox=""))

        self.description.update(
            dict(
                xc="Right ascension of centroid",
                yc="Declination of centroid",
                theta="Position angle (east from north)",
                e="Projected ellipticity (1 - axis ratio)",
                cbox="Projected boxiness",
            )
        )

        self._truncation = None
        self.truncation = kwargs.get("truncation", None)

    def addparameter(self, name, value=None, units="", description=""):  # noqa: D102
        _check_names([name])
        super().addparameter(name, value, units, description)

    addparameter.__doc__ = Component.addparameter.__doc__

    @property
    def truncation(self):  # noqa: D102
        return self._truncation

    @truncation.setter
    def truncation(self, value):  # noqa: D102
        if isinstance(value, bool):
            value = HyperTangent() if value else None
        if value is not None:
            if not isinstance(value, Truncation):
                raise ValueError(
                    "Truncation must be an instance of the Truncation class."
                )
            if value._owner is not None and value._owner is not self:
                raise ValueError(
                    "This truncation is attached to another profile: attach "
                    "a copy.copy of it instead."
                )
            self._detach(value)
            _init = self._initialized
            self._initialized = False
            self.rt = value.rt
            self.wt = value.wt
            self._initialized = _init
            self.units.update(dict(rt=value.units["rt"], wt=value.units["wt"]))
            # the new values are native, whatever units the old ones had
            self._input_units.pop("rt", None)
            self._input_units.pop("wt", None)
            self.description.update(
                dict(
                    rt=value.description["rt"],
                    wt=value.description["wt"],
                )
            )
        else:
            self._detach(value)
            self._truncation = None
            if hasattr(self, "rt"):
                self.removeparameter("rt")
            if hasattr(self, "wt"):
                self.removeparameter("wt")
        self._truncation = value
        if value is not None:
            value.__dict__["_owner"] = self
        if self._wrapper is not None:
            self._wrapper._retruncate(self)

    def _detach(self, value):
        """Give a replaced truncation back its rt and wt."""
        old = self.__dict__.get("_truncation")
        if old is not None and old is not value:
            old.__dict__.update(_owner=None, _rt=self.rt, _wt=self.wt)

    def __copy__(self):  # noqa: D105
        new = super().__copy__()
        if self._truncation is not None:
            twin = copy.copy(self._truncation)
            twin.__dict__["_owner"] = new
            new.__dict__["_truncation"] = twin
        return new

    __copy__.__doc__ = Component.__copy__.__doc__

    def __setstate__(self, state):
        """Restore state and reattach the truncation."""
        super().__setstate__(state)
        twin = self.__dict__.get("_truncation")
        if twin is not None and twin._owner is None:
            twin.__dict__["_owner"] = self

    @property
    def theta(self):  # noqa: D102
        return self._theta

    @theta.setter
    def theta(self, value):  # noqa: D102
        self._theta = value

    def __setattr__(self, name, value):
        """Reject non-positive truncation radii and widths, priors included."""
        if name in ("rt", "wt"):
            _warn_range(
                value,
                name,
                lower=0,
                lower_strict=True,
                upper=np.inf,
                upper_strict=True,
                note=f"The truncation {_TRUNCATION[name]} must be strictly "
                "positive and finite; set truncation = None for none.",
                error=True,
            )
        super().__setattr__(name, value)

    @property
    def e(self):  # noqa: D102
        return self._e

    @e.setter
    def e(self, value):  # noqa: D102
        _warn_range(
            value,
            "e",
            lower=0,
            upper=1,
            upper_strict=True,
            note="Ellipticity must be in the range [0, 1).",
            error=True,
        )
        self._e = value

    @abstractmethod
    def profile(self, r):
        """
        Abstract method defining the radial profile function.

        Subclasses must implement this method to define the surface brightness
        distribution as a function of radius and other profile-specific parameters.

        Parameters
        ----------
        r : ndarray
            Radial coordinate in degrees.

        Returns
        -------
        ndarray
            Surface brightness values at each radius.
        """
        pass

    def getmap(self, img, convolve=False):
        """
        Generate an image map from the profile on the given grid.

        Evaluates the profile on the image grid and optionally convolves with
        the PSF. All parameters must have fixed values.

        Parameters
        ----------
        img : Image
            Image object containing grid, PSF, and WCS information.
        convolve : bool, optional
            If True, convolve the model with the PSF. Default is False.

        Returns
        -------
        ndarray
            2D array of surface brightness values on the image grid.
            Shape matches img.data.shape.

        Raises
        ------
        ValueError
            If any parameter is a prior distribution or set to None.

        Warns
        -----
        UserWarning
            If convolve=True but no PSF is defined in img.

        Notes
        -----
        - All profile parameters must be fixed values (not distributions).
        - The elliptical grid is computed using position, ellipticity, and PA.
        - Convolution is performed in Fourier space for efficiency.

        Examples
        --------
        >>> from socca.models import Beta
        >>> from socca.data import Image
        >>> beta = Beta(xc=180.5, yc=45.2, rc=0.01, Ic=100, beta=0.5)
        >>> img = Image('observation.fits')
        >>> model_map = beta.getmap(img, convolve=True)
        """
        kwarg = self._getpars(self._keymap())
        core = self._core and convolve and img.psf is not None
        mgrid = self._evaluate(img, core=core, **kwarg)
        if not core:
            return self._convolve(img, mgrid, convolve)
        mfft = img.fft.fft(mgrid) + self._core_fft(img, **kwarg)
        return img.convolve.crop(mfft * img.convolve.psf_fft)

    def _keymap(self):
        """Map the keywords of _evaluate to parameter names."""
        keys = _subkeys(self) + ["xc", "yc", "theta", "e", "cbox"]
        return {key: key for key in keys}

    def _evaluate(self, img, core=False, **kwarg):
        """
        Evaluate the profile on the image grid with explicit parameters.

        This internal method computes the profile on a coordinate grid using
        the provided geometric and profile-specific parameters. It is used by
        both getmap() and Model.getmodel() to avoid code duplication.

        Parameters
        ----------
        img : Image
            Image object containing grid, PSF, and WCS information.
        core : bool, optional
            Hold the profile at its value at the core radius inside it, for
            the core term added by _core_fft. Default is False.
        **kwarg : dict
            All parameters including xc, yc, theta, e, cbox and profile-specific
            parameters (e.g., rc, Ic, beta for Beta profile).

        Returns
        -------
        ndarray
            2D array of surface brightness values, averaged over subpixels.
        """
        xc = kwarg.pop("xc")
        yc = kwarg.pop("yc")
        theta = kwarg.pop("theta")
        e = kwarg.pop("e")
        cbox = kwarg.pop("cbox")

        rgrid = self.getgrid(img.grid, xc, yc, theta, e, cbox)
        if core:
            rgrid = jp.maximum(
                rgrid, self._core_frame(img, xc, yc, theta, e)[0]
            )
        return jp.mean(_subprofile(self, rgrid, kwarg), axis=0)

    @property
    def _core(self):
        """
        Whether the centre is added in Fourier space: a cusp, cbox fixed at 0.

        It is added only before a PSF convolution, which removes the
        frequencies beyond the grid; without one the centre is sampled.
        """
        return (
            self._cusp
            and config.Profile.core > 0
            and np.isscalar(self.cbox)
            and self.cbox == 0
        )

    @staticmethod
    def _core_frame(img, xc, yc, theta, e):
        """
        Core radius r0 (deg), and the map of pixel frequencies to r.

        Returns r0, the matrix taking frequencies in cycles per pixel to
        cycles per degree of the elliptical radius, and the area (deg^2)
        of a pixel in that radius.
        """
        d = jp.deg2rad(yc)
        jac = jax.jacfwd(
            lambda v: jp.stack(
                img.fft.world2pix(xc + v[0] / jp.cos(d), yc + v[1])
            )
        )(jp.zeros(2))
        sint, cost = jp.sin(theta), jp.cos(theta)
        rot = jp.array(
            [[-sint, -cost], [cost / (1.00 - e), -sint / (1.00 - e)]]
        )
        m = rot @ jp.linalg.inv(jac)
        area = jp.abs(jp.linalg.det(m))
        r0 = config.Profile.core / jp.sqrt(jp.abs(jp.linalg.det(jac)))
        return r0, jp.linalg.inv(m).T, area

    def _core_fft(self, img, **kwarg):
        """Spectrum of the excess of the profile over its value at r0, inside r0."""
        xc, yc, theta, e = (kwarg.pop(k) for k in ("xc", "yc", "theta", "e"))
        kwarg.pop("cbox")
        r0, freq, area = self._core_frame(img, xc, yc, theta, e)

        r = r0 * _X
        prof = _subprofile(self, jp.append(r, r0), kwarg)
        weight = (prof[:-1] - prof[-1]) * r * r0 * _DX

        q = jp.hypot(*jp.einsum("ij,j...->i...", freq, jp.stack(img.fft.freq)))
        # on a uniform grid of |q|, as the Hankel transform is radial
        step = jp.max(q) / 511.00
        grid = step * jp.arange(512)
        hank = 2.00 * jp.pi * _j0(2.00 * jp.pi * grid[:, None] * r) @ weight
        i = jp.clip(jp.floor(q / step).astype(int), 0, 510)
        f = q / step - i
        hank = (1.00 - f) * hank[i] + f * hank[i + 1]
        # averaged over the pixel, as the map
        box = jp.sinc(img.fft.freq[0]) * jp.sinc(img.fft.freq[1])
        return hank / area * box * img.fft.shift(xc, yc)

    @staticmethod
    @partial(jax.jit, static_argnames=["grid"])
    def getgrid(grid, xc, yc, theta=0.00, e=0.00, cbox=0.00):
        """
        Compute elliptical radius grid with rotation and projection.

        This static JIT-compiled method transforms celestial coordinates to
        elliptical radius values accounting for position angle, ellipticity,
        and boxiness. Used internally by profile evaluation.

        Parameters
        ----------
        grid : Grid
            Grid object with .x and .y celestial coordinate arrays (deg).
        xc : float
            Right ascension of centroid (deg).
        yc : float
            Declination of centroid (deg).
        theta : float, optional
            Position angle east from north (rad). Default is 0.
        e : float, optional
            Ellipticity (1 - b/a). Default is 0 (circular).
        cbox : float, optional
            Boxiness parameter. Default is 0 (elliptical).

        Returns
        -------
        ndarray
            Elliptical radius grid in degrees. Same shape as grid.x and grid.y.

        Notes
        -----
        The transformation accounts for:

        - Offsets on the plane tangent to the sky at (xc, yc)
        - Position angle rotation
        - Ellipticity via axis ratio correction
        - Generalized elliptical isophotes with boxiness

        The elliptical radius is computed as:
        r = [(abs(x')^(2+c) + abs(y'/(1-e))^(2+c)]^(1/(2+c))
        where c is the boxiness parameter.

        This function is JIT-compiled for performance during model evaluation.
        """
        sint = jp.sin(theta)
        cost = jp.cos(theta)

        dx, dy, j = _local_frame(grid, xc, yc)
        rx = jp.array([-sint, -cost]) @ j
        ry = jp.array([cost, -sint]) @ j
        xgrid = rx[0] * dx + rx[1] * dy
        ygrid = ry[0] * dx + ry[1] * dy

        xgrid = jp.abs(xgrid) ** (cbox + 2.00)
        ygrid = jp.abs(ygrid / (1.00 - e)) ** (cbox + 2.00)
        return _safe_power(xgrid + ygrid, 1.00 / (cbox + 2.00))

    def refactor(self):
        """
        Return a refactored version of the profile with equivalent parameterization.

        For most profiles, this returns a copy keeping every parameter,
        unit and setting; ties to the profile itself point to the copy.
        Some profiles (e.g., PolyExpoRefact) override this to convert to an
        alternative parameterization.

        Returns
        -------
        Profile
            A new profile instance with refactored parameterization.

        Warns
        -----
        UserWarning
            Warns that this profile has no alternative parameterization.

        Examples
        --------
        >>> from socca.models import Beta
        >>> beta = Beta(xc=180.5, yc=45.2)
        >>> beta_refactored = beta.refactor()
        """
        warnings.warn("Nothing to refactor here.", stacklevel=_outside())
        return self._copy()


class CustomProfile(Profile):
    r"""
    User-defined custom surface brightness profile.

    Allows users to define arbitrary profile functions with custom parameters,
    enabling modeling of non-standard surface brightness distributions.

    Parameters
    ----------
    parameters : list of dict
        List of parameter specifications. Each dict should contain:

        - 'name': str, parameter name
        - 'unit': str, optional, physical unit (default: 'not specified')
        - 'description': str, optional, parameter description
    profile : callable
        Function defining the profile. Should have signature profile(r, \*\*params)
        where r is the elliptical radius and \*\*params are the custom parameters.
    **kwargs : dict
        Standard profile parameters (xc, yc, theta, e, cbox, positive).

    Notes
    -----
    - The profile function is automatically JIT-compiled for performance.
    - All parameters in the parameters list are initialized to None and must
      be set before use.
    - The profile function should be compatible with JAX (use jax.numpy operations).
    - rt and wt cannot be parameter names: they are reserved for the
      truncation (ValueError).

    Examples
    --------
    >>> from socca.models import CustomProfile
    >>> import jax.numpy as jp
    >>> # Define a custom Gaussian profile
    >>> def gaussian_profile(r, amplitude, sigma):
    ...     return amplitude * jp.exp(-0.5 * (r / sigma)**2)
    >>> params = [
    ...     {'name': 'amplitude', 'unit': 'image', 'description': 'Peak value'},
    ...     {'name': 'sigma', 'unit': 'deg', 'description': 'Gaussian width'}
    ... ]
    >>> profile = CustomProfile(params, gaussian_profile, xc=180.5, yc=45.2)
    >>> profile.amplitude = 100.0
    >>> profile.sigma = 0.01
    """

    def __init__(self, parameters, profile, **kwargs):
        r"""
        Initialize a custom profile with user-defined parameters and function.

        Parameters
        ----------
        parameters : list of dict
            Parameter specifications with 'name', 'unit', and 'description'.
        profile : callable
            Profile function with signature profile(r, \*\*params).
        **kwargs : dict
            Standard profile parameters (xc, yc, theta, e, cbox).
        """
        _check_names([p["name"] for p in parameters])
        super().__init__(**kwargs)

        for p in parameters:
            setattr(self, p["name"], None)
            self.units.update({p["name"]: p.get("unit", "not specified")})
            self.description.update(
                {p["name"]: p.get("description", "No description provided")}
            )

        self._function = profile
        self.profile = jax.jit(profile)

    def __getstate__(self):
        """Drop the compiled profile, rebuilt on unpickling."""
        state = super().__getstate__()
        state.pop("profile", None)
        return state

    def __setstate__(self, state):
        """Restore state and recompile the profile."""
        super().__setstate__(state)
        self.__dict__["profile"] = jax.jit(self._function)
