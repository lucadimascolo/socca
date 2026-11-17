"""Noise models and likelihood functions for astronomical images."""

from .utils import _img_loader, _reduce_axes

import numbers

from functools import partial

import jax
import jax.numpy as jp
import numpy as np

import warnings

from astropy.convolution import convolve, CustomKernel
from astropy.io import fits
from scipy.linalg import cho_solve, cholesky_banded
from scipy.stats import median_abs_deviation

from .pool.mpi import MPI_RANK


def _noise_value(value, idx=0):
    """Return a noise level or map as a float or a 2D float array."""
    if isinstance(value, (str, fits.ImageHDU, fits.PrimaryHDU, fits.HDUList)):
        value = _reduce_axes(_img_loader(value, idx)).data
    elif not isinstance(value, (numbers.Real, np.ndarray, jax.Array)):
        raise ValueError(
            f"Invalid noise value {value!r}: must be a number, an array, a "
            "FITS HDU, or a path to a FITS file."
        )
    value = np.array(value, dtype=float)
    return float(value) if value.ndim == 0 else value


# Multi-variate normal noise (no correlation)
# ========================================================
class Normal:
    """
    Multi-variate normal noise model with no correlation between pixels.

    Attributes
    ----------
    options : dict
        Dictionary of accepted noise model identifiers and their aliases.
    select : str or None
        Selected noise model identifier from the provided keyword arguments.
    kwargs : dict
        Keyword arguments provided for specifying the noise model.
    data : jax.numpy.ndarray
        Image data array. This is set when the model is called.
    mask : jax.numpy.ndarray
        Image mask array. This is set when the model is called.
    """

    def __init__(self, **kwargs):
        """
        Initialize normal noise model.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments for specifying the noise model.
            Accepted keywords (with aliases):

            - sigma : float or str, optional
                Standard deviation of the noise. Default is None, in which
                case the noise level is estimated using the median absolute
                deviation. Accepted aliases: ``sig``, ``std``, ``rms``,
                ``stddev``.
            - var : float or str, optional
                Variance of the noise.
                Accepted aliases: ``var``, ``variance``.
            - wht : float or str, optional
                Weight (inverse variance) of the noise.
                Accepted aliases: ``wht``, ``wgt``, ``weight``,
                ``weights``, ``invvar``.
            - idx : int, optional
                HDU index to use when loading noise maps from FITS files.
                Default is 0.

        If a string is provided for any of these, it is treated as a path
        to a FITS file containing the corresponding map.
        """
        self.options = {
            "sig": ["sigma", "sig", "std", "rms", "stddev"],
            "var": ["var", "variance"],
            "wht": ["wht", "wgt", "weight", "weights", "invvar"],
        }

        options = (
            self.options["sig"] + self.options["var"] + self.options["wht"]
        )

        self.select = np.array([key for key in options if key in kwargs])
        if self.select.shape[0] > 1:
            raise ValueError(
                "Multiple noise identifiers found in kwargs. "
                "Please use only one of sigma, variance, or weight."
            )
        self.select = self.select[0] if self.select.shape[0] == 1 else None

        self.kwargs = {key: kwargs[key] for key in options if key in kwargs}
        self.kwargs.update({"idx": kwargs.get("idx", 0)})

    #   Estimate/build noise statistics
    #   --------------------------------------------------------
    def getsigma(self):
        """
        Estimate or build the noise standard deviation map.

        Returns
        -------
        Array
            The per-pixel standard deviation map as a JAX array
            (same shape as ``self.data``).
        """
        if self.select is None:
            sigma = median_abs_deviation(
                x=self.data.at[self.mask == 1].get(),
                scale="normal",
                nan_policy="omit",
                axis=None,
            )
            sigma = float(sigma)

            if MPI_RANK == 0:
                print(
                    "Using MAD for estimating noise level\n"
                    f"- noise level: {sigma:.2E} [image units]"
                )
        elif isinstance(self.select, str):
            sigma = _noise_value(
                self.kwargs[self.select], self.kwargs.get("idx", 0)
            )
            if not isinstance(sigma, float):
                sigma[sigma < 0.00] = np.nan
            elif not sigma > 0.00:
                raise ValueError(
                    f"Scalar noise {self.select}={sigma} must be positive."
                )

            if self.select in self.options["var"]:
                sigma = np.sqrt(sigma)
            elif self.select in self.options["wht"]:
                if isinstance(sigma, float):
                    sigma = 1.00 / np.sqrt(sigma)
                else:
                    self.mask = self.mask.at[sigma == 0.00].set(0)
                    sigma[sigma != 0.00] = 1.00 / np.sqrt(sigma[sigma != 0.00])
            elif self.select not in self.options["sig"]:
                raise ValueError("Unrecognized noise identifier")

        if isinstance(sigma, (float, int)):
            sigma = np.full(self.data.shape, sigma).astype(float)

        sigma[np.isinf(sigma)] = 0.00
        sigma[np.isnan(sigma)] = 0.00

        self.mask = self.mask.at[sigma == 0.00].set(0)

        return jp.array(sigma)

    #   Set up noise model
    #   --------------------------------------------------------
    def __call__(self, data, mask):
        """
        Set up the noise model with data and mask.

        Processes the input data and mask, computes or loads the noise sigma,
        and creates the log probability density function for likelihood
        evaluation.

        Parameters
        ----------
        data : array_like
            Image data array to be modeled.
        mask : array_like
            Binary mask array (1=valid, 0=masked). Pixels where mask==0
            are excluded from likelihood calculations.

        Notes
        -----
        - Computes noise standard deviation via getsigma()
        - Applies mask to extract valid pixels
        - Creates a lambda function for log-likelihood evaluation
        """
        self.mask = jp.array(mask, dtype=int)
        self.data = jp.array(data)

        self.sigma = self.getsigma()

        self.mask = self.mask == 1.00
        self.data = self.data.at[self.mask].get()
        self.sigma = self.sigma.at[self.mask].get()

        self.logpdf = lambda xs: self._logpdf(xs, self.data, self.sigma)

    #   Noise log-pdf/likelihood function
    #   --------------------------------------------------------
    @staticmethod
    @jax.jit
    def _logpdf(x, data, sigma):
        """
        Compute log probability density for independent normal noise.

        JAX JIT-compiled static method that evaluates the sum of log
        probabilities for independent normal distributions at each pixel.

        Parameters
        ----------
        x : jax.numpy.ndarray
            Model values at each pixel (flattened, masked pixels excluded).
        data : jax.numpy.ndarray
            Observed data values (flattened, masked pixels excluded).
        sigma : jax.numpy.ndarray
            Noise standard deviation at each pixel (flattened, masked excluded).

        Returns
        -------
        float
            Total log probability (sum over all valid pixels).
        """
        return jax.scipy.stats.norm.logpdf(x, loc=data, scale=sigma).sum()


# Correlated multi-variate normal noise
# ========================================================
def _shrunk_covariance(cube, shrink=None):
    """
    Estimate a pixel covariance from noise realizations, with shrinkage.

    The sample covariance is shrunk towards its diagonal,
    C = (1 - shrink) S + shrink diag(S), which is positive definite for any
    shrink > 0. If shrink is None, the optimal value is estimated from the
    realizations (Schafer & Strimmer 2005, Stat. Appl. Genet. Mol. Biol.,
    4, 32; target D, estimated on the correlations).

    Parameters
    ----------
    cube : array_like
        Noise realizations, shape (nreal, ny, nx).
    shrink : float or None, optional
        Shrinkage intensity in [0, 1]. Default is None (estimated).

    Returns
    -------
    cov : numpy.ndarray
        Covariance matrix, shape (ny * nx, ny * nx).
    shrink : float
        Shrinkage intensity used.
    """
    x = np.asarray(cube, dtype=float).reshape(np.shape(cube)[0], -1)
    n = x.shape[0]
    if n < 3:
        raise ValueError(f"At least 3 noise realizations are needed, not {n}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("The noise cube has non-finite values.")
    const = np.ptp(x, axis=0) == 0
    if np.any(const):
        raise ValueError(
            f"{np.count_nonzero(const)} pixels are constant in the noise cube."
        )
    x = x - x.mean(axis=0)
    var = np.sum(x**2, axis=0) / (n - 1)
    if shrink is None:
        # sums over pixel pairs i != j, via the nreal x nreal Gram matrix
        z = x / np.sqrt(var)
        z2 = z**2
        w2 = np.sum((z @ z.T) ** 2) - np.sum(np.sum(z2, axis=0) ** 2)
        zz = np.sum(np.sum(z2, axis=1) ** 2) - np.sum(z2**2)
        num = (zz - w2 / n) / (n - 1) ** 3
        shrink = float(np.clip(num / (w2 / (n - 1) ** 2 / n), 0, 1))
    else:
        shrink = float(shrink)
        if not 0 <= shrink <= 1:
            raise ValueError(f"shrink must be in [0, 1], not {shrink}.")
    cov = x.T @ x
    cov *= (1 - shrink) / (n - 1)
    np.fill_diagonal(cov, var)
    return cov, shrink


class NormalCorrelated:
    """
    Noise model with correlated multi-variate normal distribution.

    Attributes
    ----------
    cov : numpy.ndarray
        Covariance matrix of the noise over all pixels.
    icov : jax.numpy.ndarray
        Inverse of the covariance matrix over the valid pixels.
    shrink : float or None
        Shrinkage intensity used when estimating cov from a cube.
    norm : float
        Normalization factor for the log-likelihood.
    data : jax.numpy.ndarray
        Image data array.
    mask : jax.numpy.ndarray
        Boolean mask array.
    """

    def __init__(self, cov=None, icov=None, cube=None, **kwargs):
        """
        Initialize correlated normal noise model.

        Parameters
        ----------
        cov : array_like, optional
            Covariance matrix over all pixels, shape (npix, npix).
        icov : array_like, optional
            Inverse covariance matrix over all pixels. If provided, used
            instead of cov and cube.
        cube : array_like, optional
            3D array of noise realizations, shape (nreal, ny, nx). Used to
            estimate the covariance if neither cov nor icov is given.
        **kwargs : dict
            Additional keyword arguments:

            - shrink : float, optional
                Shrinkage of the covariance estimated from cube towards its
                diagonal, in [0, 1]. Default is None, which estimates the
                optimal value from the realizations.
        """
        for key in ("smooth", "kernel"):
            if key in kwargs:
                warnings.warn(
                    f"'{key}' is no longer supported and is ignored; the "
                    "covariance estimated from a cube is regularized by "
                    "shrinkage instead (see 'shrink')."
                )

        self.shrink = None
        if icov is not None:
            if cov is not None or cube is not None:
                warnings.warn(
                    "Inverse covariance matrix provided together with a "
                    "covariance matrix or noise cube. Using the inverse "
                    "covariance matrix."
                )
            cov = np.linalg.inv(np.asarray(icov, dtype=float))
        elif cov is not None:
            if cube is not None:
                warnings.warn(
                    "Both covariance matrix and noise cube provided. "
                    "Using covariance matrix."
                )
            cov = np.asarray(cov, dtype=float)
        elif cube is not None:
            cov, self.shrink = _shrunk_covariance(
                cube, kwargs.get("shrink", None)
            )
            if np.shape(cube)[0] < cov.shape[0]:
                warnings.warn(
                    "Fewer noise realizations than pixels: the estimated "
                    "covariance relies on shrinkage, and parameter "
                    "uncertainties can be off by a factor of 1.5 or more; "
                    "check them on simulated data."
                )
        else:
            raise ValueError(
                "Either a covariance matrix, its inverse, or a noise "
                "realization cube must be provided."
            )

        self.cov = 0.50 * (cov + cov.T)
        try:
            np.linalg.cholesky(self.cov)
        except np.linalg.LinAlgError:
            raise ValueError(
                "The noise covariance matrix is not positive definite."
            ) from None

    #   Set up noise model
    #   --------------------------------------------------------
    def __call__(self, data, mask):
        """
        Set up the correlated noise model with data and mask.

        Restricts the covariance to the valid pixels, factorizes it, and
        creates the log probability density function.

        Parameters
        ----------
        data : array_like
            Image data array to be modeled.
        mask : array_like
            Binary mask array (1=valid, 0=masked). Pixels where mask==0
            are excluded from likelihood calculations.
        """
        self.mask = jp.array(mask == 1.00)
        self.data = jp.array(data).at[self.mask].get()

        valid = np.asarray(self.mask).ravel()
        chol = np.linalg.cholesky(self.cov[np.ix_(valid, valid)])
        self.icov = jp.asarray(cho_solve((chol, True), np.eye(chol.shape[0])))
        logdet = 2.00 * np.sum(np.log(np.diag(chol)))
        self.norm = float(logdet + chol.shape[0] * np.log(2.00 * np.pi))
        self.logpdf_pure = type(self)._logpdf_norm
        self.logpdf_args = {
            "data": self.data,
            "icov": self.icov,
            "norm": jp.asarray(self.norm),
        }
        logpdf, args = jax.jit(self.logpdf_pure), self.logpdf_args
        self.logpdf = lambda xs: logpdf(xs, **args)

    @classmethod
    def _logpdf_norm(cls, x, data, icov, norm):
        """Compute the normalized log probability, with arrays as arguments."""
        return cls._logpdf(x, data, icov) - 0.50 * norm

    #   Noise log-pdf/likelihood function
    #   --------------------------------------------------------
    @staticmethod
    @jax.jit
    def _logpdf(x, data, icov):
        """
        Compute log probability for multivariate normal with covariance.

        JAX JIT-compiled static method that evaluates the quadratic form
        for a multivariate normal distribution using the inverse covariance
        matrix.

        Parameters
        ----------
        x : jax.numpy.ndarray
            Model values (flattened vector, masked pixels excluded).
        data : jax.numpy.ndarray
            Observed data values (flattened vector, masked pixels excluded).
        icov : jax.numpy.ndarray
            Inverse covariance matrix (2D array).

        Returns
        -------
        float
            Log probability: -0.5 * (x-data)^T @ icov @ (x-data)

        Notes
        -----
        The normalization constant is added separately in __call__().
        """
        res = x - data
        return -0.50 * res @ (icov @ res)


# Fourier-space independent noise
# ========================================================
class NormalFourier:
    """
    Noise model with independent noise in Fourier space.

    The noise covariance is defined in Fourier space.

    Attributes
    ----------
    cmask : jax.numpy.ndarray
        Boolean mask indicating which Fourier modes have non-zero noise.
    ftype : str
        Type of Fourier transform to use. Options are:

        - 'real' or 'rfft': real-to-complex FFT (for real input data)
        - 'full' or 'fft': complex-to-complex FFT (for complex input data)
    apod : jax.numpy.ndarray
        Apodization map applied to the data before Fourier transforming.
    cov : jax.numpy.ndarray
        Noise covariance in Fourier space.
    icov : jax.numpy.ndarray
        Inverse noise covariance in Fourier space.
    norm : float
        Normalization constant for the log-pdf.
    data : jax.numpy.ndarray
        Image data array. This is set when the model is called.
    mask : jax.numpy.ndarray
        Image mask array. This is set when the model is called.
    covmodel : str
        Covariance treatment: 'diagonal' (default) or 'banded'.
    chol_rows : jax.numpy.ndarray
        Sub-diagonal rows of the banded Cholesky factor of the non-diagonal
        covariance, arranged for the sequential solve. Only set when
        ``covmodel='banded'``.
    chol_diag : jax.numpy.ndarray
        Diagonal of the banded Cholesky factor. Only set when
        ``covmodel='banded'``.
    bandwidth : int
        Bandwidth of the Cholesky factor. Only set when
        ``covmodel='banded'``.
    norm_full : float
        Normalization constant for the banded log-pdf. Only set when
        ``covmodel='banded'``.
    """

    def __init__(
        self,
        cov=None,
        icov=None,
        cube=None,
        ftype="real",
        covmodel="diagonal",
        **kwargs,
    ):
        """
        Initialize Fourier-space noise model.

        Parameters
        ----------
        cov : array_like, optional
            Noise covariance in Fourier space. If not provided,
            computed from cube.
        icov : array_like, optional
            Inverse noise covariance in Fourier space. If provided,
            used directly.
        cube : array_like, optional
            3D array of noise realizations. First dimension is the number
            of realizations. Used to compute covariance if cov is None.
        ftype : str, optional, default 'real'
            Type of Fourier transform to use. Options are:

            - 'real' or 'rfft': real-to-complex FFT (for real input data)
            - 'full' or 'fft': complex-to-complex FFT (for complex input data)
        covmodel : str, optional, default 'diagonal'
            Covariance treatment in Fourier space:

            - 'diagonal': treat Fourier modes as independent (current
              default behavior).
            - 'banded': account for the mode-coupling induced by
              apodization via a banded, non-diagonal covariance and a
              banded Cholesky factorization. Requires ``cube``. The
              intrinsic noise power spectrum is estimated from the raw
              (unapodized) cube, and the known apodization window is
              applied analytically, rather than reusing the windowed
              periodogram used by ``covmodel='diagonal'`` -- so the two
              modes generally yield different covariance estimates from
              the same ``cube``, not just different likelihood treatments
              of the same estimate. See ``radius`` and ``ridge`` below.
        **kwargs : dict
            Additional keyword arguments:

            - apod : array_like, optional
                Apodization map applied to the data before Fourier
                transforming. Default is no apodization.
            - smooth : int, optional
                Number of smoothing iterations for covariance matrix.
                Default is 3.
            - kernel : array_like, optional
                Custom smoothing kernel. If None, uses a 5-point stencil.
            - tol : float, optional
                Only used when the covariance is estimated from ``cube``
                and ``covmodel='diagonal'``. Fourier modes whose raw
                (pre-smoothing) power estimate falls below ``tol`` times
                their own local (smoothed) power are excluded from the
                likelihood (their icov is set to 0), rather than kept
                with an inflated weight. Comparing against this local
                reference, rather than a single global scale, means the
                cutoff doesn't misfire on a noise spectrum with genuine,
                smoothly-varying dynamic range. Default is None, in which
                case it is derived automatically from the spread of
                ``log(raw / smoothed)`` via a robust (MAD-based) outlier
                threshold. Not applied when ``covmodel='banded'``.
            - radius : int, optional, default 8
                Only used when ``covmodel='banded'``. Coupling truncation
                radius, in Fourier-index units, for the banded covariance.
                Modes further apart than ``radius`` are treated as exactly
                uncorrelated. This also bounds the inner sum used to
                evaluate the coupling kernel itself.
            - ridge : float, optional, default 0.0
                Only used when ``covmodel='banded'``. Diagonal loading
                added to the banded covariance before factorization, as a
                fallback if truncation leaves it not strictly
                positive-definite. If factorization fails with
                ``ridge=0.0``, try increasing ``radius`` or ``ridge``.

        Warning
        -------
        ``covmodel='banded'`` is substantially more expensive than the
        default: setup performs a one-time banded Cholesky factorization,
        and every likelihood evaluation performs a sequential banded
        triangular solve that, unlike every other noise model in this
        module, does not fully vectorize/parallelize. Consider this cost
        for samplers requiring many likelihood evaluations. The banded
        covariance is also an approximation in a second sense: coupling
        that wraps around the row-major degrees-of-freedom ordering
        (modes within ``radius`` of the ``ky=0``/``ky=ny`` edge) is not
        captured, in addition to the ``radius`` truncation itself.
        """
        if ftype not in ["real", "rfft", "full", "fft"]:
            raise ValueError(
                "ftype must be either 'real'/'rfft' or 'full'/'fft'."
            )
        self.ftype = ftype

        if covmodel not in ["diagonal", "banded"]:
            raise ValueError("covmodel must be either 'diagonal' or 'banded'.")
        self.covmodel = covmodel

        self.apod = kwargs.get("apod", None)

        if self.covmodel == "banded":
            if cube is None:
                raise ValueError(
                    "covmodel='banded' requires a noise realization cube "
                    "(cube=...)."
                )
            if cov is not None or icov is not None:
                raise ValueError(
                    "covmodel='banded' does not accept cov/icov; "
                    "provide cube instead."
                )
            self._init_banded(cube, kwargs)
            return

        if icov is not None:
            self.cov = None
            self.icov = jp.asarray(icov.astype(float))

            if cov is not None:
                warnings.warn(
                    "Both covariance and inverse covariance matrix provided. \
                            Using inverse covariance matrix."
                )

            if cube is not None:
                warnings.warn(
                    "Both inverse covariance matrix and noise cube provided. \
                            Using inverse covariance matrix."
                )
        else:
            if cube is not None and cov is None:
                cube = jp.array(cube)

                self.apod = kwargs.get(
                    "apod", jp.ones((cube.shape[-2], cube.shape[-1]))
                )
                self.apod = jp.asarray(self.apod.astype(float))
                self.apod = jp.squeeze(self.apod)

                cov_raw = jp.fft.fft2(
                    cube * self.apod[None, ...], axes=(-2, -1)
                )
                cov_raw = jp.mean(jp.abs(cov_raw) ** 2, axis=0) / jp.mean(
                    self.apod**2
                )
                cov = cov_raw

                smooth = kwargs.get("smooth", 3)
                kernel = kwargs.get("kernel", None)
                cov = self._smooth_spectrum(cov, smooth, kernel)

                positive = jp.logical_and(cov_raw > 0.00, cov > 0.00)
                ratio = jp.where(
                    positive, cov_raw / jp.where(cov > 0.00, cov, 1.00), 0.00
                )

                tol = kwargs.get("tol", None)
                if tol is None:
                    lograt = jp.log(ratio.at[positive].get())
                    madrat = median_abs_deviation(
                        np.array(lograt), scale="normal"
                    )
                    tol = float(jp.exp(-5.00 * madrat))

                cov = cov.at[ratio < tol].set(jp.inf)

                if ftype in ["real", "rfft"]:
                    cov = cov[..., : cube.shape[-1] // 2 + 1]
            elif cov is not None and cube is not None:
                warnings.warn(
                    "Both covariance matrix and noise cube provided. \
                            Using covariance matrix."
                )
            elif cov is None and cube is None:
                raise ValueError(
                    "Either covariance matrix or noise realization cube "
                    "must be provided."
                )

            self.cov = jp.asarray(cov.astype(float))
            self.icov = 1.00 / self.cov

        mask_icov = jp.logical_or(self.icov == jp.inf, jp.isnan(self.icov))
        self.icov = self.icov.at[mask_icov].set(0.00)
        del mask_icov

    #   Shared spectrum-smoothing helper
    #   --------------------------------------------------------
    @staticmethod
    def _smooth_spectrum(spectrum, smooth, kernel):
        """
        Smooth a Fourier-space power spectrum with a wrap-boundary kernel.

        Parameters
        ----------
        spectrum : jax.numpy.ndarray
            Power spectrum to smooth.
        smooth : int
            Number of smoothing iterations. No-op if not positive.
        kernel : array_like or None
            Custom smoothing kernel. If None, uses a 5-point stencil.

        Returns
        -------
        jax.numpy.ndarray
            Smoothed spectrum.
        """
        if smooth <= 0:
            return spectrum

        if kernel is None:
            kernel = (
                np.array(
                    [
                        [0.00, 1.00, 0.00],
                        [1.00, 1.00, 1.00],
                        [0.00, 1.00, 0.00],
                    ]
                )
                / 5.00
            )
            kernel = CustomKernel(kernel)

        for _ in range(smooth):
            spectrum = jp.array(convolve(spectrum, kernel, boundary="wrap"))
        return spectrum

    #   Non-redundant real degrees-of-freedom basis for the rfft2 half-plane
    #   --------------------------------------------------------
    @staticmethod
    def _dof_index_maps(ny, nx):
        """
        Build the non-redundant real degrees-of-freedom basis.

        A real ``ny x nx`` image has exactly ``ny*nx`` real degrees of
        freedom. This enumerates them over the ``rfft2`` half-plane
        (``kx`` in ``0..nx//2``): interior columns contribute both the
        real and imaginary part of each mode; the self-conjugate-in-kx
        columns (``kx=0`` and, if ``nx`` is even, ``kx=nx//2``) keep only
        one representative per ``{ky, ny-ky}`` pair, with the fully
        self-conjugate points (``ky=0``, and ``ky=ny//2`` if ``ny`` even)
        contributing only their (real) real part.

        Parameters
        ----------
        ny, nx : int
            Image shape.

        Returns
        -------
        list of tuple
            ``(part, ky, kx)`` triples, ``part=0`` for the real part and
            ``part=1`` for the imaginary part, in row-major, Re/Im
            interleaved order.
        """
        kx_half = nx // 2 + 1
        dof = []
        for ky in range(ny):
            for kx in range(kx_half):
                selfconj_kx = kx == 0 or (nx % 2 == 0 and kx == nx // 2)
                if not selfconj_kx:
                    dof.append((0, ky, kx))
                    dof.append((1, ky, kx))
                    continue
                selfconj_ky = ky == 0 or (ny % 2 == 0 and ky == ny // 2)
                if selfconj_ky:
                    dof.append((0, ky, kx))
                elif ky <= (ny - 1) // 2:
                    dof.append((0, ky, kx))
                    dof.append((1, ky, kx))
        return dof

    @staticmethod
    def _canonicalize(ky, kx, ny, nx):
        """
        Map any Fourier-index pair to its non-redundant representative.

        Parameters
        ----------
        ky, kx : numpy.ndarray
            Fourier-index arrays (any integers, wrapped internally).
        ny, nx : int
            Image shape.

        Returns
        -------
        cky, ckx : numpy.ndarray
            The representative index, always with ``ckx`` in
            ``0..nx//2``, matching a position produced by
            ``_dof_index_maps``.
        reflected : numpy.ndarray of bool
            True where the representative is the complex conjugate of
            the input mode rather than the mode itself.
        """
        ky = ky % ny
        kx = kx % nx

        reflect_kx = kx > nx // 2
        ky = np.where(reflect_kx, (-ky) % ny, ky)
        kx = np.where(reflect_kx, (-kx) % nx, kx)

        selfconj_kx = (kx == 0) | ((nx % 2 == 0) & (kx == nx // 2))
        selfconj_ky = (ky == 0) | ((ny % 2 == 0) & (ky == ny // 2))
        reflect_ky = selfconj_kx & ~selfconj_ky & (ky > (ny - 1) // 2)
        ky = np.where(reflect_ky, (-ky) % ny, ky)

        return ky, kx, reflect_kx ^ reflect_ky

    #   Banded non-diagonal Fourier covariance construction
    #   --------------------------------------------------------
    @classmethod
    def _build_banded_covariance(cls, apod, spectrum, dof, radius, ridge):
        """
        Build the banded, non-diagonal Fourier covariance.

        Apodization couples neighboring Fourier modes (a real-space
        multiplication is a convolution in Fourier space). This computes
        the real covariance of the reduced degrees-of-freedom basis
        (``_dof_index_maps``) induced by that coupling, truncated to
        modes within ``radius`` of each other, directly from the
        deterministic apodization window and the intrinsic (pre-window)
        noise power spectrum -- without ever forming a dense matrix.

        The degrees-of-freedom basis is flattened row-major over ``ky``,
        so coupling that wraps around the ``ky=0``/``ky=ny`` seam (modes
        within ``radius`` of that edge) falls outside any single global
        band and is dropped rather than captured -- a known approximation
        on top of the ``radius`` truncation itself, affecting a fraction
        of modes of order ``radius / ny``.

        Parameters
        ----------
        apod : numpy.ndarray
            Apodization window, shape ``(ny, nx)``.
        spectrum : numpy.ndarray
            Intrinsic (pre-apodization) noise power spectrum, shape
            ``(ny, nx)``.
        dof : list of tuple
            Output of ``_dof_index_maps(ny, nx)``.
        radius : int
            Coupling truncation radius, in Fourier-index units. Also
            bounds the inner sum used to evaluate the coupling kernel.
            Couplings that Hermitian reflection maps far apart in the
            degrees-of-freedom ordering (rare, near the ``kx=nx//2``
            boundary) are dropped rather than allowed to grow the band.
        ridge : float
            Diagonal loading added before returning.

        Returns
        -------
        numpy.ndarray
            Lower-banded storage (``scipy.linalg.cholesky_banded``
            convention) of the truncated covariance, shape
            ``(bandwidth + 1, len(dof))``.
        """
        ny, nx = apod.shape
        kx_half = nx // 2 + 1
        n = len(dof)
        npix = ny * nx

        idx_re = -np.ones((ny, kx_half), dtype=int)
        idx_im = -np.ones((ny, kx_half), dtype=int)
        for j, (part, ky, kx) in enumerate(dof):
            if part == 0:
                idx_re[ky, kx] = j
            else:
                idx_im[ky, kx] = j

        w = np.fft.fft2(apod)
        p_n = spectrum

        ky_grid, kx_grid = np.mgrid[0:ny, 0:kx_half]

        radius_y = min(radius, (ny - 1) // 2)
        radius_x = min(radius, (nx - 1) // 2)
        offsets_y = range(-radius_y, radius_y + 1)
        offsets_x = range(-radius_x, radius_x + 1)

        bandwidth_bound = 2 * radius_y * kx_half + 2 * radius_x + 1
        ab = np.zeros((bandwidth_bound + 1, n))
        max_row = 0

        pn_shifts = {
            (vy, vx): np.roll(np.roll(p_n, vy, axis=0), vx, axis=1)[
                :, :kx_half
            ]
            for vy in range(-radius_y, radius_y + 1)
            for vx in range(-radius_x, radius_x + 1)
        }

        for dy in offsets_y:
            for dx in offsets_x:
                gamma = np.zeros((ny, kx_half), dtype=complex)
                pival = np.zeros((ny, kx_half), dtype=complex)
                for vy in offsets_y:
                    for vx in offsets_x:
                        wv = w[vy % ny, vx % nx]
                        wv_delta = w[(vy + dy) % ny, (vx + dx) % nx]
                        pn_shift = pn_shifts[vy, vx]
                        gamma += wv * np.conj(wv_delta) * pn_shift

                        w_neg_v = w[(-vy) % ny, (-vx) % nx]
                        pn_shift2 = pn_shifts[-vy, -vx]
                        iy2 = (2 * ky_grid + dy + vy) % ny
                        ix2 = (2 * kx_grid + dx + vx) % nx
                        pival += w_neg_v * pn_shift2 * w[iy2, ix2]

                gamma /= npix**2
                pival /= npix**2

                cky, ckx, reflected = cls._canonicalize(
                    ky_grid + dy, kx_grid + dx, ny, nx
                )

                g = np.where(reflected, pival, gamma)
                p = np.where(reflected, gamma, pival)

                a_ = 0.50 * (g.real + p.real)
                b_ = 0.50 * (g.real - p.real)
                d_ = 0.50 * (g.imag + p.imag)
                c_ = 0.50 * (p.imag - g.imag)

                j_re, j_im = idx_re, idx_im
                i_re, i_im = idx_re[cky, ckx], idx_im[cky, ckx]

                blocks = (
                    (a_, j_re, i_re),
                    (b_, j_im, i_im),
                    (c_, j_re, i_im),
                    (d_, j_im, i_re),
                )
                for val, jarr, iarr in blocks:
                    valid = (jarr >= 0) & (iarr >= 0)
                    if not np.any(valid):
                        continue
                    jj = jarr[valid]
                    ii = iarr[valid]
                    vv = val[valid]
                    row = np.where(ii >= jj, ii - jj, jj - ii)
                    col = np.where(ii >= jj, jj, ii)
                    inband = row < ab.shape[0]
                    ab[row[inband], col[inband]] = vv[inband]
                    if np.any(inband):
                        max_row = max(max_row, int(row[inband].max()))

        ab = ab[: max_row + 1]
        ab[0] += ridge
        return ab

    #   Set up banded (non-diagonal) covariance model
    #   --------------------------------------------------------
    def _init_banded(self, cube, kwargs):
        """
        Initialize the banded non-diagonal Fourier covariance model.

        Estimates the intrinsic noise power spectrum from the raw
        (unapodized) cube, then builds and factorizes the banded
        covariance induced by the known apodization window. See
        ``covmodel`` in ``__init__``.

        Parameters
        ----------
        cube : array_like
            3D array of noise realizations.
        kwargs : dict
            Keyword arguments forwarded from ``__init__`` (``apod``,
            ``smooth``, ``kernel``, ``radius``, ``ridge``).
        """
        cube = jp.array(cube)

        self.apod = kwargs.get(
            "apod", jp.ones((cube.shape[-2], cube.shape[-1]))
        )
        self.apod = jp.asarray(self.apod.astype(float))
        self.apod = jp.squeeze(self.apod)

        spectrum = jp.fft.fft2(cube, axes=(-2, -1))
        spectrum = jp.mean(jp.abs(spectrum) ** 2, axis=0)

        smooth = kwargs.get("smooth", 3)
        kernel = kwargs.get("kernel", None)
        spectrum = self._smooth_spectrum(spectrum, smooth, kernel)

        radius = kwargs.get("radius", 8)
        ridge = kwargs.get("ridge", 0.00)

        ny, nx = cube.shape[-2], cube.shape[-1]
        dof = self._dof_index_maps(ny, nx)

        ab = self._build_banded_covariance(
            np.asarray(self.apod), np.asarray(spectrum), dof, radius, ridge
        )

        try:
            chol = cholesky_banded(ab, lower=True)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                "Banded covariance is not positive-definite; try "
                "increasing 'radius' or setting 'ridge' > 0."
            ) from exc

        bandwidth = chol.shape[0] - 1
        n = len(dof)

        cols = np.arange(n)[:, None] - 1 - np.arange(bandwidth)[None, :]
        valid = cols >= 0
        cols_clip = np.clip(cols, 0, n - 1)
        rows = np.arange(1, bandwidth + 1)[None, :] + np.zeros_like(cols)
        chol_rows = np.where(valid, chol[rows, cols_clip], 0.00)

        self.covmodel = "banded"
        self.radius = radius
        self.bandwidth = bandwidth
        self.chol_rows = jp.asarray(chol_rows)
        self.chol_diag = jp.asarray(chol[0])
        self.norm_full = n * float(np.log(2.00 * np.pi)) + 2.00 * float(
            np.sum(np.log(chol[0]))
        )

        parts = np.array([d[0] for d in dof])
        self.dof_ky = jp.asarray(np.array([d[1] for d in dof]))
        self.dof_kx = jp.asarray(np.array([d[2] for d in dof]))
        self.dof_is_im = jp.asarray(parts == 1)

    #   Set up noise model
    #   --------------------------------------------------------
    def __call__(self, data, mask):
        """
        Set up the Fourier-space noise model with data and mask.

        Processes the input data and mask, computes normalization for
        Fourier-space likelihood, and creates the JIT-compiled log
        probability density function.

        Parameters
        ----------
        data : array_like
            Image data array to be modeled.
        mask : array_like
            Binary mask array (1=valid, 0=masked). All pixels must be
            unmasked for this noise model.

        Raises
        ------
        ValueError
            If any pixels are masked (NormalFourier requires full images).

        Notes
        -----
        - Requires all pixels to be valid (no masking)
        - Computes covariance mask (cmask) for non-zero modes
        - Creates JIT-compiled log-likelihood with apodization
        """
        self.mask = jp.array(mask == 1.00)
        self.data = jp.array(data)

        if self.apod is None:
            self.apod = jp.ones(self.data.shape)

        if not np.all(self.mask):
            raise ValueError(
                "NormalFourier noise model requires full image "
                "(no masked pixels)."
            )

        if self.covmodel == "banded":
            self.logpdf_pure = partial(
                type(self)._logpdf_full, dmask=self.mask
            )
            self.logpdf_args = {
                "data": self.data,
                "apod": self.apod,
                "dof_ky": self.dof_ky,
                "dof_kx": self.dof_kx,
                "dof_is_im": self.dof_is_im,
                "chol_rows": self.chol_rows,
                "chol_diag": self.chol_diag,
                "norm_full": self.norm_full,
            }
            logpdf, args = jax.jit(self.logpdf_pure), self.logpdf_args
            self.logpdf = lambda xs: logpdf(xs, **args)
            return

        self.cmask = self.icov != 0.00

        ny, nx = self.data.shape[-2], self.data.shape[-1]

        if self.ftype in ["real", "rfft"]:
            weight = jp.full(self.icov.shape, 2.00)
            weight = weight.at[..., 0].set(1.00)
            if nx % 2 == 0:
                weight = weight.at[..., -1].set(1.00)
            selfconj_kx = [0] + (
                [self.icov.shape[-1] - 1] if nx % 2 == 0 else []
            )
        else:
            weight = jp.ones(self.icov.shape)
            selfconj_kx = [0] + ([nx // 2] if nx % 2 == 0 else [])

        selfconj_ky = [0] + ([ny // 2] if ny % 2 == 0 else [])
        pair_weight = jp.full(self.icov.shape, 2.00)
        for kyv in selfconj_ky:
            for kxv in selfconj_kx:
                pair_weight = pair_weight.at[kyv, kxv].set(1.00)

        self.norm = jp.sum(
            weight.at[self.cmask].get()
            * jp.log(
                2.00
                * jp.pi
                / (
                    pair_weight.at[self.cmask].get()
                    * self.icov.at[self.cmask].get()
                )
            )
        )

        icov_weighted = weight * self.icov

        def _logpdf(xs):
            factor = self._logpdf(
                xs,
                self.data,
                icov_weighted,
                self.mask,
                self.cmask,
                self.apod,
                self.ftype,
            )
            return factor - 0.50 * self.norm

        self.logpdf = jax.jit(_logpdf)

    #   Noise log-pdf/likelihood function
    #   --------------------------------------------------------
    @staticmethod
    def _logpdf(x, data, icov, dmask, cmask, apod, ftype="real"):
        """
        Compute log probability for independent noise in Fourier space.

        Static method that evaluates chi-squared in Fourier space using the
        inverse covariance. Residuals are apodized before transformation.

        Parameters
        ----------
        x : jax.numpy.ndarray
            Model values (flattened vector).
        data : jax.numpy.ndarray
            Observed data array (2D image).
        icov : jax.numpy.ndarray
            Inverse covariance in Fourier space (2D).
        dmask : jax.numpy.ndarray
            Boolean mask for valid pixels in data space.
        cmask : jax.numpy.ndarray
            Boolean mask for non-zero modes in Fourier space.
        apod : jax.numpy.ndarray
            Apodization array applied before FFT.
        ftype : str, optional
            Fourier transform type ('real'/'rfft' or 'full'/'fft').
            Default is 'real'.

        Returns
        -------
        float
            Log probability: -0.5 * sum(icov * |FFT(residual * apod)|^2)

        Notes
        -----
        The normalization constant is added separately in __call__().
        """
        fft = jp.fft.rfft2 if ftype in ["real", "rfft"] else jp.fft.fft2

        xmap = jp.zeros(dmask.shape)
        xmap = xmap.at[dmask].set(x)

        chisq = fft((xmap - data) * apod, axes=(-2, -1))
        chisq = icov * jp.abs(chisq) ** 2
        return -0.50 * jp.sum(chisq.at[cmask].get())

    #   Banded non-diagonal noise log-pdf/likelihood function
    #   --------------------------------------------------------
    @staticmethod
    def _logpdf_full(
        x,
        data,
        dmask,
        apod,
        dof_ky,
        dof_kx,
        dof_is_im,
        chol_rows,
        chol_diag,
        norm_full,
    ):
        """
        Compute log probability for banded non-diagonal Fourier noise.

        Static method that solves the banded Cholesky system via a
        sequential forward substitution, implemented as a JAX scan so it
        stays jit/vmap/grad-compatible.

        Parameters
        ----------
        x : jax.numpy.ndarray
            Model values (flattened vector).
        data : jax.numpy.ndarray
            Observed data array (2D image).
        dmask : jax.numpy.ndarray
            Boolean mask for valid pixels in data space.
        apod : jax.numpy.ndarray
            Apodization array applied before FFT.
        dof_ky, dof_kx : jax.numpy.ndarray
            Fourier-index positions of the reduced real degrees of
            freedom, in ``rfft2`` output coordinates.
        dof_is_im : jax.numpy.ndarray
            Boolean array selecting the imaginary (True) or real (False)
            part of the mode at each degree of freedom.
        chol_rows : jax.numpy.ndarray
            Off-diagonal banded Cholesky coefficients, shape
            ``(N, bandwidth)``, nearest-neighbor first.
        chol_diag : jax.numpy.ndarray
            Diagonal banded Cholesky coefficients, shape ``(N,)``.
        norm_full : float
            Precomputed normalization constant.

        Returns
        -------
        float
            Log probability of the banded non-diagonal Gaussian.
        """
        xmap = jp.zeros(dmask.shape)
        xmap = xmap.at[dmask].set(x)

        rfft = jp.fft.rfft2((xmap - data) * apod, axes=(-2, -1))
        vals = rfft[dof_ky, dof_kx]
        r = jp.where(dof_is_im, jp.imag(vals), jp.real(vals))

        def step(window, inputs):
            r_i, row_i, diag_i = inputs
            y_i = (r_i - jp.dot(row_i, window)) / diag_i
            window = jp.concatenate([y_i[None], window[:-1]])
            return window, y_i

        window0 = jp.zeros(chol_rows.shape[1])
        _, y = jax.lax.scan(step, window0, (r, chol_rows, chol_diag))

        chisq = jp.sum(y**2)
        return -0.50 * chisq - 0.50 * norm_full


# Correlated noise for radio-interferometric data
# ========================================================
class NormalRI:
    """
    Noise model for radio-interferometric data.

    Computes the Fourier-space likelihood using an image-based approximation
    by describing the interferometric transfer function and noise covariance
    via its image-space dirty beam.

    Attributes
    ----------
    options : dict
        Dictionary of accepted noise model identifiers and their aliases.
    select : str or None
        Selected noise model identifier from the provided keyword arguments.
    kwargs : dict
        Keyword arguments provided for specifying the noise model.
    data : jax.numpy.ndarray
        Image data array.
        This is set automatically from the reference image.
    mask : jax.numpy.ndarray
        Boolean mask array.
        This is set automatically from the reference image.
    sigma : float
        Noise standard deviation.

    References
    ----------
    Powell, D., et al., MNRAS, 501, 515 (2021)
    Powell, D., et al., MNRAS, 516, 1808 (2022)
    Zhang, N., et al., arXiv:2508.08393 (2025)
    """

    def __init__(self, **kwargs):
        """
        Initialize radio-interferometric noise model.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments for specifying the noise model.
            Accepted keywords (with aliases):

            - sigma : float, optional
                Standard deviation of the noise. Default is None, in
                which case the noise level is estimated using the
                median absolute deviation. Accepted aliases: ``sig``,
                ``std``, ``rms``, ``stddev``.
            - var : float, optional
                Variance of the noise.
                Accepted aliases: ``var``, ``variance``.
            - wht : float, optional
                Weight (inverse variance) of the noise.
                Accepted aliases: ``wht``, ``wgt``, ``weight``,
                ``weights``, ``invvar``.
        """
        self.options = {
            "sig": ["sigma", "sig", "std", "rms", "stddev"],
            "var": ["var", "variance"],
            "wht": ["wht", "wgt", "weight", "weights", "invvar"],
        }

        options = (
            self.options["sig"] + self.options["var"] + self.options["wht"]
        )

        self.select = np.array([key for key in options if key in kwargs])
        if self.select.shape[0] > 1:
            raise ValueError(
                "Multiple noise identifiers found in kwargs. "
                "Please use only one of sigma, variance, or weight."
            )
        self.select = self.select[0] if self.select.shape[0] == 1 else None

        self.kwargs = {key: kwargs[key] for key in options if key in kwargs}

    #   Estimate/build noise statistics
    #   --------------------------------------------------------
    def getsigma(self):
        """
        Estimate or build the noise standard deviation.

        Returns
        -------
        float
            The noise standard deviation.
        """
        if self.select is None:
            sigma = median_abs_deviation(
                x=self.data.at[self.mask == 1].get(),
                scale="normal",
                nan_policy="omit",
                axis=None,
            )
            sigma = float(sigma)

            if MPI_RANK == 0:
                print(
                    "Using MAD for estimating noise level\n"
                    f"- noise level: {sigma:.2E} [image units]"
                )
        elif isinstance(self.select, str):
            try:
                sigma = float(self.kwargs[self.select])
            except (TypeError, ValueError):
                raise ValueError(
                    f"Invalid type for noise parameter {self.select} [{self.kwargs[self.select]}]. "
                    "Must be a float or int."
                )
            if not sigma > 0.00:
                raise ValueError(
                    f"Scalar noise {self.select}={sigma} must be positive."
                )

            if self.select in self.options["var"]:
                sigma = np.sqrt(sigma)
            elif self.select in self.options["wht"]:
                sigma = 1.00 / np.sqrt(sigma)
            elif self.select not in self.options["sig"]:
                raise ValueError("Unrecognized noise identifier")
        return sigma

    #   Set up noise model
    #   --------------------------------------------------------
    def __call__(self, data, mask):
        """
        Set up the radio-interferometric noise model with data and mask.

        Processes the input data and mask, computes or estimates the noise
        standard deviation, and creates the JIT-compiled log probability
        density function for likelihood evaluation.

        Parameters
        ----------
        data : array_like
            Image data array (dirty image) to be modeled.
        mask : array_like
            Binary mask array (1=valid, 0=masked). Pixels where mask==0
            are excluded from likelihood calculations.

        Notes
        -----
        - Computes noise standard deviation via getsigma()
        - Creates a JIT-compiled log-likelihood using the image-space
          approximation for radio-interferometric data
        """
        self.mask = jp.array(mask)
        self.data = jp.array(data)

        self.sigma = self.getsigma()

        self.mask = self.mask == 1.00
        self.norm = 0.00
        self.data = self.data.at[self.mask].get()

        def _logpdf(xr, xs):
            factor = self._logpdf(
                xr,
                xs,
                self.data,
                self.sigma,
            )
            return factor - 0.50 * self.norm

        self.logpdf = jax.jit(_logpdf)

    #   Noise log-pdf/likelihood function
    #   --------------------------------------------------------
    @staticmethod
    def _logpdf(xr, xs, data, sigma):
        """
        Compute log probability for the image-space RI likelihood.

        Static method that evaluates the radio-interferometric chi-squared
        using the image-space cross-correlation approximation, where the
        dirty beam encodes the interferometric transfer function.

        Parameters
        ----------
        xr : jax.numpy.ndarray
            Raw sky model image (masked pixels excluded).
        xs : jax.numpy.ndarray
            Dirty-beam-convolved model image (masked pixels excluded).
        data : jax.numpy.ndarray
            Observed dirty image (masked pixels excluded).
        sigma : float
            Noise standard deviation.

        Returns
        -------
        float
            Log probability:
            -0.5 * sum((xs - 2 * data) * xr) / sigma**2

        Notes
        -----
        The normalization constant is added separately in __call__().
        """
        chisq = (xs - 2.00 * data) * xr
        return -0.50 * jp.sum(chisq) / sigma**2
