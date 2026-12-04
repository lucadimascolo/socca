"""Reference gNFW Abel integral used by both the profile and the emulator."""

import jax
import jax.numpy as jp
import jax.scipy.special
import numpy as np
from quadax import quadgk


@jax.jit
def getzero(alpha, beta, gamma):
    """Compute the exact Abel-projected gNFW integral at x=0.

    Parameters
    ----------
    alpha : float
        Intermediate slope parameter.
    beta : float
        Outer slope parameter.
    gamma : float
        Inner slope parameter.

    Returns
    -------
    float
        Exact value of the projected integral at x=0, computed analytically
        via the Euler beta function; infinite for gamma >= 1.
    """
    finite = gamma < 1.00
    a1 = (1.00 - jp.where(finite, gamma, 0.00)) / alpha
    a2 = (beta - 1.00) / alpha
    # ln B from ln Gamma: jax's betaln errs by up to 1.3e-6 (a1, a2 = 8, 2.7)
    gammaln = jax.scipy.special.gammaln
    log_y = jp.log(2.00 / alpha) + gammaln(a1) + gammaln(a2) - gammaln(a1 + a2)
    return jp.where(finite, jp.exp(log_y), jp.inf)


def profile(x, alpha, beta, gamma):
    """Evaluate the 3D gNFW density profile at dimensionless radius x = r/rc.

    Parameters
    ----------
    x : ndarray
        Dimensionless radius (r / rc).
    alpha : float
        Intermediate slope.
    beta : float
        Outer slope.
    gamma : float
        Inner slope.

    Returns
    -------
    ndarray
        Profile values at x.
    """
    factor = 1.00 + x**alpha
    factor = factor ** ((gamma - beta) / alpha)
    return factor / x**gamma


def _lnxprofile(lnx, alpha, beta, gamma):
    """Evaluate ln[x profile(x)] from ln x."""
    # concave in ln x, with its peak at x^alpha = (1 - gamma) / (beta - 1)
    return (1.00 - gamma) * lnx - (beta - gamma) / alpha * jp.logaddexp(
        0.00, alpha * lnx
    )


def _bisect(inside, outside, level, alpha, beta, gamma):
    """Return the outer end of a bracket of the ln x where _lnxprofile = level."""

    def halve(_, ends):
        inside, outside = ends
        mid = 0.50 * (inside + outside)
        above = _lnxprofile(mid, alpha, beta, gamma) > level
        return jp.where(above, mid, inside), jp.where(above, outside, mid)

    return jax.lax.fori_loop(0, 64, halve, (inside, outside))[1]


def bounds(alpha, beta, gamma, lnxmin, lnxmax):
    """Range in ln x of the projection grid, at least [lnxmin, lnxmax]."""
    # the profile bends where x^alpha passes 1 and q = (1 - gamma) /
    # (beta - 1), the peak of x p(x); corrections to its power laws go as
    # e^(-alpha |ln x - ln x_bend|), so 12 / alpha below and 5 / alpha
    # above leave them negligible
    lq = jp.log((1.00 - gamma) / (beta - 1.00))
    lo = jp.minimum(lnxmin, (jp.minimum(lq, 0.00) - 12.00) / alpha)
    # J falls as x^(1 - beta) past the bend: to ~e^-300 of J(0)
    lt = jp.maximum(lq, 0.00) / alpha
    hi = jp.clip(lt + 5.00 / alpha, lnxmax, lt + 300.00 / (beta - 1.00))
    # exp overflows past e^709.8 and underflows past e^-744
    return jp.maximum(lo, -700.00), jp.minimum(hi, 700.00)


def integrand(u, xc, alpha, beta, gamma):
    """Abel integrand at projected radius xc, in u with x = xc cosh(u)."""
    # x dx / sqrt(x^2 - xc^2) = x du: no endpoint singularity
    # ln x = ln xc + u + ln(1 + e^-2u) - ln 2, as cosh(u) overflows in the tail
    lnx = jp.log(xc) + u + jp.log1p(jp.exp(-2.00 * u)) - jp.log(2.00)
    return jp.exp(_lnxprofile(lnx, alpha, beta, gamma))


def integral_(xc, alpha, beta, gamma, eps=1.00e-08):
    """Compute the Abel-projected gNFW integral at one projected radius xc > 0."""
    # breakpoint at the peak of x p(x), x^alpha = (1 - gamma) / (beta - 1)
    peak = jp.exp(jp.log((1.00 - gamma) / (beta - 1.00)) / alpha) / xc
    upeak = jax.lax.stop_gradient(jp.arccosh(jp.maximum(peak, 1.00)))
    # quadax errs (status 8) on a first interval below ~1e-8
    upeak = jp.where(upeak < 1.00e-03, 0.00, upeak)
    factor = quadgk(
        integrand,
        (0.00, upeak, jp.inf),
        args=(xc, alpha, beta, gamma),
        # relative only: J spans ~1e-38 (gamma = -5) to ~1e2 (gamma -> 1)
        epsabs=0.00,
        epsrel=eps,
    )
    return 2.00 * factor[0]


def integral(
    xc, alpha, beta, gamma, eps=1.00e-08, quadrature="fixed", nodes=(32, 16)
):
    """Compute the Abel-projected gNFW integral at the projected radii xc > 0.

    ``quadrature`` is ``"fixed"`` (Gauss-Legendre rule of ``nodes``, panels
    and points per panel, on the window in u that holds the integral) or
    ``"adaptive"`` (quadgk to the relative tolerance ``eps``).
    """
    if quadrature == "adaptive":
        return jax.vmap(integral_, in_axes=(0, None, None, None, None))(
            xc, alpha, beta, gamma, eps
        )
    panels, points = nodes
    t, w = np.polynomial.legendre.leggauss(points)
    t = ((np.arange(panels)[:, None] + 0.50 * (t + 1.00)) / panels).ravel()
    w = np.tile(0.50 * w / panels, panels)

    def one(xc):
        lnxc = jp.log(xc)
        # the window leaves out x p(x) below e^-40 of its maximum on
        # [xc, inf), where the concave ln[x p(x)] peaks at top
        top = jp.maximum(jp.log((1.00 - gamma) / (beta - 1.00)) / alpha, lnxc)
        level = _lnxprofile(top, alpha, beta, gamma) - 40.00
        # its slope is below (1 - beta)/2 past ln x = right and above
        # (1 - gamma)/2 before left, so it drops by 40 within 80/(beta - 1)
        # and 80/(1 - gamma) of them
        right = jp.log1p(2.00 * (1.00 - gamma) / (beta - 1.00)) / alpha
        left = jp.log((1.00 - gamma) / (2.00 * beta - gamma - 1.00)) / alpha
        hi = jp.maximum(right, top) + 80.00 / (beta - 1.00) + 1.00
        lo = jp.minimum(left, top) - 80.00 / (1.00 - gamma)
        ends = jp.stack(
            [
                _bisect(top, jp.maximum(lo, lnxc), level, alpha, beta, gamma),
                _bisect(top, hi, level, alpha, beta, gamma),
            ]
        )
        # u = arccosh(x / xc); the ends carry e^-40 of the integrand, so no
        # derivative through them
        L = jax.lax.stop_gradient(jp.maximum(ends - lnxc, 0.00))
        ulo, uhi = L + jp.log1p(jp.sqrt(-jp.expm1(-2.00 * L)))
        u = ulo + (uhi - ulo) * t
        return (
            2.00
            * (uhi - ulo)
            * jp.sum(w * integrand(u, xc, alpha, beta, gamma))
        )

    return jax.vmap(one)(xc)
