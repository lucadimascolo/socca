"""Self-similar gNFW pressure profile set by M500 and z."""

import astropy.constants as const
import astropy.units as u
import jax
import jax.numpy as jp
import numpy as np
import numpyro.distributions

from ... import cosmology
from .. import config
from .gnfw import gNFW
from .gnfw.model import getzero

__all__ = ["SelfSimilar"]


class SelfSimilar(gNFW):
    """
    gNFW pressure profile of a cluster of mass M500 at redshift z.

    P(r) = P0 P500 p(c500 r / R500), p the gNFW shape, with P500 and its
    scaling per family in ``config.SelfSimilar.families``
    (``SelfSimilar.families()`` lists them). The map is the Compton y,
    sigma_T / (m_e c^2) times the projected pressure, so the image must be
    in units of y. M500 [Msun], z, P0, c500 and the slopes are parameters;
    the cosmology is that of the model (see ``Model.set_cosmology``). E(z)
    and D_A(z) are tabulated up to ``config.SelfSimilar.zmax`` (or the
    upper end of the z prior) and held beyond: a Gaussian z near 0 should
    be truncated, ``TruncatedNormal(mean, sigma, low=0.0)``.

    Parameters
    ----------
    family : str, optional
        A family of ``SelfSimilar.families()``. Default is
        ``config.SelfSimilar.family``.
    flavor : str, optional
        A flavor of that family. Default is ``config.SelfSimilar.flavor``.
    **kwargs
        Parameters and the numerical settings of gNFW.
    """

    _scale_radius = None
    _scale_amp = None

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
        cfg = config.SelfSimilar
        family = cfg.family if family is None else family
        flavor = cfg.flavor if flavor is None else flavor
        if family not in cfg.families:
            raise ValueError(
                f"Unknown family {family!r}: see SelfSimilar.families()."
            )
        if flavor not in cfg.families[family]["flavors"]:
            raise ValueError(
                f"Unknown flavor {flavor!r} for {family}: see "
                "SelfSimilar.families()."
            )
        p500 = cfg.families[family].get("p500", "electron")
        if p500.lower() not in ("electron", "gas"):
            raise ValueError(
                f"Unknown p500 {p500!r} for {family}: use 'electron' or 'gas'."
            )
        norm = cfg.families[family].get("norm", "centre")
        if norm.lower() not in ("centre", "center", "r500"):
            raise ValueError(
                f"Unknown norm {norm!r} for {family}: use 'centre' or 'R500'."
            )
        values = cfg.families[family]["flavors"][flavor]
        slopes = {k: values[k] for k in ("alpha", "beta", "gamma")}
        super().__init__(**{**slopes, **kwargs})
        self.removeparameter("rc")
        self.removeparameter("Ic")

        self._initialized = False
        self.family, self.flavor = family, flavor
        self._scaling, self._values = cfg.families[family], values
        self._cosmo = cosmology.DEFAULT
        self.z = kwargs.get("z", cfg.z)
        self.M500 = kwargs.get("M500", cfg.M500)
        self.P0 = kwargs.get("P0", values["P0"])
        self.c500 = kwargs.get("c500", values["c500"])
        self.units.update(dict(M500="Msun", z="", P0="", c500=""))
        for key in ("alpha", "beta", "gamma"):
            self.units[key] = self.units.pop(key)
        self.description.update(
            dict(
                M500="Mass within R500",
                z="Redshift",
                P0="Pressure normalisation, in units of P500",
                c500="Concentration, R500 / rs",
            )
        )
        self._initialized = True

    @property
    def cosmo(self):  # noqa: D102
        return self._cosmo

    @cosmo.setter
    def cosmo(self, value):  # noqa: D102
        self._cosmo = value
        self._tabulate_cosmology()

    @property
    def z(self):  # noqa: D102
        return self._z

    @z.setter
    def z(self, value):  # noqa: D102
        self._z = value
        self._tabulate_cosmology()

    def _tabulate_cosmology(self):
        """Tabulate E(z) and D_A(z) / z [Mpc] up to the largest z, to ztol."""
        cfg = config.SelfSimilar
        c = self._cosmo
        hd = c.hubble_distance.to(u.Mpc).value
        hi = self.z if np.isscalar(self.z) else 0.00
        if isinstance(self.z, numpyro.distributions.Distribution):
            hi = getattr(self.z.support, "upper_bound", 0.00)
        zmax = max(cfg.zmax, float(hi)) if np.isfinite(hi) else cfg.zmax

        def table(t):
            z = zmax * t**3
            d = c.angular_diameter_distance(z).to(u.Mpc).value
            q = np.divide(d, z, out=np.full_like(z, hd), where=z > 0.00)
            return np.stack([c.efunc(z), q])

        # cubic grid in z, halved until linear interpolation errs < ztol at
        # the midpoints; D_A / z -> c / H0 at z = 0; midpoints below z = 1e-3
        # are skipped (astropy's D_A cancels digits at z ~ 1e-10)
        t = np.linspace(0.00, 1.00, 17)
        f = table(t)
        err = np.inf
        while err > cfg.ztol:
            tm = 0.50 * (t[1:] + t[:-1])
            fm = table(tm)
            err = np.abs(0.50 * (f[:, 1:] + f[:, :-1]) / fm - 1.00)
            err = err[:, zmax * tm**3 > 1.00e-03].max()
            t = np.insert(t, np.arange(1, t.size), tm)
            f = np.insert(f, np.arange(1, f.shape[1]), fm, axis=1)
        self._cosmo_table = dict(
            z=zmax * t**3,
            E=f[0],
            DAz=f[1],
            rhoc0=c.critical_density0.to(u.Msun / u.Mpc**3).value,
            H0=c.H0.to(u.km / u.s / u.Mpc).value,
        )
        if "profile" in self.__dict__:
            self._rebuild_profile()

    def _numerics_key(self):
        """Return the settings that change the profile but are not parameters."""
        return super()._numerics_key() + (self._cosmo,)

    def _scales(self, M500, z, P0, c500, alpha, beta, gamma):
        """Scale radius rs [Mpc], pressure normalisation [keV cm^-3] and slopes of M500, z."""
        tab, f, v = self._cosmo_table, self._scaling, self._values
        hr = tab["H0"] / f["H0"]
        E = jp.interp(z, tab["z"], tab["E"])
        rhoc = tab["rhoc0"] * E**2
        r500 = (3.00 * M500 / (4.00 * jp.pi * 500.00 * rhoc)) ** (1.00 / 3.00)
        G = const.G.to(u.keV / u.cm**3 * u.Mpc**4 / u.Msun**2).value
        p500 = 250.00 * f["fb"] * G * rhoc * M500 / r500
        if f.get("p500", "").lower() != "gas":
            p500 = p500 * f["mu"] / f["mue"]
        m = M500 / (f["mpiv"] * hr ** f.get("hm", 0.00))

        p500 = p500 * m ** v.get("ap", 0.00) * E ** v.get("ep", 0.00)
        p500 = p500 * (1.00 + z) ** v.get("zp", 0.00)
        alpha, beta, gamma = (
            x
            * m ** v.get(f"{k}m", 0.00)
            * E ** v.get(f"{k}e", 0.00)
            * (1.00 + z) ** v.get(f"{k}z", 0.00)
            for x, k in ((alpha, "a"), (beta, "b"), (gamma, "g"))
        )
        P0 = P0 * hr ** f.get("hp", 0.00)
        if f.get("norm", "centre").lower() == "r500":
            # P0 at R500: p(c500) = c500^-gamma (1 + c500^alpha)^((gamma - beta) / alpha)
            P0 = (
                P0
                * c500**gamma
                * (1.00 + c500**alpha) ** ((beta - gamma) / alpha)
            )
        return r500 / c500, P0 * p500, alpha, beta, gamma

    def _physical(self, M500, z, P0, c500, alpha, beta, gamma):
        """Return rs [deg], sigma_T / (m_e c^2) P0 P500 rs and the slopes."""
        rs, P, alpha, beta, gamma = self._scales(
            M500, z, P0, c500, alpha, beta, gamma
        )
        DA = z * jp.interp(z, self._cosmo_table["z"], self._cosmo_table["DAz"])
        sigma = (const.sigma_T / (const.m_e * const.c**2)).to(u.cm**2 / u.keV)
        y = sigma.value * u.Mpc.to(u.cm) * P * rs
        return jp.rad2deg(rs / DA), y, alpha, beta, gamma

    def _rebuild_profile(self):
        """Build the gNFW profile, then the Compton y of M500 and z on it."""
        super()._rebuild_profile()
        base = self.profile

        def _profile(r, M500, z, P0, c500, alpha, beta, gamma):
            rs, y, alpha, beta, gamma = self._physical(
                M500, z, P0, c500, alpha, beta, gamma
            )
            # y(r) = y rs J(r / rs); finite at gamma >= 1, a zero map
            J0 = getzero(alpha, beta, jp.where(gamma < 1.00, gamma, 0.50))
            return base(r, y * J0, rs, alpha, beta, gamma)

        self.profile = jax.jit(_profile)

    def _density(self, r, M500, z, P0, c500, alpha, beta, gamma):
        """Compton y per degree of line of sight; used by Disk and Ellipsoid."""
        rs, y, alpha, beta, gamma = self._physical(
            M500, z, P0, c500, alpha, beta, gamma
        )
        # gNFW._density is p(r / rs) 2^((beta - gamma) / alpha)
        amp = y / rs * 2.00 ** ((gamma - beta) / alpha)
        return gNFW._density(r, amp, rs, alpha, beta, gamma)
