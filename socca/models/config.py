"""Default configuration parameters for model profiles."""

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class Component:
    """Base configuration for model components."""

    positive: bool = False


@dataclass(frozen=True)
class Profile:
    """Default parameters for profile position and geometry."""

    xc: float = None
    yc: float = None
    theta: float = 0.00
    e: float = 0.00
    cbox: float = 0.00
    # radius (pixels) within which cusps (cbox 0) are added in Fourier space
    core: float = 2.00


@dataclass(frozen=True)
class Beta:
    """Default parameters for Beta profile."""

    rc: float = None
    Ic: float = None
    alpha: float = 2.00
    beta: float = 0.70 * 1.50 - 0.50


@dataclass(frozen=True)
class gNFW:
    """Default parameters for generalized NFW profile."""

    rc: float = None
    Ic: float = None
    alpha: float = 1.0510e00
    beta: float = 5.4905e00
    gamma: float = 3.0810e-01


# G17 P0 from A10's fb = 0.175 to the simulation's, and to P500 at H0 = 70.4
_G17 = 0.175 / (0.0456 / 0.272) * (70.0 / 70.4) ** (8 / 3)


@dataclass(frozen=True)
class SelfSimilar:
    """Default parameters for the self-similar gNFW profile."""

    family: str = "A10"
    flavor: str = "upp"
    M500: float = None
    z: float = None
    # lowest upper end of the E(z), D_A(z) tables
    zmax: float = 10.00
    # largest relative error of the tables (linear interpolation)
    ztol: float = 1.00e-08
    # per family: P500 = n_e kT500 = 250 fb (mu / mue) G rho_c(z) M500 / R500
    # (A10 eq. 5), without mu / mue for p500 "gas" (n_g kT500, Nagai et al.
    # 2007); m = M500 / (mpiv hr^hm Msun), hr = H0(model) / H0; P0
    # times hr^hp; norm "R500": P0 is the pressure at R500. Per flavor: P500
    # times m^ap E(z)^ep (1 + z)^zp, alpha, beta and gamma times m^xm E(z)^xe
    # (1 + z)^xz (x = a, b, g); missing exponents are 0. P0, c500, gamma,
    # alpha, beta: A10 eq. 12 and Table C.2, P13 Table 1, M14 Table 5, G17
    # Tables 2 and A1, G19 Table 3, M25 Table 2 (best fits), M23 Table 1, P21
    # Table 3, B17 Table 2, H21 Table 3, S23 and B12 Table 3 of S23
    families: ClassVar[dict] = {
        "A10": dict(
            reference="Arnaud et al. 2010, A&A 517, A92",
            mu=0.59,
            mue=1.14,
            fb=0.175,
            mpiv=3.00e14,
            hm=-1.00,
            hp=-1.50,  # eq. 12 for upp, assumed for cc and md
            H0=70.00,
            flavors={
                "upp": dict(
                    P0=8.403,
                    c500=1.177,
                    gamma=0.3081,
                    alpha=1.0510,
                    beta=5.4905,
                    ap=0.12,
                ),
                "cc": dict(
                    P0=3.249,
                    c500=1.128,
                    gamma=0.7736,
                    alpha=1.2223,
                    beta=5.4905,
                    ap=0.12,
                ),
                "md": dict(
                    P0=3.202,
                    c500=1.083,
                    gamma=0.3798,
                    alpha=1.4063,
                    beta=5.4905,
                    ap=0.12,
                ),
            },
        ),
        "P13": dict(
            reference="Planck Collaboration Int. V 2013, A&A 550, A131",
            mu=0.59,
            mue=1.14,
            fb=0.175,
            mpiv=3.00e14,
            hm=-1.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "upp": dict(
                    P0=6.41,
                    c500=1.81,
                    gamma=0.31,
                    alpha=1.33,
                    beta=4.13,
                    ap=0.12,
                ),
                "cc": dict(
                    P0=11.82,
                    c500=0.60,
                    gamma=0.31,
                    alpha=0.76,
                    beta=6.58,
                    ap=0.12,
                ),
                "ncc": dict(
                    P0=4.72,
                    c500=2.19,
                    gamma=0.31,
                    alpha=1.82,
                    beta=3.62,
                    ap=0.12,
                ),
            },
        ),
        # eq. 4-5: n_e kT over a gas P500 = n_g,500 kT500; their kT500 is
        # measured in 0.15-1 R500, here self-similar
        "M14": dict(
            reference="McDonald et al. 2014, ApJ 794, 67 (lz: z < 0.6, hz: z > 0.6)",
            mu=0.59,
            mue=1.14,
            fb=0.14,
            p500="gas",
            mpiv=3.00e14,
            hm=-1.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "upp-lz": dict(
                    P0=4.33,
                    c500=2.59,
                    gamma=0.26,
                    alpha=1.63,
                    beta=3.30,
                    ap=0.12,
                ),
                "cc-lz": dict(
                    P0=3.39,
                    c500=3.42,
                    gamma=0.62,
                    alpha=2.31,
                    beta=2.61,
                    ap=0.12,
                ),
                "ncc-lz": dict(
                    P0=5.10,
                    c500=0.88,
                    gamma=0.00,
                    alpha=1.23,
                    beta=7.58,
                    ap=0.12,
                ),
                "upp-hz": dict(
                    P0=3.47,
                    c500=2.59,
                    gamma=0.15,
                    alpha=2.27,
                    beta=3.48,
                    ap=0.12,
                ),
                "cc-hz": dict(
                    P0=3.70,
                    c500=2.80,
                    gamma=0.21,
                    alpha=2.30,
                    beta=3.34,
                    ap=0.12,
                ),
                "ncc-hz": dict(
                    P0=3.91,
                    c500=1.50,
                    gamma=0.05,
                    alpha=1.70,
                    beta=5.74,
                    ap=0.12,
                ),
            },
        ),
        # eq. 3-4: A10's 1.65e-3 P500 (fb 0.175) with no h, in a WMAP7
        # simulation; P0 rescaled to its fb and to P500 at H0 = 70.4 (_G17)
        "G17": dict(
            reference="Gupta et al. 2017, MNRAS 469, 3069",
            mu=0.59,
            mue=1.14,
            fb=0.0456 / 0.272,
            mpiv=3.00e14,
            hm=-1.00,
            hp=0.00,
            H0=70.40,
            norm="R500",
            flavors={
                # Table 2
                "mps": dict(
                    P0=0.1701 * _G17,
                    c500=1.21,
                    gamma=0.37,
                    alpha=1.23,
                    beta=5.06,
                    ap=0.0105,  # alpha_P
                    ep=-0.121,  # c_P
                ),
                # e-GNFW, Appendix A, Table A1
                "ext": dict(
                    P0=0.1716 * _G17,
                    c500=1.270,
                    gamma=0.502,
                    alpha=1.33,
                    beta=4.77,
                    ap=-0.051,  # alpha_P
                    ep=-0.321,  # c_P
                    gm=-0.050,  # gamma_1
                    ge=-0.71,  # gamma_2
                    bm=0.056,  # beta_1
                    be=0.254,  # beta_2
                ),
            },
        ),
        # X-COP: P500 eq. 9, 3.426e-3 (M500 / 1e15 h70^-1)^2/3 E^8/3
        # (fb 0.16, mu 0.6, mue 1.14); hydrostatic masses, z < 0.1
        "G19": dict(
            reference="Ghirardini et al. 2019, A&A 621, A41 (X-COP)",
            mu=0.60,
            mue=1.14,
            fb=0.16,
            mpiv=1.00e15,
            hm=-1.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "all": dict(
                    P0=5.68, c500=1.49, gamma=0.43, alpha=1.33, beta=4.40
                ),
                "cc": dict(
                    P0=6.03, c500=1.68, gamma=0.51, alpha=1.33, beta=4.37
                ),
                "ncc": dict(
                    P0=7.96, c500=1.79, gamma=0.29, alpha=1.33, beta=4.05
                ),
            },
        ),
        # CHEX-MATE: P500 eq. 3, A10's with (M500 / 3e14 Msun)^delta,
        # ap = delta - 2/3; best fits (in brackets), not the means
        "M25": dict(
            reference="Munoz-Echeverria et al. 2025, A&A 704, A302 (CHEX-MATE)",
            mu=0.59,
            mue=1.14,
            fb=0.175,
            mpiv=3.00e14,
            hm=0.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "ss": dict(
                    P0=11.40, c500=1.69, gamma=0.31, alpha=0.94, beta=4.54
                ),
                "a10": dict(
                    P0=25.63,
                    c500=1.21,
                    gamma=0.04,
                    alpha=0.76,
                    beta=5.46,
                    ap=0.12,
                ),
                "free": dict(
                    P0=5.55,
                    c500=1.68,
                    gamma=0.38,
                    alpha=1.07,
                    beta=4.47,
                    ap=0.85 - 2 / 3,
                ),
            },
        ),
        # SPT + Planck stacks: eq. 2 writes P500 = (mu / mue) 1.65e-3
        # (0.52 A10); their profiles, as P13's at R500 (p(1) 0.20 vs
        # 0.19), take A10's; M < 3.6e14 (beta = 83) left out
        "M23": dict(
            reference="Melin & Pratt 2023, A&A 678, A197 (lz: z < 0.6, hz: z > 0.6, hm: M500 > 3.6e14)",
            mu=0.59,
            mue=1.14,
            fb=0.175,
            mpiv=3.00e14,
            hm=-1.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "all": dict(
                    P0=10**0.23,
                    c500=0.61,
                    gamma=0.71,
                    alpha=1.05,
                    beta=6.32,
                    ap=0.12,
                ),
                "lz": dict(
                    P0=10**0.59,
                    c500=1.07,
                    gamma=0.55,
                    alpha=1.05,
                    beta=4.90,
                    ap=0.12,
                ),
                "hz": dict(
                    P0=10**1.11,
                    c500=1.46,
                    gamma=0.19,
                    alpha=1.05,
                    beta=5.06,
                    ap=0.12,
                ),
                "hm": dict(
                    P0=10**0.45,
                    c500=0.82,
                    gamma=0.62,
                    alpha=1.05,
                    beta=5.55,
                    ap=0.12,
                ),
            },
        ),
        # PACT (Planck + ACT): P500 f(M) as P13; set P7
        "P21": dict(
            reference="Pointecouteau et al. 2021, A&A 651, A73 (PACT)",
            mu=0.59,
            mue=1.14,
            fb=0.175,
            mpiv=3.00e14,
            hm=-1.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "upp": dict(
                    P0=3.36,
                    c500=1.18,
                    gamma=0.31,
                    alpha=1.08,
                    beta=4.30,
                    ap=0.12,
                ),
            },
        ),
        # Planck + X-ray stacks: fit to P / P500 (eq. 6), without f(M)
        "B17": dict(
            reference="Bourdin et al. 2017, ApJ 843, 72 (lz: z < 0.5, hz: z > 0.5)",
            mu=0.59,
            mue=1.14,
            fb=0.175,
            mpiv=3.00e14,
            hm=-1.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "lz": dict(
                    P0=5.25, c500=1.18, gamma=0.31, alpha=1.27, beta=5.41
                ),
                "hz": dict(
                    P0=6.23, c500=1.11, gamma=0.31, alpha=1.12, beta=5.36
                ),
            },
        ),
        # REXCESS with hydrostatic masses debiased on TNG (eq. 22, no
        # f(M)): for true M500
        "H21": dict(
            reference="He et al. 2021, ApJ 908, 91 (masses debiased on TNG)",
            mu=0.59,
            mue=1.14,
            fb=0.175,
            mpiv=3.00e14,
            hm=-1.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "pm": dict(
                    P0=5.048,
                    c500=1.217,
                    gamma=0.433,
                    alpha=1.192,
                    beta=5.490,
                ),
            },
        ),
        # P500 eq. 1, 3.68e-3 (M500 / 1e15 Msun)^2/3 E^8/3 (A10's);
        # log10 A = log10 A0 + a_m log10(M500 / 1e15) + a_z log10(1 + z)
        # for P0, alpha, beta (eq. 5), c500 = 1.4 and gamma = 0.3 fixed;
        # 0.05 < z < 0.6, 4e14 < M500 < 3e15
        "S23": dict(
            reference="Sayers et al. 2023, ApJ 944, 221",
            mu=0.59,
            mue=1.14,
            fb=0.175,
            mpiv=1.00e15,
            hm=-1.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "obs": dict(
                    P0=10**0.74,
                    c500=1.4,
                    gamma=0.3,
                    alpha=10**0.12,
                    beta=10**0.74,
                    ap=-0.27,
                    zp=2.10,
                    am=0.12,
                    az=-0.41,
                    bm=0.15,
                    bz=0.02,
                ),
            },
        ),
        # B12 "AGN feedback, Delta = 500" (their Table 1 and eq. 10),
        # refit by S23 in its form (S23 Table 3)
        "B12": dict(
            reference="Battaglia et al. 2012, ApJ 758, 75 (refit by Sayers et al. 2023)",
            mu=0.59,
            mue=1.14,
            fb=0.175,
            mpiv=1.00e15,
            hm=-1.00,
            hp=0.00,
            H0=70.00,
            flavors={
                "agn": dict(
                    P0=10**1.16,
                    c500=1.4,
                    gamma=0.3,
                    alpha=10**-0.05,
                    beta=10**0.73,
                    ap=0.27,
                    zp=-1.50,
                    am=-0.05,
                    az=0.50,
                    bm=0.08,
                    bz=0.25,
                ),
            },
        ),
    }


@dataclass(frozen=True)
class Power:
    """Default parameters for Power law profile."""

    rc: float = None
    Ic: float = None
    alpha: float = 2.00


@dataclass(frozen=True)
class Sersic:
    """Default parameters for Sersic profile."""

    re: float = None
    Ie: float = None
    ns: float = 0.50


@dataclass(frozen=True)
class Gaussian:
    """Default parameters for Gaussian profile."""

    rs: float = None
    Is: float = None


@dataclass(frozen=True)
class Exponential:
    """Default parameters for Exponential profile."""

    rs: float = None
    Is: float = None


@dataclass(frozen=True)
class PolyExponential:
    """Default parameters for Polynomial Exponential profile."""

    ck: float = 0.00
    rc: float = 1.00 / 3.60e03


@dataclass(frozen=True)
class PolyExpoRefact:
    """Default parameters for refactored Polynomial Exponential profile."""

    I1: float = 0.00
    I2: float = 0.00
    I3: float = 0.00
    I4: float = 0.00
    rc: float = 1.00 / 3.60e03


@dataclass(frozen=True)
class ModExponential:
    """Default parameters for Modified Exponential profile."""

    rm: float = None
    alpha: float = None


@dataclass(frozen=True)
class Point:
    """Default parameters for Point source profile."""

    xc: float = None
    yc: float = None
    Ic: float = None


@dataclass(frozen=True)
class TopHat:
    """Default parameters for top-hat profile."""

    rc: float = None
    Ic: float = None


@dataclass(frozen=True)
class Background:
    """Default parameters for polynomial Background model."""

    positive: bool = False
    rs: float = 1.00 / 60.00 / 60.00
    a0: float = None
    a1x: float = 0.00
    a1y: float = 0.00
    a2xx: float = 0.00
    a2xy: float = 0.00
    a2yy: float = 0.00
    a3xxx: float = 0.00
    a3xxy: float = 0.00
    a3xyy: float = 0.00
    a3yyy: float = 0.00


@dataclass(frozen=True)
class Height:
    """Default parameters for line-of-sight Height integration."""

    inc: float = 0.00
    losdepth: float = 10.00 / 60.00 / 60.00
    losbins: int = 200


@dataclass(frozen=True)
class HyperSecantHeight:
    """Default parameters for Hyperbolic Secant height profile."""

    zs: float = None
    alpha: float = 2.00


@dataclass(frozen=True)
class ExponentialHeight:
    """Default parameters for Exponential height profile."""

    zs: float = None


@dataclass(frozen=True)
class Bridge:
    """Default parameters for Bridge model."""

    xc: float = None
    yc: float = None
    rs: float = None
    Is: float = None
    theta: float = 0.00
    e: float = 0.50


@dataclass(frozen=True)
class MesaBridge:
    """Default parameters for Mesa Bridge model."""

    r_alpha: float = 8.00
    r_beta: float = 1.00
    z_alpha: float = 8.00


@dataclass(frozen=True)
class Truncation:
    """Default parameters for truncation profiles."""

    rt: float = None
    wt: float = 1.00e-02


@dataclass(frozen=True)
class Ellipsoid:
    """Default parameters for Ellipsoid's position and geometry.

    Covers position, orientation, inclination, rotation, and
    line-of-sight integration.
    """

    xc: float = None
    yc: float = None
    theta: float = 0.00
    e: float = 0.00
    eratio: float = 1.00
    inc: float = 0.00
    rot: float = 0.00
    losdepth: float = float("inf")
    losbins: int = 128
