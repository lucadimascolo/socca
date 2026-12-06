"""The cosmology socca works in: one default, set per model.

`DEFAULT` is a flat LambdaCDM with H0 = 70, Om0 = 0.3 and the CMB
temperature of Fixsen (2009); `Model.set_cosmology` replaces it by any
astropy cosmology or the name of a built-in one ("Planck18").
"""

from astropy import cosmology

__all__ = ["DEFAULT", "get"]

DEFAULT = cosmology.FlatLambdaCDM(H0=70.00, Om0=0.30, Tcmb0=2.7255)


def get(cosmo):
    """Return an astropy cosmology: itself, a built-in name or None (DEFAULT)."""
    if cosmo is None:
        return DEFAULT
    if isinstance(cosmo, str):
        if cosmo not in cosmology.available:
            raise ValueError(
                f"Unknown cosmology {cosmo!r}; astropy has {cosmology.available}."
            )
        return getattr(cosmology, cosmo)
    return cosmo
