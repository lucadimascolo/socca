# Migration notes

Some model conventions changed in **``socca``** 2.0. Models and fits saved with 1.4.0 or earlier cannot be loaded by this version: re-run the fit, or load them with 1.4.0 (`pip install socca==1.4.0`). To reuse parameter values from an earlier fit, convert them as below.

## Installation

- **``socca``** requires Python 3.10 or later, and JAX 0.5.0 or later.
- The `cuda` extra was removed: `pip install socca[cuda]` installs no GPU support. Install the JAX wheel matching your CUDA version instead, as described in the GPU section of the [installation page](./installation.md).

## `Disk`: radial amplitude

The vertical profiles are now normalized to unit integral along $z$, so that a face-on disk projects exactly onto its radial profile and the radial amplitude (e.g. `Is` of an `Exponential`) is the face-on surface brightness. Before, the vertical profiles had unit peak, so the radial amplitude was a 3D emissivity, degenerate with the scale height.

To convert an amplitude from an earlier fit, multiply it by the integral of the old vertical profile, with $z_s$ in degrees:

| Vertical profile | Factor |
| --- | --- |
| `HyperSecantHeight` ($\alpha = 2$, default) | $2 z_s$ |
| `HyperSecantHeight` (any $\alpha$) | $z_s\,B(\alpha/2, 1/2)$ |
| `ExponentialHeight` | $2 z_s$ |

## `Ellipsoid`: rotation

With $\mathrm{rot} = 0$, the major axis of an `Ellipsoid` now lies along the line of nodes, so $\theta$ is also its position angle, as for the other profiles. Before, it was perpendicular to it. To convert a rotation from an earlier fit, subtract $\pi/2$ from it: the maps agree exactly.

## `Ellipsoid`: amplitude

The density of an `Ellipsoid` is now its radial profile divided by $2\,(1 - e_{\mathrm{ratio}}\,e)\,r_s$, twice its shortest semi-axis at the scale radius $r_s$ of the profile (e.g. `re` for `Sersic`, `rs` for `Exponential`), in the same way a `Disk` divides its radial profile by the thickness of its vertical profile. The amplitude (e.g. `Ie`) is thus a surface brightness: seen face-on, an `Exponential` or `TopHat` ellipsoid has exactly that central surface brightness, and other profiles a value of the same order. Before, the radial profile was the density itself. A `CustomProfile`, having no scale radius, is still used as the density.

To convert an amplitude from an earlier fit, multiply it by $2\,(1 - e_{\mathrm{ratio}}\,e)\,r_s$, with $r_s$ in degrees.

## `gNFW` in `Disk` and `Ellipsoid`

Inside a `Disk` or an `Ellipsoid`, a `gNFW` profile now contributes its 3D density, normalized to `Ic` at $r = r_c$, instead of its projection. Fits of these models with an earlier version have no exact conversion.

## `gNFW` projection

The projection is now computed with a fixed Gauss-Legendre rule and interpolated with cubic Hermite in log-log on a grid adapted to the slopes, instead of adaptive quadrature and linear interpolation: maps change by up to about $10^{-2}$ of $I_c$ (the error of the earlier projection). Adaptive quadrature is still available with `quadrature="adaptive"`, where `eps` is now a relative tolerance only, and `rz` now only sets the ends and the size of a log-spaced grid. A $\gamma \geq 1$ gives a zero map instead of invalid values.

## `Ellipsoid`: line-of-sight integration

`losdepth` now defaults to infinity and, if finite, caps the ellipsoidal radius $m$ rather than the line-of-sight coordinate $|z|$. `losbins` is now the number of quadrature nodes (default 128, was 200 trapezoid bins). Scripts that set a finite `losdepth` as a half-depth along the line of sight are not caught: remove it, or set it to the radius beyond which the density is negligible.

## Component ids and ties

A component's id is now its position in the model (`comp_00`, `comp_01`, ...), or the `name=` given to it, instead of a global counter of created components. Model keys, `fit.labels` and the argument names of lambda ties follow these ids, so they can differ from those of earlier versions.

Lambda ties are deprecated: use `socca.priors.function(func, (component, "name"), ...)`, which does not depend on argument names. Function and lambda ties now take and return parameters in their declared units (see `set_units`), while `boundto` copies the physical value. The string form of `boundto` was removed.

## Units and periods

Units declared with `set_units` on a sub-profile of a `Disk`, `Ellipsoid` or `Bridge`, or on a wrapper with a dotted name (e.g. `disk.set_units(**{"radial.re": "arcsec"})`), are now applied; before, they were ignored. A standalone `getmap()` also honours declared units.

Periods follow declared units (180 for an angle declared in degrees), and samplers treat a prior as periodic only when it spans a whole number of periods. The span warning is issued when the component is added to a model.

## Priors

`LogPowerLaw` was removed: use `powerlaw(alpha, low, high)`. `uniform()` refuses infinite limits.

## Truncations

Truncations of the sub-profiles of a `Disk`, `Ellipsoid` or `Bridge` are now applied; before, they were ignored. A truncation's `rt` and `wt` must be strictly positive and finite: to disable a truncation, set the profile's `truncation` to `None`.

## `Bridge`

The sub-profiles are now evaluated on absolute distances from the bridge axes, so Bridges with `Exponential`-family, `gNFW`, `Power` or `Sersic` sub-profiles, which could give invalid values before, and Bridges with truncated sub-profiles give different maps. The scale radius and amplitude of the sub-profiles are set by the Bridge from `rs`, `e` and `Is`, and setting them raises an error.

## Other changes

- `config.gNFW` no longer has `alpha`, `beta` and `gamma`: the default slopes of a `gNFW` are those of its `family` and `flavor` (A10 `upp` by default, the same values as before).
- `ncores` raises a `ValueError` under MPI, where it was ignored; `ncores=1` runs in the main process instead of a one-worker pool.
- `nautilus` warns when it stops at `n_like_max` or `timeout` before converging.
- `pinits='random'` in the optimizer draws from `seed` instead of NumPy's global random state.
- The bundled gNFW emulator is retrained (on the fixed quadrature, about 25 times more accurate) and stored as plain weights (`gnfw.npz`) that load without `flax`; custom checkpoints of the old emulator (7 inputs) no longer load.
- `Sersic`, `Exponential`, `gNFW` and `SelfSimilar` with `cbox` fixed at 0, on an image with a PSF, add the excess of their centre over its value 2 pixels out in Fourier space, instead of sampling it: maps of cuspy profiles change near the centre, by up to tens of % of the peak at subgrid 1. After a fit, a warning says if the model changes by more than $\chi^2 = 1$ with one more sub-pixel. The raw maps (`getmap(convolve=False)`, `getmodel(what="raw")`) sample the centre, without the core term.
- `getmodel(usebest=False)` (and `plot.comparison(usebest=False)`) takes the median of the models of `nsamples=100` posterior draws, not of every sample.
- A `Disk` drops the `e` and `cbox` of its radial profile, which it never used. Its `losdepth` must be finite, and `losbins` must be an integer of at least 2.
- `Disk.getgrid` takes the line-of-sight nodes `z` instead of `losdepth` and `losbins`, and `Ellipsoid.getgrid` returns the line-of-sight geometry `(rmin, a)`.
- A profile belongs to one component: wrapping it twice, wrapping a profile that is already in a model, or adding a wrapped profile to a model raises an error. Use `copy.copy` of the profile instead (a deep copy keeps the component id).
- A fitter raises an error if its model changed after the fitter was created: create a new fitter instead.
- Parameter values and prior bounds given as astropy Quantities raise an error: give numbers in the parameter's declared unit (see `set_units`).
- A keyword that is not an option of a component (e.g. a misspelt one) raises an error when the component is created, instead of being ignored.
