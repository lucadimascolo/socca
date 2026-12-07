# Available model components

A quick list of all available model components can be obtained by calling the `zoo()` function:

```python
>>> from socca.models import zoo
>>> zoo()

Radial models
=============
Beta
gNFW
SelfSimilar
Power
TopHat
Sersic
Gaussian
Exponential
PolyExponential
PolyExpoRefact
ModExponential

Filaments
============
SimpleBridge
MesaBridge

Disk-like model
===============
Disk

Ellipsoid-like model
====================
Ellipsoid

Other models
============
Point
Background
```

## Radial profiles
A major class of model components implemented in **``socca``** are those based on radial profiles. These are two-dimensional surface brightness distributions that are axially symmetric around a centroid position, and whose radial dependence is described by a specific functional form. The radial profiles can be further generalized to account for projected ellipticity, boxiness, and position angle, allowing for a more flexible description of the source morphology.

Each radial profile component inherits from the abstract base class `Profile`, which defines the common interface and geometric parameters shared by all radial profiles. These include the centroid coordinates (`xc`, `yc`), position angle (`theta`, measured east from north), projected ellipticity (`e`, i.e. 1 - axis ratio), and boxiness (`cbox`).

```python
>>> from socca.models import Profile
>>> comp = Profile()
>>> comp.parameters()

Profile
=======
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
```

These geometric parameters are used internally to build a generalized radial distance grid that accounts for ellipticity, position angle, and boxiness. For each pixel in the image, the distance from the centroid is computed as:

$$
r = \left( |x'|^{2+c} + \left|\frac{y'}{1-e}\right|^{2+c} \right)^{\frac{1}{2+c}},
$$

where $(x', y')$ are the rotated coordinates:

$$
\begin{bmatrix}
x' \\
y'
\end{bmatrix}
=
\begin{bmatrix}
-\sin(\theta) & -\cos(\theta) \\
\hspace{10pt}\cos(\theta) & -\sin(\theta)
\end{bmatrix}
\begin{bmatrix}
\xi \\
\eta
\end{bmatrix}
$$

Here $(\xi, \eta)$ are the east and north offsets of each pixel from the centroid $(x_c, y_c)$ on the plane tangent to the sky at the centroid. They are derived from the tangent-plane coordinates of the image, so they remain valid near the poles and across right ascension 0/360, and are exact at the centroid. The boxiness parameter $c$ allows for deviations from pure elliptical isophotes, with $c=0$ corresponding to perfect ellipses, while $c > 0$ produces boxy shapes and $c < 0$ yields disky isophotes (but $c > -1$ to ensure physical validity). 

```{caution}
`Profile` is an abstract base class and does not provide an implementation of any specific radial profile. All the radial profile components, however inherit from this base class and therefore share the same set of geometric parameters listed above.
```

### Available models
Below is a list of all the radial profile components currently implemented in **``socca``**.

#### Beta
The `Beta` class implements a generalized version of the $\beta$ model ([Cavaliere &  Fusco-Femiano 1976](https://ui.adsabs.harvard.edu/abs/1976A%26A....49..137C/abstract)) commonly used to describe the projected surface brightness profile of galaxy clusters under the assumption of an isothermal intracluster medium. The functional form of the profile is given by:

$$
I(r) = I_c \left[1 + \left(\frac{r}{r_c}\right)^{\alpha}\right]^{-\beta}
$$

The parameter $\alpha$ controls the radial exponent, with $\alpha = 2$ corresponding to the standard $\beta$ model.

```python
>>> from socca.models import Beta
>>> comp = Beta()
>>> comp.parameters()

Beta
====
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rc    [deg] : None       | Core radius
alpha    [] : 2.0000E+00 | Radial exponent
beta     [] : 5.5000E-01 | Slope parameter
Ic  [image] : None       | Central surface brightness
```

#### gNFW
The `gNFW` class implements the generalized Navarro-Frenk-White (gNFW) profile ([Nagai et al. 2007](https://ui.adsabs.harvard.edu/abs/2007ApJ...668....1N/abstract), [Mroczkowski et al. 2009](https://ui.adsabs.harvard.edu/abs/2009ApJ...694.1034M/abstract)) commonly used to describe the pressure profile of the intracluster medium in galaxy clusters. The projected two-dimensional profile is obtained by integrating the three-dimensional gNFW profile along the line of sight. In **``socca``**, this is implemented as follows:

$$
I(r) = I_c \,\frac{\xi(r)}{\xi(0)},
$$

where $\xi(r)$ is the Abel projection of the three-dimensional gNFW density profile along the line of sight,

$$
\xi(r) = \int_{r/r_c}^{+\infty} x^{-\gamma}\!\left(1+x^{\alpha}\right)^{\frac{\gamma - \beta}{\alpha}} \frac{x}{\sqrt{x^2 - (r/r_c)^2}} \,\mathrm{d}x,
$$

and $x = r/r_c$ is a dimensionless integration variable. The parameters $\alpha$, $\beta$, and $\gamma$ control the intermediate, outer, and inner slopes of the profile, respectively. The normalization is chosen such that $I(0) = I_c$, i.e. $I_c$ is the central surface brightness in units of the input data.

The integral is computed numerically with a fixed Gauss-Legendre rule in $u$, with $x = (r/r_c)\cosh u$, over the range of $u$ that holds the integral, accurate to about $10^{-10}$ and with gradients with respect to every parameter. To improve computational efficiency, the profile is evaluated over a logarithmically spaced grid of dimensionless radii, widened to where the profile follows its inner and outer power laws, and then interpolated (cubic Hermite in $\ln \xi$ against $\ln x$, to about $10^{-6}$) onto the two-dimensional coordinate grid on the fly during model evaluation. Values of $\gamma \geq 1$, where $I_c$ would be infinite, give a zero map. 

```python
>>> from socca.models import gNFW
>>> comp = gNFW()
>>> comp.parameters()

gNFW
====
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rc    [deg] : None       | Scale radius
alpha    [] : 1.0510E+00 | Intermediate slope
beta     [] : 5.4905E+00 | Outer slope
gamma    [] : 3.0810E-01 | Inner slope
Ic  [image] : None       | Characteristic surface brightness
```

The projection is computed by numerical integration, with `quadrature="fixed"` (default, a Gauss-Legendre rule accurate to about $10^{-10}$) or `quadrature="adaptive"` (adaptive Gauss-Kronrod quadrature to the relative tolerance `eps`, default $10^{-8}$, about 10 times slower), or with a pre-trained emulator (`emulator=True`, or the path of custom weights, `.npz`, or of a training checkpoint, which needs the `flax` version that saved it), which takes precedence over `quadrature`. The bundled emulator needs no extra package. It is accurate to about $3\times10^{-4}$ of `Ic`, and 0.5% in its gradients, for realistic slopes ($0.7 \le \alpha \le 2.5$, $3 \le \beta \le 6$, $0 \le \gamma \le 0.8$); at large $\alpha$ with $\beta$ near 2, and along $\gamma = -5$, its errors grow to about $10^{-2}$ of `Ic` and 10% in the gradients, and below $10^{-3}$ of the peak it is accurate to a few percent only. A warning is raised when a slope, or its prior, leaves the training domain ($0.05 \le \alpha \le 10$, $2 \le \beta \le 10$, $-5 \le \gamma \le 0.999$).

The default slopes are those of a published pressure profile, chosen with `family` and `flavor` (by default `"A10"` and `"upp"`, the universal profile of [Arnaud et al. 2010](https://ui.adsabs.harvard.edu/abs/2010A%26A...517A..92A/abstract)); `gNFW.families()` lists them (see `SelfSimilar` below), and slopes given explicitly override them. Flavors whose slopes scale with mass and redshift raise an error unless every scaled slope is given: use `SelfSimilar` for them.

```python
>>> comp = gNFW(family="P13", flavor="cc")   # alpha, beta, gamma = 0.76, 6.58, 0.31
```

The numerical settings `quadrature`, `eps`, `rz` (grid of dimensionless radii: its first and last values and its size), `interpolate` (whether to use that grid) and `emulator` (`True`, a checkpoint path, or `None`/`False`) can also be changed after construction, which recompiles the profile; `rz` is stored read-only, so assign a new grid rather than editing it in place. Inside a `Disk` or an `Ellipsoid`, a `gNFW` contributes its 3D density instead, and none of these settings is used.

#### SelfSimilar
The `SelfSimilar` class is a `gNFW` pressure profile set by the mass $M_{500}$ (in $M_\odot$) and the redshift $z$ of a galaxy cluster, as in [Arnaud et al. (2010)](https://ui.adsabs.harvard.edu/abs/2010A%26A...517A..92A/abstract):

$$
P(r) = P_0\,P_{500}(M_{500}, z)\;p\!\left(\frac{c_{500}\,r}{R_{500}}\right),
$$

with $p$ the gNFW shape and $P_{500}$ the self-similar pressure at $R_{500}$. The map is the Compton $y$, $\sigma_T/(m_e c^2)$ times the pressure integrated along the line of sight, so the image must be in units of $y$. The scale radius $r_s = R_{500}/c_{500}$ is converted to an angle with the angular-diameter distance at $z$, in the cosmology of the model (see `Model.set_cosmology`; by default a flat $\Lambda$CDM with $H_0 = 70$ and $\Omega_m = 0.3$). `rc` and `Ic` are replaced by `M500`, `z`, `P0` and `c500`:

```python
>>> from socca.models import SelfSimilar
>>> comp = SelfSimilar(family="A10", flavor="upp")
>>> comp.parameters()

SelfSimilar
===========
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
M500 [Msun] : None       | Mass within R500
z        [] : None       | Redshift
P0       [] : 8.4030E+00 | Pressure normalisation, in units of P500
c500     [] : 1.1770E+00 | Concentration, R500 / rs
alpha    [] : 1.0510E+00 | Intermediate slope
beta     [] : 5.4905E+00 | Outer slope
gamma    [] : 3.0810E-01 | Inner slope
```

`family` and `flavor` select a published profile, which sets the defaults of `P0`, `c500` and the slopes, and the scaling of $P_{500}$ (and, for some flavors, of the slopes) with $M_{500}$ and $z$. `SelfSimilar.families()` (the same as `gNFW.families()`) lists them with their references; they are defined in `socca.models.config.SelfSimilar`. All parameters can be fitted, and `set_units` takes masses in other units (e.g. `comp.set_units(M500="1e14 Msun")`). Inside an `Ellipsoid`, a `SelfSimilar` contributes its 3D pressure, so that a triaxial cluster gives its Compton $y$.


#### Power
The `Power` class implements a simple power-law surface brightness profile. The functional form of the profile is given by:

$$
I(r) = I_c \left(\frac{r}{r_c}\right)^{-\alpha}
$$

where $I_c$ is the characteristic surface brightness at the scale radius $r_c$, and $\alpha$ is the power-law slope. For positive $\alpha$ values, the profile decreases with radius.

```python
>>> from socca.models import Power
>>> comp = Power()
>>> comp.parameters()

Power
=====
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rc    [deg] : None       | Scale radius
alpha    [] : 2.0000E+00 | Power law slope
Ic  [image] : None       | Characteristic surface brightness
```

#### TopHat
The `TopHat` class implements a uniform (boxcar) surface brightness profile within a cutoff radius. The functional form of the profile is given by:

$$
I(r) = \begin{cases}
1 & \text{if } |r| < r_c \\
0 & \text{otherwise}
\end{cases}
$$

This profile is useful for modeling flat-topped emission regions or as a simple masking function. Note that unlike other radial profiles, the `TopHat` does not have an amplitude parameter — it simply returns unity within the cutoff radius.

```python
>>> from socca.models import TopHat
>>> comp = TopHat()
>>> comp.parameters()

TopHat
======
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rc    [deg] : None       | Cutoff distance
Ic  [image] : None       | Surface brightness
```

```{note}
The `TopHat` profile has a sharp edge at `rc`. Inside an `Ellipsoid` it is projected exactly, without the interpolated table used for other profiles.
```

(sersic)=
#### Sersic
The `Sersic` class implements the Sérsic profile ([Sérsic 1963](https://ui.adsabs.harvard.edu/abs/1963BAAA....6...41S)), a widely used empirical model for describing the surface brightness distribution of galaxies and other extended sources. The functional form of the profile is given by:

$$
I(r) = I_e \exp\left\{-b_n \left[ \left( \frac{r}{r_e} \right)^{1/n} - 1 \right]\right\},
$$

where $r_e$ is the effective radius enclosing half of the total flux, $I_e$ is the surface brightness at $r_e$, and $n$ is the Sérsic index controlling the concentration of the profile. The constant $b_n$ is defined such that $\Gamma(2n) = 2\gamma(2n, b_n)$, where $\Gamma$ and $\gamma$ are the complete and incomplete Gamma functions, respectively. **``socca``** solves for $b_n$ exactly at each evaluation, for $n \in [0.25, 10]$.

The Sérsic profile encompasses several commonly used models as special cases, including the Gaussian ($n=0.5$), the exponential ($n = 1$), and the de Vaucouleurs ($n = 4$) profiles.

```python
>>> from socca.models import Sersic
>>> comp = Sersic()
>>> comp.parameters()

Sersic
======
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
re    [deg] : None       | Effective radius
Ie  [image] : None       | Surface brightness at re
ns       [] : 5.0000E-01 | Sersic index
```

#### Gaussian
The `Gaussian` class implements a Gaussian surface brightness profile. The functional form of the profile is given by:

$$
I(r) = I_s \exp\left\{-\frac{1}{2}\left(\frac{r}{r_s}\right)^2\right\},
$$

where $I_s$ is the central surface brightness and $r_s$ is the scale radius (standard deviation of the Gaussian). The Gaussian profile is equivalent to a Sérsic profile with Sérsic index $n = 0.5$. The half-width at half-maximum (HWHM) is approximately $1.177 \, r_s$. Still, it is provided as a separate component for computational convenience and efficiency.

```python
>>> from socca.models import Gaussian
>>> comp = Gaussian()
>>> comp.parameters()

Gaussian
========
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rs    [deg] : None       | Scale radius
Is  [image] : None       | Central surface brightness
```

#### Exponential
The `Exponential` class implements a simple exponential surface brightness profile, commonly used to describe galactic disks and other extended systems with smoothly declining radial profiles:

$$
I(r) = I_s \exp\left(-\frac{r}{r_s}\right),
$$

where $I_s$ is the central surface brightness and $r_s$ is the exponential scale radius. The exponential profile is equivalent to a Sérsic profile with Sérsic index $n = 1$, $I_e=I_s \exp\left({-b_{1}}\right)$, and $r_e = b_{1} r_s$, where $b_{1} \approx 1.67835$. As for `Gaussian`, this is implemented as a separate component for convenience.

```python
>>> from socca.models import Exponential
>>> comp = Exponential()
>>> comp.parameters()

Exponential
===========
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rs    [deg] : None       | Scale radius
Is  [image] : None       | Central surface brightness
```

(polyexponential)=
#### PolyExponential
The `PolyExponential` class implements a generalized exponential surface brightness profile in which the radial decay is modulated by a polynomial function of radius. This profile was introduced by [Mancera Piña et al. (2024)](https://ui.adsabs.harvard.edu/abs/2024A%26A...689A.344M). The functional form of this model is given by:

$$
I(r) = I_s \left[ 1
+ \sum_{k=1}^{4} c_k \left(\frac{r}{r_c}\right)^k
\right] \exp\!\left(-\frac{r}{r_s}\right).
$$

where $I_s$ is the central surface brightness, $r_s$ is a characteristic scale radius, and the coefficients $\{c_k\}$ define the polynomial modulation of the exponential decay. This parameterization allows for flexible deviations from a pure exponential profile while preserving a smooth radial behavior.

```python
>>> from socca.models import PolyExponential
>>> comp = PolyExponential()
>>> comp.parameters()

PolyExponential
===============
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rs    [deg] : None       | Scale radius
Is  [image] : None       | Central surface brightness
rc    [deg] : 2.7778E-04 | Reference radius for polynomial terms
c1       [] : 0.0000E+00 | Polynomial coefficient 1
c2       [] : 0.0000E+00 | Polynomial coefficient 2
c3       [] : 0.0000E+00 | Polynomial coefficient 3
c4       [] : 0.0000E+00 | Polynomial coefficient 4
```

(polyexporefact)=
#### PolyExpoRefact
The `PolyExpoRefact` class provides a refactored polynomial–exponential profile that is mathematically equivalent to `PolyExponential` but expressed in a form that improves parameter interpretability and reduces the degeneracies among the different polynomial terms:

$$
I(r) = \left[I_s+\sum_{k=1}^{4} I_k \left(\frac{r}{r_c}\right)^k\right] \exp\!\left(-\frac{r}{r_s}\right),
$$

```python
>>> from socca.models import PolyExpoRefact
>>> comp = PolyExpoRefact()
>>> comp.parameters()

PolyExpoRefact
==============
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rs    [deg] : None       | Scale radius
Is  [image] : None       | Central surface brightness
rc    [deg] : 2.7778E-04 | Reference radius for polynomial terms
I1  [image] : 0.0000E+00 | Polynomial intensity coefficient 1
I2  [image] : 0.0000E+00 | Polynomial intensity coefficient 2
I3  [image] : 0.0000E+00 | Polynomial intensity coefficient 3
I4  [image] : 0.0000E+00 | Polynomial intensity coefficient 4
```

#### ModExponential
The `ModExponential` class implements a modified exponential surface brightness profile in which the exponential term is altered by a power-law modification at large radii. The functional form of this model is given by:

$$
I(r) = I_s \exp\!\left(-\frac{r}{r_s}\right) \left(1 + \frac{r}{r_m}\right)^{\alpha}.
$$

```python
>>> from socca.models import ModExponential
>>> comp = ModExponential()
>>> comp.parameters()

ModExponential
==============
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rs    [deg] : None       | Scale radius
Is  [image] : None       | Central surface brightness
rm    [deg] : None       | Modification radius
alpha    [] : None       | Modification exponent
```

### Truncation

Any radial profile can be multiplied by a smooth truncation function that suppresses emission beyond a characteristic radius $r_t$. This is controlled by attaching a `Truncation` object to a profile via its `truncation` attribute. When set, two additional parameters are automatically registered on the profile: the truncation radius `rt` and the truncation width `wt`.

**``socca``** provides two built-in truncation functions, both housed in `socca.models.radial.truncation`:

#### Exponential truncation
The `Exponential` model applies a one-sided exponential roll-off:

$$
T(r) = \frac{1 - e^{(r-r_t)/w_t}}{1 - e^{-r_t/w_t}},
$$

clipped to zero for $r > r_t$. The denominator ensures $T(0) = 1$.

#### Hyperbolic-tangent truncation
`HyperTangent` uses a $\tanh$ roll-off:

$$
T(r) = \frac{1 - \tanh\!\left((r - r_t)/w_t\right)}{1 - \tanh\!\left(-r_t/w_t\right)}.
$$

Unlike the exponential variant the weight never reaches exactly zero, but decays rapidly for $r \gg r_t$.

In both cases the final surface brightness is $I(r) \times T(r)$. The parameter $w_t$ controls the sharpness of the transition, such that smaller values yield a steeper cut-off. When the profile is a sub-component of a `Disk`, an `Ellipsoid` or a `Bridge`, its truncation is applied there too: to the in-plane radius in a `Disk`, to the ellipsoidal radius in an `Ellipsoid`, and to the distance from the bridge axis in a `Bridge`.

Truncation can be attached at construction time or set afterwards:

```python
>>> from socca.models import Beta
>>> from socca.models.radial.truncation import Exponential, HyperTangent
>>>
>>> # Attach at construction, using the default HyperTangent
>>> comp = Beta(truncation=True)
>>>
>>> # Or pass an explicit truncation object
>>> comp = Beta(truncation=Exponential(rt=1.0e-2, wt=5.0e-4))
>>>
>>> # Or assign after construction
>>> comp = Beta()
>>> comp.truncation = HyperTangent()
>>> comp.rt = 1.0e-2
>>> comp.wt = 5.0e-4
>>>
>>> comp.parameters()

Beta
====
xc    [deg] : None       | Right ascension of centroid
yc    [deg] : None       | Declination of centroid
theta [rad] : 0.0000E+00 | Position angle (east from north)
e        [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00 | Projected boxiness
rc    [deg] : None       | Core radius
alpha    [] : 2.0000E+00 | Radial exponent
beta     [] : 5.5000E-01 | Slope parameter
Ic  [image] : None       | Central surface brightness
rt    [deg] : 1.0000E-02 | Truncation radius
wt    [deg] : 5.0000E-04 | Truncation width
```

Passing `truncation=True` is shorthand for using `HyperTangent` with its default parameter values. To remove a truncation that was previously set, assign `truncation=None`.

```{note}
Truncation parameters `rt` and `wt` are treated as ordinary profile parameters: they can be fixed to a numerical value, assigned a prior distribution for fitting, or tied to another parameter with [`function()` or `boundto()`](./tutorial_priors.md). They must be strictly positive and finite, as fixed values and over the support of their priors: to disable a truncation, set `truncation=None` rather than an infinite `rt`. The names `rt` and `wt` are reserved for truncations. A newly attached truncation's values are in degrees, whatever units were declared for the previous one.
```

### Custom radial profiles
In case none of the built-in `Profile` subclasses adequately describe the desired surface-brightness distribution, **``socca``** provides a simple interface for defining custom radial profiles through the `CustomProfile` class. In such a case, the user must provide two key ingredients:
- A list of parameter specifications (`parameters`), each in the form of a dictionary comprising the `name`, `unit`, and `description` fields for the corresponding variable. Each parameter specified in this way is automatically registered as an attribute of the model and integrated into the standard **``socca``** parameter handling. 
- A callable profile function (`profile`). The signature of the callable profile function must include the radial coordinate `r` as the first argument, followed by all the model parameters with name matching the argument names matching those specified in the parameter list. The function must return the surface brightness at radius `r` given the input parameter values. For consistency with the modelling framework, the profile function must be implemented using [`JAX`](https://jax.readthedocs.io/en/latest/) operations to ensure compatibility with `JAX`'s just-in-time compilation and automatic differentiation capabilities.

```python
>>> import jax.numpy as jp
>>> from socca.models import CustomProfile
>>>
>>> def custom_profile(r,scale):
>>>     return scale * jp.exp(-r)
>>>
>>> parameters = [{'name':'scale',
>>>                'unit':'image',
>>>                'description':'Scaling factor'}]
>>>
>>> comp = CustomProfile(parameters=parameters, profile=custom_profile)
>>> comp.parameters()

CustomProfile
=============
xc      [deg] : None       | Right ascension of centroid
yc      [deg] : None       | Declination of centroid
theta   [rad] : 0.0000E+00 | Position angle (east from north)
e          [] : 0.0000E+00 | Projected ellipticity (1 - axis ratio)
cbox       [] : 0.0000E+00 | Projected boxiness
scale [image] : None       | Scaling factor
```

### Pixel sampling and cusps

A profile is evaluated at `subgrid` x `subgrid` points per pixel and averaged (`Image(..., subgrid=1)` by default). A cuspy centre is not sampled well this way, so for `Sersic`, `Exponential`, `gNFW` and `SelfSimilar` used as components themselves (not within `Disk`, `Ellipsoid` or `Bridge`) the profile is held at its value at `r0` (2 pixels, `socca.models.config.Profile.core`) inside `r0`, and the excess is added exactly, in Fourier space, before the PSF convolution. This is automatic, in fits as in `getmap(img, convolve=True)`; without a PSF, or with `convolve=False`, the centre is sampled, since the excess has power beyond the frequencies of the grid that only the PSF removes. The core term needs `cbox` fixed at 0: with a free `cbox` the centre is sampled, and adding the component warns. Set `config.Profile.core = 0` to turn the core term off.

After a fit, the model at the result is computed again with one more sub-pixel per side. If it changes by more than $\chi^2 = 1$, a warning says that the grid aliases: the fit is then biased, and should be run again with a larger `subgrid`.

## Disk with finite thickness
The `Disk` class implements a three-dimensional model for describing the emission from disk galaxies, including their finite thickness and inclination effects, particularly relevant when modeling edge-on systems. This is achieved by modeling the disk component by combining a radial surface brightness profile with a vertical structure model. The radial profile $s(r)$ describes the distribution of light in the disk plane, while a vertical profile $h(r,z)$ accounts for the thickness and inclination of the disk along the line of sight. The overall surface brightness distribution is obtained by integrating the three-dimensional model along the line of sight:

$$
I(r) = \int_{-l_{\mathrm{max}}}^{+l_{\mathrm{max}}} s(R) \, h(R,z) \, \mathrm{d}l,
$$

where $R$ and $z$ are the cylindrical coordinates in the disk frame, while $r$ and $l$ denote the projected radius and line-of-sight coordinate in the observer frame, respectively. The vertical profiles are normalized to unit integral along $z$, so that a face-on disk projects exactly onto its radial profile, $I(r) = s(r)$: the amplitude of the radial profile keeps its usual meaning (e.g. the central surface brightness `Is` of an `Exponential`) and is independent of the scale height. The transformation between the two coordinate systems depends on the inclination angle of the disk with respect to the line-of-sight direction. A detailed discussion of the coordinate transformations involved in this calculation can be found in [van Asselt et al. (2026)](https://scixplorer.org/abs/2026arXiv260103339V).

```python
>>> from socca.models import Disk
>>> comp = Disk()
>>> comp.parameters()

Disk
====
radial.xc         [deg] : None       | Right ascension of centroid
radial.yc         [deg] : None       | Declination of centroid
radial.theta      [rad] : 0.0000E+00 | Position angle (east from north)
radial.re         [deg] : None       | Effective radius
radial.Ie       [image] : None       | Surface brightness at re
radial.ns            [] : 5.0000E-01 | Sersic index
vertical.inc      [rad] : 0.0000E+00 | Inclination angle (0=face-on)
vertical.zs       [deg] : None       | Scale height
vertical.alpha       [] : 2.0000E+00 | Exponent to the hyperbolic secant

Hyperparameters
===============
vertical.losdepth [deg] : 2.7778E-03 | Half line-of-sight extent for integration
vertical.losbins     [] : 2.0000E+02 | Number of points for line-of-sight integration
```

If compared to any of the radial profile components described in the previous section, it is possible to observe many differences in the model and parameter interface. First of all, the parameters are split between `radial` and `vertical` subgroups. The former contains all the parameters defining the radial profile on the disk plane. These are inherited from the reference radial profile class specified when initializing the `Disk` component. As it will be shown later on in more details, any of the radial profiles described in the previous section can be used. The `vertical` subset instead includes the parameters related to the vertical structure (including the inclination of the disk plane with respect to the line-of-sight direction, `inc`). More details on the specific meaning of each parameter will be provided below. As for the `radial` component, the `vertical` structure can be customized by the user.

Second, the `Disk` class implements a set of hyperparameters that do not enter the inference process, but tune key aspects of the model generation. In this specific case, they control the numerical accuracy of the line-of-sight integration. The integral is computed with the trapezoid rule over the finite extent $[-l_{\mathrm{max}}, +l_{\mathrm{max}}]$, as a single weighted sum; gradients recompute the integrand in chunks of nodes, so they never store the full line-of-sight cube (forward-mode differentiation, e.g. `jax.jvp`, is therefore not available through a `Disk`). The `Height` hyperparameters include the half line-of-sight extent `losdepth` (i.e., the $l_{\mathrm{max}}$ parameter in the equation above), which must be positive and finite, and the number of integration points `losbins`, an integer of at least 2. Both are fixed values: they cannot be given priors. Increasing them improves the accuracy of the model, at the cost of increased computational time.

```{important}
When accessing a specific variable, it is important to remember that both the radial and vertical parameters are stored as sub-attributes of the `radial` and `vertical` attributes of the `Disk` component, respectively. For instance, to access the effective radius parameter of the radial profile, one must use `comp.radial.re`, while the scale height of the vertical structure is stored in `comp.vertical.zs`.
```

### Vertical profiles
The hyperparameters introduced above as well as the inclincation angle `inc` are inherited by `Disk` from the model for the vertical structures. These derived from a dedicated abstract base class, `Height`, which defines the common interface for all vertical profiles. It is stored in the `socca.models.disk.vertical` submodule:

```python
>>> from socca.models.disk.vertical import Height
>>> comp = Height()
>>> comp.parameters()

Height
======
inc      [rad] : 0.0000E+00 | Inclination angle (0=face-on)

Hyperparameters
===============
losdepth [deg] : 2.7778E-03 | Half line-of-sight extent for integration
losbins     [] : 2.0000E+02 | Number of points for line-of-sight integration
```

Currently, **``socca``** implements two vertical profiles: the power of a hyperbolic secant profile (`HyperSecantHeight`) and the exponential profile (`ExponentialHeight`). 

```{caution}
Please note that the `Height` subclasses can not be used as standalone model components, as they do not provide a complete two-dimensional surface brightness distribution. They can only be used in combination with a radial profile within the `Disk` component.
```

#### HyperSecantHeight
The `HyperSecantHeight` class implements a hyperbolic secant vertical profile raised to a power $\alpha$:

$$
h(z) = \frac{\mathrm{sech}^{\alpha}\left(|z|/z_s\right)}{z_s\,B(\alpha/2,\,1/2)},
$$

where the Euler beta function $B$ normalizes the profile to unit integral along $z$ (for $\alpha = 2$, $z_s\,B(1, 1/2) = 2 z_s$).

Here, $z_s$ is the scale height of the disk, and $\alpha$ is an exponent that controls the sharpness of the vertical profile. By default, $\alpha = 2$, corresponding to the squared hyperbolic secant profile commonly used to describe the vertical structure of disk galaxies ([van der Kruit & Searle 1981](https://ui.adsabs.harvard.edu/abs/1981A&A....95..105V)).

```python
>>> from socca.models.disk.vertical import HyperSecantHeight
>>> comp = HyperSecantHeight()
>>> comp.parameters()

HyperSecantHeight
=================
inc      [rad] : 0.0000E+00 | Inclination angle (0=face-on)
zs       [deg] : None       | Scale height
alpha       [] : 2.0000E+00 | Exponent to the hyperbolic secant

Hyperparameters
===============
losdepth [deg] : 2.7778E-03 | Half line-of-sight extent for integration
losbins     [] : 2.0000E+02 | Number of points for line-of-sight integration
```

#### ExponentialHeight
The `ExponentialHeight` class implements an exponential vertical profile. The functional form of this profile is given simply by:

$$
h(z) = \frac{\exp\left(-|z|/z_s\right)}{2 z_s},
$$

normalized to unit integral along $z$.

As in the previous case, $z_s$ is the scale height of the disk.

```python
>>> from socca.models.disk.vertical import ExponentialHeight
>>> comp = ExponentialHeight()
```

### Customizing the radial and vertical components
By default, the radial profile is modeled using a Sérsic profile, while the vertical structure is described by a squared hyperbolic secant function (`HyperSecantHeight` with $\alpha=2$). As mentioned above, both the radial and vertical profiles can however be customized by providing alternative profile classes when instantiating the `Disk` component. 

```python
>>> from socca.models import Disk, Exponential
>>> from socca.models.disk.vertical import ExponentialHeight
>>> comp = Disk(radial=Exponential(), vertical=ExponentialHeight())
```

Any truncation of the radial profile is applied to the in-plane (cylindrical) radius of the disk, not to the projected one. A `gNFW` radial profile contributes its 3D density, normalized to `Ic` at $r = r_c$, rather than its projection, and needs no emulator.

## Ellipsoid model
The `Ellipsoid` class implements a three-dimensional model for describing triaxial-ellipsoid structures, evaluated via line-of-sight integration in the same spirit as `Disk`. Unlike `Disk`, which combines separate radial and vertical profiles, `Ellipsoid` projects a single ellipsoidal profile, elongated along its major axis and inclined/rotated with respect to the line of sight.

```{note}
A common use case for `Ellipsoid` is modeling a galactic bar embedded within a host `Disk`, with its position, position angle, and inclination tied to the disk's -- see the `boundto()` example below. Nothing about the model is bar-specific, however: it can equally describe any elongated, ellipsoidal, line-of-sight-integrated structure.
```

$$
I(x_0, y_0) = \int_{-\infty}^{+\infty} \frac{f\big(m(l)\big)}{2\,(1 - e_{\mathrm{ratio}}\,e)\,r_s}\, \mathrm{d}l,
$$

where $(x_0, y_0)$ are the sky-plane coordinates of a given pixel, $f$ is the profile of the `radial` sub-component (any radial profile, `Sersic` by default), and $m(l)$ is the ellipsoidal radius, measured along the major axis, at line-of-sight position $l$. The density is divided by $2\,(1 - e_{\mathrm{ratio}}\,e)\,r_s$, twice the shortest semi-axis at the scale radius $r_s$ of the profile (e.g. `re` for `Sersic`), in the same way a `Disk` divides its radial profile by the thickness of its vertical profile: the amplitude (e.g. `Ie`) is thus a surface brightness. A `CustomProfile`, which has no scale radius, is used as the density as is. The ellipsoidal radius is

$$
m(l) = \sqrt{x_t(l)^2 + \left(\frac{y_t(l)}{1 - e}\right)^2 + \left(\frac{z_t(l)}{1 - e_{\mathrm{ratio}}\, e}\right)^2}.
$$

For the default `Sersic` profile, $f(m) = I_e \exp\{-b_n[(m/r_e)^{1/n}-1]\}$. If `losdepth` is finite (it is infinite by default), the integral is restricted to $m \le$ `losdepth`.

$(x_t(l), y_t(l), z_t(l))$ are ellipsoid-frame coordinates obtained from $(x_0, y_0, l)$ by rotating by the position angle $\theta$, inclining by $\mathrm{inc}$, and then applying the rotation $\mathrm{rot}$ within that already-inclined frame -- so the line-of-sight coordinate $l$ enters through this transform rather than appearing on its own, in the same way $R$ and $z$ implicitly depend on $l$ in the Disk model above. As for `Disk`, $\theta$ is the position angle of the line of nodes, about which the ellipsoid is inclined, and $\mathrm{rot}$ rotates the major axis away from it: for $\mathrm{rot} = 0$ the major axis lies along the line of nodes, so $\theta$ is also its position angle.

The ellipsoid has one major axis along $x_t$ and two minor axes along $y_t$ and $z_t$ that need not be equal. $e$ sets the ellipticity between the major axis and the $y_t$ minor axis -- the plane $(x_t, y_t)$ is exactly the plane visible in projection when the ellipsoid is seen face-on ($\mathrm{inc}=0$), so $e$ is the ellipticity of the face-on projected ellipse. $e_{\mathrm{ratio}} \in [0, 1]$ then sets the $z_t$ minor axis's ellipticity as a fraction of $e$ (default 1, making both minor axes equal -- a prolate/oblate spheroid rather than a fully triaxial ellipsoid).

```{caution}
Because inclining mixes the line-of-sight coordinate into $x_t$ *before* $\mathrm{rot}$ is applied, $\mathrm{rot}$ is **not** simply an additive offset to $\theta$ (i.e. equivalent to using $\theta + \mathrm{rot}$ as the position angle) except in the face-on case $\mathrm{inc} = 0$. For $\mathrm{inc} \neq 0$, it is a genuine rotation of the ellipsoid within its own already-inclined frame -- e.g. letting a bar's long axis point in a different direction than the disk's line of nodes, even though both share the same inclination.
```

```python
>>> from socca.models import Ellipsoid
>>> comp = Ellipsoid()
>>> comp.parameters()

Ellipsoid
=========
radial.re   [deg] : None       | Effective radius
radial.Ie [image] : None       | Surface brightness at re
radial.ns      [] : 5.0000E-01 | Sersic index
xc          [deg] : None       | Right ascension of centroid
yc          [deg] : None       | Declination of centroid
theta       [rad] : 0.0000E+00 | Position angle of the line of nodes (east from north)
e              [] : 0.0000E+00 | Ellipticity between the major axis and the first (in-plane) minor axis
eratio         [] : 1.0000E+00 | Ratio of the second (vertical) minor axis's ellipticity to e
inc         [rad] : 0.0000E+00 | Inclination angle (0=face-on); Typically inherited from a Disk object
rot         [rad] : 0.0000E+00 | Rotation of the major axis from the line of nodes, in the tilted frame

Hyperparameters
===============
losdepth    [deg] : INF        | Maximum ellipsoidal radius for integration
losbins        [] : 1.2800E+02 | Number of nodes for line-of-sight integration
```

Along any line of sight, $m^2 = a\,(l - l_0)^2 + m_{\mathrm{min}}^2$, with $a$ set by the orientation, so the integral is the Abel projection of the density at $m_{\mathrm{min}}$, divided by $\sqrt{a}$. **``socca``** tabulates this projection once per evaluation, with `losbins` Gauss-Legendre nodes, so the cost hardly depends on the image size. A `TopHat` uses its exact projection instead. Truncated profiles, whose edges the table would smooth, are integrated along each pixel's line of sight, split exactly at the truncation: this is accurate, but about twice as slow as a `Disk` (four to five times for gradients). A `gNFW` contributes its 3D density, as in a `Disk`, and a `SelfSimilar` its 3D pressure.

Unlike `Disk`, whose parameters are split across `radial` and `vertical` sub-components, `Ellipsoid` only delegates the brightness-shape parameters (e.g. `re`, `Ie`, `ns` for the default `Sersic` profile) to its `radial` sub-component, which can be any radial profile. Position, orientation, both ellipticities, inclination, rotation, and the line-of-sight integration hyperparameters (`xc`, `yc`, `theta`, `e`, `eratio`, `inc`, `rot`, `losdepth`, `losbins`) live directly on `Ellipsoid` itself:

```python
>>> from socca.models import Ellipsoid, Sersic
>>> comp = Ellipsoid(radial=Sersic(re=2.00E-04, Ie=10.00, ns=0.25))
>>> comp.xc, comp.yc = 180.50, 45.20
>>> comp.theta, comp.e = 0.50, 0.70
>>> comp.eratio = 0.40  # z-axis flattened less than the y-axis
>>> comp.inc, comp.rot = 1.00, 0.20
```

```{important}
If `xc`, `yc`, `theta`, or `e` are set on the `radial` profile before it is passed to `Ellipsoid` (and not also passed as an `Ellipsoid` keyword argument), `Ellipsoid` inherits that value, with its declared unit; if both are set, `Ellipsoid`'s value takes precedence and a warning is raised. Either way, `radial` no longer carries these parameters afterwards -- they belong to `Ellipsoid` alone.
```

```{note}
`e` and `eratio` warn (rather than raise) if set, or given a prior distribution whose support reaches, outside `[0, 1)` and `[0, 1]` respectively, since those combinations still evaluate but describe unphysical or degenerate shapes. `theta` and `rot` have a period of 180° (in their declared units, see `set_units`), since an ellipsoid with `e > 0` is symmetric under a 180° rotation: when the component is added to a model, a prior spanning more than one period warns that it can make the posterior multimodal, and a prior spanning a whole number of periods warns that the nautilus, dynesty and pocomc backends will treat it as periodic. The same kind of range/span validation applies throughout **``socca``**'s other model components: scale/effective/core radii (e.g. `re`, `rs`, `rc`, `zs`) warn if not strictly positive, truncation radii and widths raise, and every other ellipticity parameter (`Profile.e`, `Bridge.e`) and position angle (`Profile.theta`, `Bridge.theta`) follows the same pattern. Tied (`boundto()`) values are not checked, since their eventual numerical value isn't known until evaluation time.
```

As mentioned above, a galactic bar is typically embedded within, and shares the same orientation as, a host `Disk`. In that case, the `Ellipsoid`'s position, position angle, and inclination are commonly tied to those of the `Disk` component using [`boundto()`](./tutorial_priors.md):

```python
>>> import socca
>>> from socca.models import Disk, Ellipsoid
>>>
>>> disk = Disk()
>>> disk.radial.xc, disk.radial.yc = 180.50, 45.20
>>> disk.radial.theta = 0.50
>>> disk.vertical.inc = 1.00
>>>
>>> bar = Ellipsoid()  # modeling a galactic bar in this example
>>> bar.xc = socca.priors.boundto(disk, "xc")
>>> bar.yc = socca.priors.boundto(disk, "yc")
>>> bar.theta = socca.priors.boundto(disk, "theta")
>>> bar.inc = socca.priors.boundto(disk, "inc")
>>> bar.e, bar.rot = 0.70, 0.20  # left free / fixed independently of the disk
```

A complete example combining a `Disk` and a tied `Ellipsoid` component (modeling a galactic bar) in a single fit can be found in [`examples/03_ellipsoid.py`](https://github.com/lucadimascolo/socca/blob/main/examples/03_ellipsoid.py).

## Bridge/Filament models
The bridge models in **``socca``** are designed for modeling elongated emission structures such as intracluster bridges and filaments connecting galaxy clusters. These models describe the surface brightness distribution by combining a radial profile (perpendicular to the bridge axis) with a parallel profile (along the bridge axis), allowing for flexible modeling of asymmetric, elongated emission.

All bridge models share a common set of geometric parameters inherited from the `Bridge` base class:

- `xc`, `yc`: Centroid coordinates of the bridge in degrees
- `rs`: Scale radius shared by both radial and parallel profiles
- `Is`: Scale intensity of the bridge
- `theta`: Position angle of the bridge major axis (measured east from north)
- `e`: Projected ellipticity (1 - axis ratio) controlling the relative extent of radial vs. parallel profiles

The scale radius `rs` is applied directly to the parallel profile, while the radial profile uses `rs * (1 - e)` to create an elongated structure. Both profiles are evaluated on absolute distances from the bridge axes. The scale radius and amplitude of each sub-profile (e.g. `rc` and `Ic` of a `Beta`) are set by the bridge from `rs`, `e` and `Is`: setting them on a sub-profile raises an error when the bridge is evaluated.

### SimpleBridge
The `SimpleBridge` class combines radial and parallel profiles multiplicatively, producing a surface brightness distribution of the form:

$$
I(r, z) = I_s ~ f_{\mathrm{radial}}(r) ~ f_{\mathrm{parallel}}(z)
$$

This creates structures where the emission is the product of the two independent profile functions. By default, the radial profile is a `Beta` model and the parallel profile is a `TopHat`, producing a uniform distribution along the bridge length with a smooth transverse profile.

```python
>>> from socca.models import SimpleBridge
>>> comp = SimpleBridge()
>>> comp.parameters()

SimpleBridge
============
xc        [deg] : None       | Right ascension of the bridge centroid
yc        [deg] : None       | Declination of the bridge centroid
rs        [deg] : None       | Scale radius of the bridge profiles
Is      [image] : None       | Scale intensity of the bridge profiles
theta     [rad] : 0.0000E+00 | Position angle of the bridge major axis
e            [] : 5.0000E-01 | Projected ellipticity of the bridge profiles
radial.alpha [] : 2.0000E+00 | Radial exponent
radial.beta  [] : 5.5000E-01 | Slope parameter
```

### MesaBridge
The `MesaBridge` class combines radial and parallel profiles using a harmonic mean, producing a mesa-like (flat-topped) surface brightness distribution:

$$
I(r, z) = \frac{I_s}{\frac{1}{f_{\mathrm{radial}}(r)} + \frac{1}{f_{\mathrm{parallel}}(z)}}
$$

This creates smooth transitions between a flat central region and declining edges, resembling a mesa or table-top shape. The default configuration uses a Beta profile for the radial direction and a Power law profile for the parallel direction, with steep slopes chosen to produce characteristic mesa-like edges.

```python
>>> from socca.models import MesaBridge
>>> comp = MesaBridge()
>>> comp.parameters()

MesaBridge
==========
xc          [deg] : None       | Right ascension of the bridge centroid
yc          [deg] : None       | Declination of the bridge centroid
rs          [deg] : None       | Scale radius of the bridge profiles
Is        [image] : None       | Scale intensity of the bridge profiles
theta       [rad] : 0.0000E+00 | Position angle of the bridge major axis
e              [] : 5.0000E-01 | Projected ellipticity of the bridge profiles
radial.alpha   [] : 8.0000E+00 | Radial exponent
radial.beta    [] : 1.0000E+00 | Slope parameter
parallel.alpha [] : 8.0000E+00 | Power law slope
```

This model is an adaptation of the intracluster bridge parameterization introduced by [Hincks et al. (2022)](https://scixplorer.org/abs/2022MNRAS.510.3335H/abstract).

### Customizing bridge profiles
Both `SimpleBridge` and `MesaBridge` allow customization of the radial and parallel profiles by providing alternative profile classes at instantiation:

```python
>>> from socca.models import SimpleBridge, Gaussian, Exponential
>>> comp = SimpleBridge(radial=Gaussian(), parallel=Exponential())
```

```{note}
The `PolyExpoRefact`, `Background`, and `Point` profiles are not supported as bridge components due to their special parameter handling requirements.
```

## Sub-profiles of composite components

`Disk`, `Ellipsoid` and the bridges own their sub-profiles, and check them before changing anything:

- a profile belongs to one component: wrapping a profile that is already part of another component, or that is already in a model, raises an error, as does adding a wrapped profile to a model. To reuse a profile, wrap a copy made with `copy.copy` (a `copy.deepcopy` keeps the profile's id in its model, so it cannot be wrapped);
- sub-profiles cannot be replaced after construction (e.g. `disk.radial = Sersic()` raises): create a new component instead;
- each wrapper accepts only sub-profiles of the right kind (a radial profile, and a `Height` profile for the `vertical` of a `Disk`);
- parameters that the wrapper owns or ignores are removed from its sub-profiles (e.g. `xc`, `yc`, `theta`, `e` and `cbox` of an `Ellipsoid`'s radial profile, `e` and `cbox` of a `Disk`'s).

## Other components
**``socca``** also includes a few additional model components that do not fall into the radial profile category or its finite-thickness disk generalization.

### Point source
The `Point` class implements a point-like source, representing an unresolved object whose intrinsic spatial extent is negligible compared to the instrumental resolution. The surface brightness distribution is modeled as a Dirac delta function centered at the source position,

$$
I(x_c,y_c) = I_c\,\delta(x-x_c)\delta(y-y_c),
$$

where $I_{c}$ is the peak surface brightness (or total flux) and $(x_c,y_c)$ denote the source coordinates. 

```python
>>> from socca.models import Point
>>> comp = Point()
>>> comp.parameters()

Point
=====
xc   [deg] : None | Right ascension
yc   [deg] : None | Declination
Ic [image] : None | Peak surface brightness
```

```{caution}
To allow for sub-pixel positioning of the point source, the `Point` component is computed directly in Fourier space as a constant function across all spatial frequencies of amplitude $I_c$ multipltied by a complex phase factor encoding the source position. The resulting model is then multiplied by the Fourier transform of the instrumental PSF, and transformed back to image space for comparison with the data. For this reason, fitting a point source without providing a PSF model might lead to artifacts in the resulting image.
```

### Background
The `Background` class implements a two-dimensional polynomial background model defined on the image plane. This is intended to model large-scale background variations due to instrumental effects, sky emission, or residual systematics not captured by other model components. The surface brightness is modeled as a Cartesian polynomial in the sky coordinates $(x, y)$, expressed in units of a characteristic scale $r_s$:

$$
\begin{aligned}
I(x,y) =\;& a_0
+ a_{1x}\,\frac{x}{r_s}
+ a_{1y}\,\frac{y}{r_s} \\
&+ a_{2xx}\,\left(\frac{x}{r_s}\right)^2
+ a_{2xy}\,\frac{x y}{r_s^2}
+ a_{2yy}\,\left(\frac{y}{r_s}\right)^2 \\
&+ a_{3xxx}\,\left(\frac{x}{r_s}\right)^3
+ a_{3xxy}\,\frac{x^2 y}{r_s^3}
+ a_{3xyy}\,\frac{x y^2}{r_s^3}
+ a_{3yyy}\,\left(\frac{y}{r_s}\right)^3.
\end{aligned}
$$

```python
>>> from socca.models import Background
>>> comp = Background()
>>> comp.parameters()

Background
==========
rs [deg] : 2.7778E-04 | Reference radius for polynomial terms
a0    [] : None       | Polynomial coefficient 0
a1x   [] : 0.0000E+00 | Polynomial coefficient 1 in x
a1y   [] : 0.0000E+00 | Polynomial coefficient 1 in y
a2xx  [] : 0.0000E+00 | Polynomial coefficient 2 in x·x
a2xy  [] : 0.0000E+00 | Polynomial coefficient 2 in x·y
a2yy  [] : 0.0000E+00 | Polynomial coefficient 2 in y·y
a3xxx [] : 0.0000E+00 | Polynomial coefficient 3 in x·x·x
a3xxy [] : 0.0000E+00 | Polynomial coefficient 3 in x·x·y
a3xyy [] : 0.0000E+00 | Polynomial coefficient 3 in x·y·y
a3yyy [] : 0.0000E+00 | Polynomial coefficient 3 in y·y·y
```

```{warning}
By construction, the `Background` model is not convolved with the instrumental PSF, as it is assumed to vary smoothly on scales much larger than the PSF size. 
```
