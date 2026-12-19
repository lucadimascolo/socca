# Noise models

In **``socca``**, the likelihood function to be used during the inference process is fully specified by the noise model associated with the input data. This encodes the assumed statistical properties of the noise affecting the observations and therefore plays a central role in defining how model predictions are compared to data themselves. 
As shown in "[Getting started](./tutorial_quickstart.md)", any noise model should be linked to the input data by passing the noise object to the corresponding `socca.data.Image` instance:
```python
>>> img = Image(..., noise=noise)
```

At present, **``socca``** provides a limited but representative set of Gaussian noise models, covering the most common use cases encountered in astronomical imaging and map-based analyses. Below is a brief description of the noise models currently implemented in **``socca``**.

```{note}
Several noise models are under active development and testing, and will be added to **``socca``** in future releases. These include, among others, Poisson noise models for photon-counting data (e.g., X-ray observations).
```

```{important}
If the noise model is not explicitly specified when instantiating a `socca.data.Image` object, **``socca``** will use the `Normal` noise model by default and compute the per-pixel standard deviation from the median absolute deviation of all pixels in the input data that are not masked out.
```

## `Normal`: uncorrelated normal noise
The `Normal` noise model implements a multivariate normal likelihood, assuming that each spatial pixel in the input data is statistically independent from all others and affected by independent Gaussian noise with zero mean and known standard deviation. This is the simplest noise model available in **``socca``** and is appropriate when pixel-to-pixel correlations can be neglected and the noise variance is either uniform or known on a per-pixel basis.

The `Normal` noise model can be instantiated without any arguments. In such a case, the per-pixel standard deviation is automatically estimated from the median absolute deviation of all pixels in the input data, under the assumption that the noise is homogeneous across the image.

```python
>>> from socca.noise import Normal
>>> noise = Normal()
```

Alternatively, the noise amplitude can be specified explicitly using any of the following equivalent keyword arguments. Internally, all parametrizations are converted to a standard-deviation map.

| Argument   | Aliases                           | Meaning            | Relation |
|------------|-----------------------------------|--------------------|----------|
| `sigma`    | `sig`, `std`, `rms`, `stddev`     | Standard deviation | σ        |
| `variance` | `var`                             | Variance           | σ²       |
| `weight`   | `wht`, `wgt`, `weights`, `invvar` | Inverse variance   | 1 / σ²   |

These can be provided either as scalar values (assuming homogeneous noise levels) or as arrays with the same shape as the input data (allowing for spatially varying noise properties). If a string is provided for any of these arguments, it is interpreted as the path to a FITS file containing the corresponding maps. 

## `NormalCorrelated`: correlated normal noise
The `NormalCorrelated` noise model generalizes the uncorrelated Gaussian case by allowing for for spatial correlations between different pixels. The noise correlations are described explicitly through a full covariance matrix defined on the flattened data vector.

In this case, information about the covariance structure of the noise must always be provided explicitly when instantiating the model. This can be done by providing the full covariance matrix via the `cov` argument, or directly its inverse via the `icov` argument. The covariance must be positive definite, which is checked at initialization. When evaluating the (normalized) likelihood, the covariance is restricted to the unmasked pixels and then factorized (via a Cholesky decomposition), so that masked pixels are marginalized over correctly.

```python
>>> from socca.noise import NormalCorrelated
>>>
>>> # From a covariance matrix
>>> noise_from_cov = NormalCorrelated(cov=covariance_matrix)
>>>
>>> # From an inverse covariance matrix
>>> noise_from_inv = NormalCorrelated(icov=inverse_covariance_matrix)
```

Both the `cov` and `icov` arguments should be provided as 2D `jax.numpy` arrays of shape `(nx*ny,nx*ny)`, where `(nx,ny)` is the shape of the input data. The two options are equivalent, and the choice is left to the user depending on which representation is more convenient to obtain. 

Alternatively, `NormalCorrelated` offers the possibility of estimating the noise covariance matrix internally from a set of noise realizations provided to **``socca``** via the `cube` argument.

```python
>>> from socca.noise import NormalCorrelated
>>> noise = NormalCorrelated(cube=noise_realizations)
```

Here, `noise_realizations` should be a 3D array of shape `(nr,ny,nx)`, where `nr` is the number of independent noise maps available. The sample covariance of a finite set of realizations is noisy, and singular whenever there are fewer realizations than pixels. It is therefore shrunk towards its diagonal, $C = (1-\lambda)\,S + \lambda\,\mathrm{diag}(S)$, which is positive definite for any $\lambda > 0$. By default, the shrinkage intensity $\lambda$ is estimated from the realizations themselves ([Schäfer & Strimmer 2005](https://doi.org/10.2202/1544-6115.1175)), and it decreases as more realizations are provided; it can also be set explicitly via the `shrink` argument, and the value used is stored in the `shrink` attribute.

```{note}
An estimated covariance carries the sampling noise of the realizations, and this usually makes parameter uncertainties too small: by about 10% with ten times more realizations than pixels, 30% with twice as many, a factor of about 1.5 with as many, 2 or more with fewer than a third as many, and up to 10 with only a handful (**``socca``** warns with fewer realizations than pixels). For very smooth noise, they can instead come out too large. Check the uncertainties on simulated data; for stationary noise, `NormalFourier` needs far fewer realizations.
```

```{warning}
This noise model explicitly evaluates the likelihood using the full inverse covariance matrix and, therefore, is generally computationally more expensive than the uncorrelated `Normal` noise model.
```

## `NormalFourier`: uncorrelated Fourier-space normal noise
The `NormalFourier` noise model implements a Gaussian likelihood assuming that the noise is independent in Fourier space. Under this assumption, the noise covariance is diagonal in Fourier space and is defined directly on the Fourier coefficients of the data. This noise model is appropriate for approximately stationary noise processes, for which correlations in real space become simple in Fourier space. Typical use cases include map-based data originating from time-ordered or scan-based observations.

As in the case of `NormalCorrelated`, the noise properties can be specified either by providing the noise covariance in Fourier space via the `cov` argument, by providing its inverse via the `icov` argument, or by providing a set of noise realizations via the `cube` argument, from which the Fourier-space covariance is estimated internally. When a noise realization cube is provided, each realization is Fourier-transformed (optionally after apodization), and the covariance is computed as the mean squared modulus of the Fourier coefficients. The resulting covariance can optionally be smoothed before inversion.

```python
>>> from socca.noise import NormalFourier
>>>
>>> # From a Fourier-space covariance
>>> noise = NormalFourier(cov=fourier_covariance)
>>>
>>> # From an inverse Fourier-space covariance
>>> noise = NormalFourier(icov=inverse_fourier_covariance)
>>>
>>> # From a cube of noise realizations
>>> noise = NormalFourier(cube=noise_cube, ftype="real")
```

The optional argument `ftype` controls the type of Fourier transform used when estimating the covariance from the noise cube. By default, a real-to-complex 2D Fourier transform is used (`ftype="real"`), in order to minimize the memory usage and computational cost. If needed, it is possible to use a complex-to-complex 2D Fourier transform by specifying `ftype="full"`. The two options yield numerically equivalent likelihoods: `NormalFourier` accounts for the Fourier modes discarded by the real-to-complex transform when normalizing and evaluating the likelihood, so `ftype` is purely a memory/compute tradeoff and does not need to match the convention used by any external reference pipeline.

Other optional keyword arguments include `apod`, which specifies an apodization map applied to the data before Fourier transforming (though, by default, no apodization is applied). A simple tapered-border window can be built with `socca.utils.apodization(shape, width)`, e.g. `apod_map = socca.utils.apodization(img.data.shape, width=27)` for a raised-cosine taper 27 pixels wide on every edge. Finally, the `smooth` and `kernel` arguments control the optional smoothing of the Fourier-space covariance matrix when estimated from the noise realizations. The default is 3 smoothing iterations using a 5-point stencil kernel. (Unlike `NormalFourier`, `NormalCorrelated` does not smooth its covariance, which is shrunk instead.)

When the covariance is estimated from a `cube` of noise realizations, individual Fourier modes can occasionally end up with an implausibly low estimated power just by chance, especially with a small number of realizations -- inverting these naively would let a handful of modes dominate the likelihood. Rather than regularizing the inverse (e.g. capping it at some floor), `NormalFourier` excludes any mode whose raw (pre-smoothing) power estimate falls below a fraction `tol` of its own local (smoothed) power, in the same way it already excludes modes with exactly zero power. Comparing against this local reference, rather than a single global scale, means the cutoff doesn't misfire on a noise spectrum with genuine, smoothly-varying dynamic range (e.g. red/pink noise falling off by orders of magnitude from low-*k* to high-*k*). By default `tol` is derived automatically from the spread of `log(raw / smoothed)` via a robust (MAD-based) outlier threshold, so it adapts to how noisy the specific noise cube's estimate is; it can also be set explicitly, e.g. `NormalFourier(cube=noise_cube, tol=1.00e-04)`. This only applies when the covariance is estimated from `cube` -- a covariance passed explicitly via `cov` or `icov` is used as given.

### Non-diagonal ("banded") Fourier covariance treatment

Apodizing the data before Fourier transforming is itself a real-space multiplication, which is a *convolution* in Fourier space -- it couples neighboring Fourier modes. By default (`covmodel="diagonal"`), `NormalFourier` only corrects for the resulting overall change in power (via the `mean(apod**2)` normalization) and otherwise still treats Fourier modes as independent, ignoring this coupling. For smooth, modest apodization windows the coupling is fairly local, so `NormalFourier` also offers an opt-in `covmodel="banded"` treatment that accounts for it directly, via a banded (non-diagonal) covariance and a banded Cholesky factorization:

```python
>>> noise = NormalFourier(
...     cube=noise_cube, covmodel="banded", apod=apod_map, radius=8,
... )
```

`covmodel="banded"` requires `cube` (not `cov`/`icov`), and estimates the intrinsic (pre-apodization) noise power spectrum from the *raw*, unapodized cube -- the known apodization window is then applied analytically to build the mode-coupling covariance, rather than reusing the windowed periodogram that `covmodel="diagonal"` estimates. This means `covmodel="diagonal"` and `covmodel="banded"` on the same `cube` generally give different covariance *estimates*, not just different likelihood treatments of the same estimate.

Two additional keyword arguments control the banded treatment: `radius` (default `8`) sets the coupling truncation radius, in Fourier-index units -- modes further apart than `radius` are treated as exactly uncorrelated -- and `ridge` (default `0.0`) adds optional diagonal loading before factorization, as a fallback if truncation leaves the banded covariance not strictly positive-definite (try increasing `radius` or `ridge` if factorization fails). `tol`-based mode exclusion is not applied under `covmodel="banded"`.

```{warning}
`covmodel="banded"` is substantially more expensive than the default. Setup performs a one-time banded Cholesky factorization (which can take anywhere from seconds to well over a minute depending on image size and `radius`), and *every* likelihood evaluation performs a sequential banded triangular solve that, unlike every other noise model in `socca`, does not fully vectorize or parallelize. Consider this cost carefully for samplers that require many likelihood evaluations. The banded covariance is also an approximation in a second sense: coupling that would wrap around the row-major degrees-of-freedom ordering (modes within `radius` of the `ky=0`/`ky=ny` edge) is not captured, in addition to the `radius` truncation itself.
```

```{warning}
The likelihood is evaluated by Fourier transforming the apodized residuals between model and data, weighting each Fourier mode by the inverse noise covariance, and summing over the Fourier modes with non-zero inverse covariance. Given the Fourier-space nature of this noise model, it is not possible to handle masked pixels in the input data.
```

## `NormalRI`: radio-interferometric noise
The `NormalRI` noise model implements an image-space approximation to the Fourier-space likelihood for radio-interferometric data. Rather than working directly in the visibility domain, this model uses the dirty beam (i.e., the interferometric response function) to approximate the noise covariance structure in image space. This approach enables efficient likelihood evaluation while accounting for the correlated noise introduced by the interferometric imaging process. The specific implementation is based on the derivations by [Powell et al. (2020)](https://ui.adsabs.harvard.edu/abs/arXiv:2005.03609) and [Zhang et al. (2025)](https://ui.adsabs.harvard.edu/abs/2025arXiv250808393Z/abstract), to which we refer to for an extensive discussion of the theoretical framework.

```{important}
When using the `NormalRI` noise model, the input data should be a naturally-weighted dirty image (i.e., without any deconvolution applied) and should not be corrected for the primary beam (i.e., the antenna pattern) response. If the primary beam is expected to have a significant effect on the signal, a model should be provided as the `response` attribute of the input `socca.data.Image` object.
```

The noise amplitude can be specified using the same keyword arguments as the `Normal` noise model (see above), but does not support image-like inputs. If no noise amplitude is provided, the per-pixel standard deviation is estimated from the median absolute deviation of the unmasked pixels.

```python
>>> from socca.noise import NormalRI
>>>
>>> # With explicit noise level
>>> noise = NormalRI(sigma=0.1)
>>>
>>> # With automatic noise estimation
>>> noise = NormalRI()
```

```{warning}
The `NormalRI` noise model is designed for map-based analyses of radio-interferometric data, where the dirty beam encodes the sampling of the Fourier plane by the interferometer. It provides a computationally efficient alternative to full visibility-domain fitting, at the cost of an approximate treatment of the noise correlations. Current tests indicate that this approach is accurate enough for sources that are not too extended compared to the maximum recoverable scale in the specific interferometric dataset. For more extended sources, the approximation may break down and a full visibility-domain analysis may be necessary.
```

```{attention}
Some tests have exposed some stability issues in the case of priors that allow for sources with characteristic scales much larger than the maximum recoverable scale and the field of view of the interferometric dataset. In such cases, the sampler might explore regions of the parameter space where the model predictions are dominated by large-scale features that are not well constrained by the data, leading to an unstable behavior of the sampling process. This isssue is currently under investigation and will be addressed in future releases of **``socca``**. In the meantime, we recommend using more informative priors that restrict the parameter space to regions where the model predictions are reasonably constrained by the data, especially when dealing with sources that are expected to be extended compared to the maximum recoverable scale.
```