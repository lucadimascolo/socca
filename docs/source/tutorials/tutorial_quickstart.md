# Getting started

This quickstart will walk you through a minimal end-to-end example of how to use **``socca``** to model an astronomical image. In this specific example, we will model a simulated toy image of a disk-like galaxy using a model comprising a Sérsic component and a point source.

```{image} ../_static/figures/tutorial_mock_light.png
:alt: Image of a mock galaxy, comprising a Sérsic component and a point source.
:width: 70%
:align: center
:class: only-light
```

```{image} ../_static/figures/tutorial_mock_dark.png
:alt: Image of a mock galaxy, comprising a Sérsic component and a point source.
:width: 70%
:align: center
:class: only-dark
```

You can access all the files you need to run this tutorial [here](https://github.com/lucadimascolo/socca/tree/main/data/tutorial).

Before getting into the nuts and bolts of using **``socca``** to model your favourite image, we first need to load **``socca``**:

```python
>>> import socca
>>> import numpy as np
```

Ready, set, go!

## Loading the data

As a first step, we build the data structure. The first element to define is the noise model, which is used by **``socca``** to determine the likelihood function for the inference. The simplest noise model (and the one injected in the mock data used here) assumes a normal distribution with statistically independent resolution elements (i.e. no pixel-to-pixel correlations). This can be defined as follows:

```python
>>> noise = socca.noise.Normal()
```

When no arguments are passed, `Normal` is configured to infer the standard deviation of the noise distribution directly from the input image. This estimate is based on the median absolute deviation of the pixel values. It is also possible to manually specify the standard deviation, variance, or inverse variance (i.e. weight) of the distribution, either as constant values across the image or by providing a corresponding map (see the "[Noise models](./tutorial_noise.md)" documentation page for more details).

We are now ready to load the image (and let **``socca``** handle much of the associated bookkeeping):

```python
>>> img = socca.data.Image(img='tutorial_mock.fits', noise=noise)
```

The mock image was convolved with a point-spread function (PSF), which we provide as well, so that the model is convolved with it before being compared with the data:

```python
>>> img.addpsf('tutorial_psf.fits')
```

## Defining a model

The next step is to define a model for the astronomical source(s) we want to fit.
The basic building blocks of any model in **``socca``** are individual modular components, which can be combined linearly to describe the complex morphology of astronomical sources.

### Point source

As a first step, each component is defined independently and later combined into a single model. We start by defining a point-like component using the `Point` class from the `socca.models` module:

```python
>>> point = socca.models.Point()
```

The `point` object now represents a point-like model component that can be used to describe unresolved sources. To inspect the parameters associated with this model, we can use the `parameters()` method:

```python
>>> point.parameters()

Point
=====
xc   [deg] : None | Right ascension
yc   [deg] : None | Declination
Ic [image] : None | Peak surface brightness
```

As shown above, the `Point` model is described by a total of three parameters. The respective units are reported in square brackets next to each name, while a short description of each parameter is provided on the right. The `None` values indicate that no priors or fixed values have been assigned yet. These can be specified either by defining probability distributions or by fixing parameters to constant values:

```python
>>> radius = 3.00E-03  # degrees
>>> point.xc = socca.priors.uniform(low=img.grid.ra0 - radius, \
...                                high=img.grid.ra0 + radius)
>>> point.yc = socca.priors.uniform(low=img.grid.dec0 - radius, \
...                                high=img.grid.dec0 + radius)
>>> point.Ic = socca.priors.loguniform(low = 1.00E-02, high = 1.00E+02)
```

Here we assign uniform priors to the centroid coordinates, centred for convenience on the sky position of pixel (nx/2, ny/2) of the input image, within half a pixel of its centre. The intensity parameter is instead assigned a log-uniform prior, allowing the sampler to efficiently explore several orders of magnitude. For a more extensive overview of the available prior distributions, see the "[Priors and constraints](./tutorial_priors.md)" documentation page.

For the point source component, we are now done. We can move on to the Sérsic component.

### Sérsic profile

Setting up a Sérsic (or any other) component follows the same procedure as for the point source:

```python
>>> sersic = socca.models.Sersic()
>>> sersic.parameters()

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

Inspecting the image, we see that the diffuse component is centred on the bright point source. We therefore fix the `point` and `sersic` components to share the same centroid. This is achieved by binding the `xc` and `yc` parameters of the Sérsic component to those of the point source:

```python
>>> sersic.xc = socca.priors.boundto(point, 'xc')
>>> sersic.yc = socca.priors.boundto(point, 'yc')
```

In some cases, it is convenient to fix parameters to specific values rather than sampling their posterior distributions. In **``socca``**, this can be done simply by assigning a numerical value. For example, we fix the Sérsic index to 1 (corresponding to an exponential profile):

```python
>>> sersic.ns = 1.00
```

We then define priors for the remaining free parameters:

```python
>>> sersic.theta = socca.priors.uniform(low=0.00, high=np.pi)
>>> sersic.e     = socca.priors.uniform(low=0.00, high=1.00)
>>> sersic.re    = socca.priors.loguniform(low=1.00E-08, high=1.00E-02)
>>> sersic.Ie    = socca.priors.loguniform(low=1.00E-02, high=1.00E+02)
```

Since no prior or value is assigned to `cbox`, it remains fixed at its default value (`sersic.cbox = 0`).


```{seealso}
Many other components are available in the `socca.models` module. Please refer to the "[Available model components](./tutorial_components.md)" documentation page for a complete overview of all the implemented models. The collection is continuously growing to accomodate all the potential use cases, and new components will be added in future releases of **``socca``**.
```

### Building a composite model

In **``socca``**, each component is treated as an additive term. Constructing a composite model is therefore straightforward:

```python
>>> mod = socca.models.Model()
>>> mod.addcomponent(point)
>>> mod.addcomponent(sersic)
UserWarning: The comp_01_theta prior spans whole periods (3.14159 rad), so it will be treated as periodic by the nautilus, dynesty and pocomc backends. Pass periodic=[...] to run() to choose a different set, or periodic=[] to disable this.
```

Each component gets an id from its position in the model (`comp_00` for `point`, `comp_01` for `sersic`), used in the parameter names of the fit; a custom id can be given with `name=` when creating the component (e.g. `socca.models.Sersic(name='disk')`). The warning tells us that the prior on the position angle spans its whole period, so the sampler will treat it as periodic (see {ref}`periodic parameters <periodic-parameters>`). The full model can be inspected with `mod.parameters()`:

```python
>>> mod.parameters()

Point (comp_00)
===============
xc   [deg] : Uniform [19.997, 20.003] | Right ascension
yc   [deg] : Uniform [-10, -9.997]    | Declination
Ic [image] : LogUniform [0.01, 100]   | Peak surface brightness

Sersic (comp_01)
================
xc    [deg] : = comp_00.xc             | Right ascension of centroid
yc    [deg] : = comp_00.yc             | Declination of centroid
theta [rad] : Uniform [0, 3.142]       | Position angle (east from north)
e        [] : Uniform [0, 1]           | Projected ellipticity (1 - axis ratio)
cbox     [] : 0.0000E+00               | Projected boxiness
re    [deg] : LogUniform [1e-08, 0.01] | Effective radius
Ie  [image] : LogUniform [0.01, 100]   | Surface brightness at re
ns       [] : 1.0000E+00               | Sersic index
```

The `mod` object now represents the full model and provides predictions to the likelihood defined by `noise` for comparison with the input data.

## Your first fit with socca

We are now ready to run the inference step. We first initialise the fitter and then sample the posterior distribution:

```python
>>> fit = socca.fitter(mod=mod, img=img)
Using MAD for estimating noise level
- noise level: 4.47E-02 [image units]
>>> fit.run()
Starting the nautilus sampler...
Finished  | 64     | 1        | 4        | 92800    | N/A    | 10082 | +29283.29 
Elapsed time: 3.28 m
```

When the fitter is created, **``socca``** uses the image itself to estimate the noise properties, as mentioned above, measuring a root-mean-square noise level of 4.47×10<sup>-2</sup> (in image units).

By default, **``socca``** uses the [`nautilus`](https://github.com/johannesulf/nautilus) nested sampling library. Additional options are available and fully integrated, including [`dynesty`](https://github.com/joshspeagle/dynesty) and [`pocomc`](https://github.com/minaskar/pocomc).

```{seealso}
In addition to the samplers mentioned above, **``socca``** also includes the optimizer from `scipy`. At the moment, the only algorithm available is `L-BFGS-B`. In this way, all the parameters can be bound to vary on the uniform range `[0,1]`, and to be transformed onto the model parameter space using the inverse cumulative distribution function of the corresponding prior distributions (as done in nested sampling). This option is particularly useful for obtaining a fast maximum-a-posteriori estimate of the parameters, while accounting for generic prior probability distributions.
```
```{caution}
In principle, it is possible to use the No-U-Turn sampler from `numpyro`. This option still needs to be fully tested, as it has shown a significant degradation of the modelling performance (mostly in terms of convergence and runtime) when compared to any of the other sampling options. For this reason, it is not recommended to use `numpyro` for inference in **``socca``** at this stage. It is however still included as an option for completeness and testing purposes.
```

### Checkpointing
All the sampling algorithms in **``socca``** support saving the sampler state while running the inference, either at every step (`nautilus`, `emcee`) or at regular intervals (`dynesty`, `pocomc`). This allows resuming the sampling from the last saved state in case of interruptions. To enable checkpointing, simply pass the `checkpoint` argument when calling the `run()` method:

```python
>>> fit.run(checkpoint='tutorial_fit_checkpoint')
```

For `nautilus` and `emcee`, this will let the samplers save their state into an HDF5 file named `tutorial_fit_checkpoint.hdf5` in the current working directory. `dynesty` saves its state to a file with the same name every 60 seconds (its `checkpoint_every` default). In the case of `pocomc`, the sampler state is saved to a directory named `tutorial_fit_checkpoint_pocomc_dump` at regular intervals (by default, every 10 iterations).

```{note}
By default, the sampler is set to resume from the last saved state if a valid checkpoint file matching the provided name is found. With `resume=False`, an existing checkpoint raises an error instead of being overwritten: delete it or pass another name to start again.
```

### Saving and re-loading results
Along with saving the sampling state while running the inference, **``socca``** also provides a simple way to save the final results to disk for later inspection. Once the sampling is completed, it is possible to save the entire `fit` object as follows:

```python
>>> fit.dump('tutorial_fit_results.pickle')
```

The results are dumped into a `pickle` file (via `dill`), in order to de-serialize and preserve all the key information in `fit` (including the model, data, and sampling results). This can then be re-loaded at any time as:

```python
>>> fit2 = socca.load('tutorial_fit_results.pickle')
```

## Inspecting the results
**``socca``** provides a few built-in methods for inspecting and visualising the results of the inference. For example, to generate a comparison plot showing the input data, best-fit model, and residuals, it is enough to call:

```python
>>> fit.plot.comparison()
```

```{image} ../_static/figures/tutorial_comparison_light.png
:alt: Comparison plot showing the data, model, and residuals for the fitted galaxy.
:width: 100%
:align: center
:class: only-light
```

```{image} ../_static/figures/tutorial_comparison_dark.png
:alt: Comparison plot showing the data, model, and residuals for the fitted galaxy.
:width: 100%
:align: center
:class: only-dark
```

```{note}
By default, **``socca``** uses the best-fit parameters (i.e. the weighted medians of the posterior samples) to generate the model image shown in the comparison plot. In the case of strong parameter degeneracies, it is however more appropriate to consider the model obtained by marginalizing over the individual models generated for each sample in the posterior distribution. This can be achieved by passing the `usebest=False` argument to `fit.plot.comparison()`. Please note that, since this involves generating a model image for each of `nsamples` (default: 100) draws from the posterior distribution, such an option is more computationally expensive than using the best-fit parameters.
```

Additionally, it is possible to generate a corner plot of the posterior distributions of all free parameters simply by calling:

```python
>>> fit.plot.corner()
```

```{image} ../_static/figures/tutorial_corner_light.png
:alt: Corner plot showing the posterior distributions of the model parameters.
:width: 100%
:align: center
:class: only-light
```

```{image} ../_static/figures/tutorial_corner_dark.png
:alt: Corner plot showing the posterior distributions of the model parameters.
:width: 100%
:align: center
:class: only-dark
```

This is mostly a simple wrapper around [corner.py](https://github.com/dfm/corner.py) that automatically configures the labels and ranges based on the model parameters and prior distributions. It is also possible to use it for visualising only a subset of the model components by passing a list of component ids to the `component` argument as strings (e.g. `component=['comp_00']` to show only the first component added to the model), integer indices (e.g. `component=[0]`), or directly referring to the individual components (e.g. `component=[point]`).

By default, both the `comparison` and `corner` plots are displayed on screen. Passing the argument `name="your/file/name/prefix"` however allows for saving the figures to disk.

Finally, for a quick summary of the best-fit parameters and their uncertainties, you can use the `parameters()` method:

```python
>>> fit.parameters()

Best-fit parameters
========================================

Point (comp_00)
---------------
xc :  2.0000E+01 [+9.6727E-07/-9.2454E-07]
yc : -1.0000E+01 [+8.6265E-07/-8.5936E-07]
Ic :  9.9261E+00 [+4.2269E-01/-4.2848E-01]

Sersic (comp_01)
----------------
theta :  8.7962E-01 [+5.3618E-03/-5.2604E-03]
e     :  5.9569E-01 [+4.4477E-03/-4.4339E-03]
re    :  4.1546E-04 [+3.8632E-06/-3.8108E-06]
Ie    :  2.9914E-01 [+3.5421E-03/-3.3065E-03]
```

The output shows the weighted median (50th percentile) as the best-fit value for each parameter of the combined model, along with the associated uncertainties derived from the 16th and 84th percentiles.