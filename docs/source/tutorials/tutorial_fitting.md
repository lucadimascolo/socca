# Running the model inference

Once a model has been defined and priors have been assigned to all parameters, **``socca``** provides a unified interface for running the inference. This section describes the available sampling methods, their configuration options, and how to analyze and save the results.

## Initializing the fitter

Initializing and running the model inference is as simple as creating a `fitter` object and calling its `run()` method. Assuming that we have already defined a composite model `mod` and have an image `img` to fit, the inference can be started as follows:

```python
>>> from socca import fitter
>>> from socca.data import Image
>>> from socca.models import Model
>>> 
>>> mod = Model()
>>> #  ... add components to the model and set priors ...
>>>
>>> img = Image('path/to/your/image.fits')
>>> #  ... set up the image (PSF, noise model, mask, etc.) ...
>>>
>>> fit = fitter(mod=mod, img=img)
>>> fit.run()
```

The `fitter` object handles all the necessary bookkeeping, including the construction of the likelihood function based on the noise model and the mapping between the prior distributions and the model parameters.

The fitter is built for the model as it is when the fitter is created. Changing the model afterwards (priors, fixed values, components, units) makes `run()` and the other methods raise an error: create a new fitter instead.

```{caution}
An additional sampling backend based on [`numpyro`](https://num.pyro.ai/) NUTS ([No-U-Turn Sampler](https://num.pyro.ai/en/latest/mcmc.html#numpyro.infer.hmc.NUTS)) is included in the codebase but has not been thoroughly tested. It is left available for experimental use and development purposes only. Users interested in trying the `numpyro` backend should be aware that its behavior and results may not be fully validated.
```

## Fitting methods

There are several methods available for performing the model inference, including nested sampling, Monte Carlo sampling, and maximum a posteriori optimization. The choice of method can be specified via the `method` argument of the `run()` method. The following sections describe the available options and their configuration.

### Available samplers

**``socca``** supports multiple backends for performing the model inference via Bayesian posterior sampling, which can be selected via the `method` argument when calling the `run()` method. The available options are:

| Method        | Description | Link |
|:-------------:|-------------|:----:|
| `'nautilus'`<br>(default) | Neural network-accelerated nested sampling | [↗](https://github.com/johannesulf/nautilus) |
| `'dynesty'`   | Dynamic nested sampling | [↗](https://github.com/joshspeagle/dynesty) |
| `'pocomc'`    | Preconditioned Monte Carlo sampling | [↗](https://github.com/minaskar/pocomc) |
| `'emcee'`     | Affine-invariant ensemble MCMC | [↗](https://github.com/dfm/emcee) |

Any of the options above can be selected by passing the corresponding string to the `method` argument of the `run()` method. To customize the behavior of each sampling method, any of the keyword arguments accepted by the respective sampler class can be passed to the `run()` method. These are automatically forwarded to the underlying sampler implementation. For a complete list of available options for each method, please refer to the respective documentation linked in the table above.

```{note}
The first three methods (`nautilus`, `dynesty`, `pocomc`) take advantage of nested sampling or precondition Monte Carlo algorithms to sample the posterior distributions and compute the Bayesian evidence. The `emcee` method, instead, is an MCMC sampler that does not provide evidence estimates, so it cannot be used for Bayesian model comparison. Alternative model selection criteria will be implemented in the future.
```

For instance, to use the `dynesty` sampler with 500 live points, one would do:

```python
>>> fit.run(method='dynesty', nlive=500)
```

To use the `emcee` sampler with 32 walkers running for 5000 steps:

```python
>>> fit.run(method='emcee', nwalkers=32, nsteps=5000, discard=1000, thin=10)
```

The `emcee` sampler also supports automatic convergence checking based on the integrated autocorrelation time:

```python
>>> fit.run(method='emcee', nwalkers=32, nsteps=10000, converge=True)
```

When `converge=True`, the sampler monitors the autocorrelation time and stops when the chain has converged. The burn-in (`discard`) and thinning (`thin`) are then automatically determined from the final autocorrelation time estimates.

After the sampling is completed, the key results are stored in the following attributes of the `fitter` object:

| Attribute     | Description |
|---------------|-------------|
| `fit.samples` | Array of posterior samples with shape `(n_samples, n_params)` |
| `fit.weights` | Importance weights for each sample (uniform for `emcee`) |
| `fit.logz`    | Log-evidence estimate (not available for `emcee`) |

```{note}
The `fit.sampler` attribute provides direct access to the underlying sampler object (e.g., `nautilus.Sampler`, `dynesty.NestedSampler`, `pocomc.Sampler`, or `emcee.EnsembleSampler`), which can be useful for accessing additional diagnostics or methods specific to each sampling library. For `emcee`, additional attributes include `fit.tau` (integrated autocorrelation time per parameter) and `fit.tau_history` (convergence history).
```

(periodic-parameters)=
### Periodic parameters

Some parameters are inherently periodic. A position angle `theta`, for instance, only determines an elliptical or bar-like profile up to a rotation by $\pi$ (`theta` and `theta + \pi` describe the same shape), so a prior spanning the full period leaves "low" and "high" ill-defined right at the wrap boundary. **``socca``** tracks which parameters are periodic, and their period, on each component (e.g. `theta` on [radial profiles](./tutorial_components.md), on a `Disk`'s radial profile and on `Bridge`, and both `theta` and `rot` on [`Ellipsoid`](./tutorial_components.md), all have a period of $\pi$). Periods are expressed in the declared units of the parameter: 180 for a position angle declared in degrees with `set_units(theta="deg")`.

Adding to a model a component whose periodic parameter has a prior spanning a whole number of periods warns -- when the component is added, not later when `run()` is called:

```python
>>> from socca.models import Beta, Model
>>> from socca.priors import uniform
>>> import jax.numpy as jp
>>>
>>> comp = Beta(xc=0.00, yc=0.00, rc=1.00E-03, Ic=1.00)
>>> comp.theta = uniform(0.00, jp.pi)
>>> mod = Model(comp)
UserWarning: The comp_00_theta prior spans whole periods (3.14159 rad), so it will be treated as periodic by the nautilus, dynesty and pocomc backends. Pass periodic=[...] to run() to choose a different set, or periodic=[] to disable this.
```

This means that when the model is fitted with the `nautilus`, `dynesty`, or `pocomc` backends, the parameter is automatically detected and passed to the sampler as periodic -- telling the sampler to treat that dimension as wrapping (so, e.g., proposals near one edge of the prior range can cross over to the other edge) instead of imposing a hard boundary. Only priors spanning a whole number of periods are treated this way; a prior spanning more than one period also warns that it can make the posterior multimodal. This detection happens silently at `run()` time; the warning above, when the component is added, is the only heads-up you get about it.

To override the auto-detected set, pass `periodic=[...]` explicitly to `run()` with the parameter names, exactly as they appear in `fit.labels`:

```python
>>> fit.labels
['comp_00_xc', 'comp_00_yc', 'comp_00_theta', 'comp_00_e', 'comp_00_re']
>>> fit.run(method='nautilus', periodic=['comp_00_theta'])
>>> fit.run(method='nautilus', periodic=[])                # disable periodic sampling
```

```{note}
Integer indices into `fit.labels` are also accepted (and are what actually gets forwarded to the underlying sampler), but parameter names are recommended since they don't depend on remembering each parameter's position.
```

```{note}
This only changes how the *sampler* proposes/bounds periodic dimensions during sampling. It does not affect how results are summarized afterwards: `fit.getquantiles()`, `parameters()`, and `fit.plot.corner()` use circular-aware quantiles, and recenter posterior plots on the circular mean, for the parameters in `fit.periodic` whose prior spans a whole number of periods (the only ones whose samples can wrap), independent of what was passed to `run()`. See {ref}`Printing best-fit parameters <printing-best-fit-parameters>` below and the {ref}`Corner plot <corner-plot>` guide.
```

### Point-estimate optimization

For fast point estimates, the `'optimizer'` method runs L-BFGS-B optimization via `scipy.optimize.minimize`. By default it finds the **maximum likelihood estimate (MLE)**; setting `target='map'` adds the log-prior to the objective and finds the **maximum a posteriori (MAP)** estimate instead:

```python
>>> fit.run(method='optimizer')                   # MLE (default)
>>> fit.run(method='optimizer', target='map')     # MAP
```

```{important}
In both cases, optimization is performed in the unit hypercube: parameters are sampled from $[0,1]$ and projected onto the prior space via the inverse CDF of each prior. This bounds the search to the prior support and speeds up convergence even for MLE. When `target='map'`, the log-prior is additionally included in the objective, so the result is the mode of the full posterior rather than of the likelihood alone.
```

The key argument for this method is `pinits`, which controls the starting point of the optimization:
| Option | Description |
|:------:|-------------|
| `'median'` (default) | Start from the 50th percentile of all prior distributions (i.e., the midpoint of the unit hypercube) |
| `'random'` | Start from a random point in the unit prior hypercube |
| array-like | A custom array of initial values with one value per free parameter |

A likelihood with several local maxima calls for more than one start. With `nstarts`, the optimizer runs from `pinits` and from `nstarts - 1` random points of the unit hypercube, drawn with `seed` (which also sets `pinits='random'`), and keeps the best optimum. The starts run in parallel with `ncores` or `pool`, or across the ranks under MPI:

```python
>>> fit.run(method='optimizer', nstarts=8, seed=1, ncores=4)
```

As for the other sampling methods, additional keyword arguments accepted by `scipy.optimize.minimize` (such as `tol`, `options`, etc.) can be passed directly to the `run()` method and will be forwarded to the optimizer.

The optimization results are stored in `fit.results`, which is a `scipy.optimize.OptimizeResult` object providing access to the optimal parameters (`fit.results.x`), the final log-likelihood value (`-fit.results.fun`), and convergence information (`fit.results.success`, `fit.results.message`). The results of every start are in `fit.optima`, in order.

## Accessing and saving the best-fit model

After running the inference, the `fitter` object provides a convenient `getmodel()` method to generate model images using the best-fit or median posterior parameters:

```python
>>> # Get all model components (raw, smoothed, background)
>>> model_raw, model_smoothed, model_background = fit.getmodel()
>>>
>>> # Get only the PSF-convolved model (excluding background)
>>> model_smoothed = fit.getmodel(what='smoothed')
```

The `getmodel()` method accepts the following arguments:

| Argument | Description |
|----------|-------------|
| `what` | Which model component(s) to return (see below) |
| `component` | Which model component(s) to include in the computation (see below) |
| `usebest` | If `True` (default), use median posterior parameters; if `False`, compute median of model realizations |
| `img` | Alternative `Image` object to evaluate the model on (default: use the fitted image) |
| `doresp` | Apply the response map (default: `False`) |
| `doexp` | Apply exposure map weighting (default: `False`) |

The `what` argument controls the output:

| Option | Description |
|:------:|-------------|
| `'all'`<br>(default) | Returns a tuple of `(raw, smoothed, background)` |
| `'raw'` | Unconvolved model (excluding background) |
| `'smoothed'`<br>`'conv'`<br>`'convolved'` | PSF-convolved model (excluding background) |
| `'background'`<br>`'bkg'` | Background component only |

Multiple components can be requested as a list:

```python
>>> model_raw, model_background = fit.getmodel(what=['raw', 'background'])
```

The `component` argument allows generating the model from specific model components only, rather than the full composite model:
- `None` (default): Include all model components
- Integer: Single component position (e.g., `component=0` for the first component)
- String: Component id, i.e. its `name=` or `comp_NN` (e.g., `component='comp_00'`)
- Component object: The component instance itself
- List: Any mix of the above (e.g., `component=[0, 'halo']`)

A selection that matches no component of the model, or names the same component twice, raises an error.

```python
>>> # Get model for only the first component
>>> model_raw, model_smoothed, model_background = fit.getmodel(component=0)
>>>
>>> # Get model for specific components
>>> model_raw, model_smoothed, model_background = fit.getmodel(component=[0, 2])
```

When `usebest=True` (default), the model is computed using the weighted median of the posterior samples for each parameter. When `usebest=False`, the method instead computes the model for `nsamples` (default: 100) draws from the weighted posterior samples and returns the pixel-wise median of these model realizations. The draws use systematic resampling, so they are the same at every call and follow the weights closely; the median varies by about `1/sqrt(nsamples)` of the posterior spread of each pixel. The latter approach can be useful for capturing non-linear effects in the model, but is `nsamples` times slower.

For the optimizer method, `getmodel()` uses the optimal parameters found during optimization (`fit.results.x`), regardless of the `usebest` setting.

You can also save the best-fit model directly to a FITS file with preserved WCS information. For instance, to save the raw model:

```python
>>> fit.savemodel('raw_model.fits', what='raw')
Generating raw model
Saved to raw_model.fits
```

The `savemodel()` method accepts the same arguments as `getmodel()` (such as `what`, `component`, `usebest`, `doresp`, `doexp`), and writes the resulting model image to a FITS file with the WCS header from the input image.

```python
>>> # Save only the first component's model
>>> fit.savemodel('component_0.fits', component=0)
```

When saving a single model type, the FITS header includes a `MODEL` keyword indicating it. When saving multiple types as a list, the output is a multi-slice FITS file with header keywords `NSLICES` (total number of slices) and `SLICE1`, `SLICE2`, etc. identifying the specific model in each slice.


## Checkpointing and resuming

All sampling methods support saving the sampler state during the run, allowing interrupted runs to be resumed:

```python
>>> fit.run(checkpoint='my_fit_checkpoint')
```

For `nautilus` and `emcee`, this will save the sampler state at every step into an HDF5 file named `my_fit_checkpoint.hdf5` in the current working directory. `dynesty` saves its state to a file with the same name every 60 seconds (its `checkpoint_every` default). In the case of `pocomc`, the sampler state is saved to a directory named `my_fit_checkpoint_pocomc_dump` at regular intervals (by default, every 10 iterations).

By default, if a checkpoint file matching the provided name is found, **``socca``** will resume sampling from the last saved state. With `resume=False`, an existing checkpoint raises an error instead of being overwritten: to start a fresh run, delete it or pass another name.

```{note}
The checkpoint file format and location depend on the sampling backend. For `nautilus` and `emcee`, the sampler state is saved synchronously via an HDF5 backend. For `dynesty` and `pocomc`, states are saved at regular intervals.
```

## Bayesian model comparison

For the `nautilus`, `dynesty`, and `pocomc` sampling methods, **``socca``** can compute Bayesian model comparison statistics. Note that `emcee` does not compute evidence estimates and therefore cannot be used for performing Bayesian model comparison.

```python
>>> fit.run(getzprior=True)  # Enable prior evidence estimation
>>> ln_BayesFac_raw, sigma_eff_raw, \
... ln_BayesFac_deboost, sigma_eff_deboost = fit.bmc()

null-model comparison
=====================
ln(Bayes factor) :  1.743E+05
effective sigma  :  5.907E+02

prior deboosted
=====================
ln(Bayes factor) :  1.725E+05
effective sigma  :  5.876E+02
```

The `getzprior=True` option runs an additional sampling step to estimate the prior evidence, which is used to compute the prior-corrected Bayes factor. The output includes:
- `ln_BayesFac_raw`: Raw log Bayes factor (vs. null model)
- `sigma_eff_raw`: Effective sigma significance
- `ln_BayesFac_deboost`: Prior-deboosted log Bayes factor
- `sigma_eff_deboost`: Prior-deboosted effective sigma


## Saving and loading results

To save the complete fitting results for later analysis:

```python
>>> fit.dump('my_fit_results.pickle')
```

This serializes the entire `fit` object, including the model, data, and all sampling results, using `dill`. To reload:

```python
>>> fit = socca.load('my_fit_results.pickle')
```

Fits saved with **``socca``** 1.4.0 or earlier cannot be loaded by this version: re-run the fit, or load them with 1.4.0 (see the [migration notes](../migration.md)).

## Checking the results

(printing-best-fit-parameters)=
### Printing best-fit parameters

For a quick summary of the inferred parameters, the `parameters()` method prints the best-fit values along with their associated uncertainties (computed from the 16th and 84th percentiles of the posterior distributions). For instance, for the model in the "[Getting started](./tutorial_quickstart.md)" tutorial, you would get:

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

Both median value and uncertainties for each parameter are computed from the weighted posterior samples stored in `fit.samples` and `fit.weights`. For {ref}`periodic parameters <periodic-parameters>` (listed in `fit.periodic`), whose prior spans whole periods, these are computed with a circular-aware quantile that recenters the samples on their circular mean before taking quantiles, so a posterior straddling the wrap boundary (e.g. clustered around `theta = 0` &equiv; `theta = pi`) is still summarized correctly instead of spuriously spanning most of the period. The values are reported within the prior's range, `[low, low + period)`: with a `uniform(-pi/2, pi/2)` prior on `theta`, a posterior around 0 has a median near 0, not near `pi`.

`print(fit)` gives the whole picture in one table: every model parameter with its prior (or fixed value, or tie) and, after a run, its result, under a line on the run (the number of samples, their effective number and the log-evidence, or the optimizer starts and whether the best converged):

```python
>>> print(fit)
socca fitter: 2 component(s), 7 free parameter(s)
  results: nautilus, 15800 samples, ESS 10029, log Z = 29283.30
  parameter            prior                     value
  comp_00_xc [deg]     Uniform [19.997, 20.003]  2.0000E+01 +9.67E-07/-9.25E-07
  ...
```

#### Physical units

If the redshift of the source is known, `Model.set_cosmology` lets both outputs give the radius-like parameters (those with native unit `deg`, such as `rc`, `re` or `rt`, but not the centres `xc` and `yc`) also in proper kpc, at the angular-diameter distance of that redshift:

```python
>>> mod.set_cosmology(z=0.5)               # current cosmology: at first flat LambdaCDM, H0 = 70, Om0 = 0.3
>>> mod.set_cosmology("Planck18", z=0.5)   # or any astropy cosmology
>>> fit.parameters()
...
re    :  4.1546E-04 [+3.8632E-06/-3.8108E-06] (9.4091E+00 +8.75E-02/-8.63E-02 kpc)
```

The fitted values themselves are unchanged.

The underlying quantiles can also be retrieved directly via `fit.getquantiles()`, which returns an array of shape `(n_free_parameters, n_quantiles)` and dispatches to the same circular-aware logic per parameter:

```python
>>> fit.getquantiles(quantiles=[0.16, 0.50, 0.84])
```

```{warning}
The uncertainties reported by `parameters()` are marginal uncertainties derived from the 1D posterior distributions. For parameters with significant correlations, the full covariance structure should be examined using the corner plot or by directly analyzing `fit.samples`.
```

### Visualization

For details on the built-in plotting utilities (comparison plots, corner plots, and more), see the dedicated [Visualization](./tutorial_plotting.md) guide.
