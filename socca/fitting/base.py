"""Bayesian inference engine for astronomical image modeling."""

from functools import partial

import jax
import jax.numpy as jp
import numpy as np
import numpyro.distributions

from ..models.base import _REFIT, _support_bounds, _whole_periods
from ..models.base import _format_value
from ..models.radial import Profile
from ..data import WCSgrid
from ..plotting import Plotter

import inspect
import dill
import glob
import os
import warnings
from pathlib import Path

from astropy.io import fits

from .methods import (
    run_nautilus,
    run_dynesty,
    run_pocomc,
    run_numpyro,
    run_emcee,
    run_optimizer,
)
from .methods.utils import circular_quantile
from .methods.utils import systematic_draws
from .methods.utils import weighted_quantile

from ..pool.mpi import MPI_COMM, MPI_RANK, MPI_SIZE
from ..pool.mp import MultiPool, close_pools
from ..pool.mpi import root_only, stop_ranks


# Fitter constructor
# ========================================================
# Initialize fitter structure
# --------------------------------------------------------
class fitter:
    """
    Main inference engine for fitting astronomical models to image data.

    The fitter class orchestrates Bayesian inference using nested sampling
    (dynesty, nautilus) or MCMC (numpyro) methods. It manages likelihood
    computation, prior transformations, and sampler execution.
    """

    _run_nautilus = run_nautilus
    _run_dynesty = run_dynesty
    _run_pocomc = run_pocomc
    _run_numpyro = run_numpyro
    _run_emcee = run_emcee

    batch_size = 32
    _run_optimizer = run_optimizer

    def __init__(self, img, mod):
        """
        Initialize the fitter with an image and model.

        Sets up the fitting infrastructure by extracting noise properties,
        parameter labels, and initializing the plotting interface.

        Parameters
        ----------
        img : Image
            Image object containing the data, noise model, response function,
            and exposure map.
        mod : Model
            Model object defining the forward model, parameters, priors, and
            parameter transformations.

        Attributes
        ----------
        img : Image
            Reference to the input image object.
        mod : Model
            Reference to the input model object.
        mask : ndarray
            Boolean mask from the noise model indicating valid pixels.
        pdfnoise : callable
            Log-probability density function from the noise model.
        pdfkwarg : list of str
            Parameter names expected by the noise PDF function.
        labels : list of str
            Parameter names for the fitted parameters.
        units : list of str
            Physical units for each fitted parameter.
        plot : Plotter
            Plotting interface for visualization of results.

        Raises
        ------
        ValueError
            If the model is incomplete (e.g. a parameter set to None) or
            its ties are invalid (unknown sources, cycles).

        Notes
        -----
        The model is recorded when the fitter is created: if it changes
        afterwards, run, getmodel, parameters and plot.corner raise
        ValueError ("The model changed after this fitter was created").
        """
        self.img = img
        self.mod = mod
        self.mod._sync()
        self.mod._tieorder()
        self._modelstate = self.mod._state()

        self.img._init_noise()

        self.mask = self.img.noise.mask
        self.pdfnoise = self.img.noise.logpdf
        self.pdfkwarg = [
            key for key in inspect.signature(self.pdfnoise).parameters.keys()
        ]

        if not hasattr(self.img, "shape"):
            setattr(self.img, "shape", self.img.data.shape)
        else:
            self.img.shape = self.img.data.shape

        self.labels = [self.mod.params[idx] for idx in self.mod.paridx]
        self.units = [
            self.mod.units[self.mod.params[idx]] for idx in self.mod.paridx
        ]
        self.periodic = [
            self.mod.periodic.get(self.mod.params[idx])
            for idx in self.mod.paridx
        ]

        self.plot = Plotter(self)

        self._mask_all = bool(np.all(np.asarray(self.mask)))

        if hasattr(self.img.noise, "logpdf_pure"):
            self._noise_pure = self.img.noise.logpdf_pure
            self._noise_args = dict(self.img.noise.logpdf_args)
        else:
            self._noise_pure, self._noise_args = self.pdfnoise, {}

        self._doresp = bool(~jp.all(self.img.response == 1.00))
        self._doexp = bool(~jp.all(self.img.exposure == 1.00))

    #   Compute total model
    #   --------------------------------------------------------
    def _checkmodel(self):
        """Raise if the model changed since this fitter was created."""
        self.mod._sync()
        state = getattr(self, "_modelstate", None)
        if state is not None and not self.mod._samestate(
            state, self.mod._state()
        ):
            raise ValueError(
                "The model changed after this fitter was created: create a "
                "new fitter to use it."
            )

    def _getmodel(self, pp):
        """
        Compute the total model with response and exposure corrections.

        Automatically determines whether to apply the instrument response
        function and exposure map based on whether they deviate from unity.

        Parameters
        ----------
        pp : array_like
            Model parameters in the parameter space.

        Returns
        -------
        model_raw : ndarray
            Raw model before convolution and response application.
        model_smooth : ndarray
            Model after convolution and response/exposure corrections.
        model_background : ndarray
            Background component of the model.
        negative_flag : ndarray
            Boolean array indicating pixels with negative values.

        Notes
        -----
        Response is applied if any element of img.response differs from 1.0.
        Exposure is applied if any element of img.exposure differs from 1.0.
        """
        return self.mod._getmodel(
            self.img,
            pp,
            doresp=self._doresp,
            doexp=self._doexp,
            component=None,
        )

    def _masked(self, x):
        """Return the unmasked pixels of x as a flat vector."""
        if self._mask_all:
            return x.ravel()
        return x.at[self.mask].get()

    #   Compute log-likelihood
    #   --------------------------------------------------------
    def _log_likelihood(self, pp):
        """
        Compute the log-likelihood for given parameters.

        Evaluates the noise model's log-probability density function on
        the masked pixels. Returns negative infinity if any masked pixel
        has a negative model value, or if the result is NaN.

        Parameters
        ----------
        pp : array_like
            Model parameters in the parameter space.

        Returns
        -------
        log_likelihood : float
            Log-likelihood value. Returns -inf if negative model values
            are detected in the masked region.

        Notes
        -----
        The mask is applied to select valid pixels before computing the
        likelihood. The noise arrays, taken when the fitter is created, are
        passed to the compiled likelihood as arguments, so they are neither
        embedded in the compiled code nor duplicated in memory.
        """
        return self._log_likelihood_args(pp, self._noise_args)

    @partial(jax.jit, static_argnames=["self"])
    def _log_likelihood_args(self, pp, args):
        """Log-likelihood with the noise arrays passed as arguments."""
        xr, xs, _, neg = self._getmodel(pp)

        local_vars = {"xs": self._masked(xs), "xr": self._masked(xr)}
        pdf = self._noise_pure(
            *[local_vars[key] for key in self.pdfkwarg], **args
        )
        return jp.where(jp.any(neg == 1) | jp.isnan(pdf), -jp.inf, pdf)

    #   Prior probability distribution
    #   --------------------------------------------------------
    @partial(jax.jit, static_argnames=["self"])
    def _log_prior(self, pp):
        """
        Compute the log-prior probability for given parameters.

        Evaluates the log-prior by summing the log-probabilities from
        each parameter's individual prior distribution.

        Parameters
        ----------
        pp : dict or array_like
            Parameter values. Can be a dictionary with parameter names
            as keys, or an array-like object indexed by parameter names.

        Returns
        -------
        log_prior : float
            Total log-prior probability computed as the sum of individual
            parameter log-priors.

        Notes
        -----
        This method is JIT-compiled with JAX for performance. The prior
        is computed by summing log_prob values from each parameter's
        prior distribution defined in self.mod.priors.
        """
        prob = 0.00
        for pi, p in enumerate(pp):
            key = self.mod.params[self.mod.paridx[pi]]
            prob_ = self.mod.priors[key].log_prob(p)
            prob_ = jp.where(
                self.mod.priors[key].support.check(p), prob_, -jp.inf
            )
            prob += jp.where(jp.isfinite(prob_), prob_, -jp.inf)
        return prob

    #   Transform prior hypercube
    #   --------------------------------------------------------
    @partial(jax.jit, static_argnames=["self"])
    def _prior_transform(self, pp):
        """
        Transform unit hypercube to parameter space for nested sampling.

        Applies the inverse cumulative distribution function (quantile
        function) of each parameter's prior to transform uniform [0, 1]
        samples to the prior distribution.

        Parameters
        ----------
        pp : array_like
            Parameter values in the unit hypercube, with each element
            in the range [0, 1].

        Returns
        -------
        parameters : jax.numpy.ndarray
            Transformed parameters in the physical parameter space.

        Notes
        -----
        This method is JIT-compiled with JAX for performance. The
        transformation is used by nested sampling algorithms that
        sample from a unit hypercube and need to map to the prior.
        Each parameter's prior must implement an icdf (inverse CDF)
        method.
        """
        prior = []
        for pi, p in enumerate(pp):
            key = self.mod.params[self.mod.paridx[pi]]
            prior.append(self.mod.priors[key].icdf(p))
        return jp.array(prior)

    #   Batched evaluation
    #   --------------------------------------------------------
    @partial(jax.jit, static_argnames=["self", "name"])
    def _vmap(self, name, xx):
        return jax.vmap(getattr(self, name))(xx)

    def _batched(self, name, xx):
        """Evaluate a method on the rows of xx, vmapped in padded chunks."""
        xx = np.atleast_2d(np.asarray(xx, dtype=float))
        n, size = len(xx), self.batch_size
        rows = max(1, -(-n // size)) * size
        pad = xx[-1:] if n else np.zeros((1, xx.shape[1]))
        xx = np.concatenate([xx, np.repeat(pad, rows - n, axis=0)])
        out = [self._vmap(name, x) for x in np.split(xx, rows // size)]
        return np.concatenate([np.asarray(o) for o in out])[:n]

    def _log_likelihood_batch(self, xx):
        """Compute the log-likelihood of each row of xx."""
        return self._batched("_log_likelihood", xx)

    def _log_prior_batch(self, xx):
        """Compute the log-prior of each row of xx."""
        return self._batched("_log_prior", xx)

    def _prior_transform_batch(self, xx):
        """Transform each row of xx from the unit hypercube."""
        return self._batched("_prior_transform", xx)

    #   Resolve a periodic= entry (name or index) to a fit.labels index
    #   --------------------------------------------------------
    def _periodic_index(self, p):
        """
        Resolve one `periodic=[...]` entry to an integer index into `fit.labels`.

        Parameters
        ----------
        p : str or int
            Either a free-parameter name (as it appears in `fit.labels`,
            e.g. `'comp_00_theta'`) or an already-resolved integer index.

        Returns
        -------
        int
            The corresponding index into `fit.labels`.
        """
        if isinstance(p, str):
            try:
                return self.labels.index(p)
            except ValueError:
                raise ValueError(
                    f"'{p}' is not a free parameter of this fit. "
                    f"Available parameters: {self.labels}"
                ) from None
        return p

    #   Main sampler function
    #   --------------------------------------------------------
    def run(
        self,
        method="nautilus",
        checkpoint=None,
        resume=True,
        getzprior=False,
        **kwargs,
    ):
        """
        Execute Bayesian inference using the specified sampling method.

        Parameters
        ----------
        method : str, optional
            Sampling method: 'nautilus', 'dynesty', 'pocomc', 'numpyro',
            'emcee' or 'optimizer'. Default is 'nautilus'.
        checkpoint : str or path-like, optional
            Path to checkpoint file for saving/loading sampler state.
        resume : bool, optional
            Whether to resume from checkpoint if available. Default is True.
            If False and the checkpoint exists, raise instead of
            overwriting it.
        getzprior : bool, optional
            Whether to compute log-evidence prior normalization.
            Default is False.
        **kwargs : dict
            Additional keyword arguments passed to the sampler.

        Raises
        ------
        ValueError
            If the method is unknown, or the model changed after this
            fitter was created.
        """
        self._checkmodel()
        self.method = method

        def log_likelihood(theta):
            return self._log_likelihood(theta)

        def log_prior(theta):
            return self._log_prior(theta)

        def prior_transform(utheta):
            return self._prior_transform(utheta)

        sampler_methods = {
            "dynesty": self._run_dynesty,
            "nautilus": self._run_nautilus,
            "pocomc": self._run_pocomc,
            "optimizer": self._run_optimizer,
            "numpyro": self._run_numpyro,
            "emcee": self._run_emcee,
        }

        if self.method not in sampler_methods:
            raise ValueError(f"Unknown sampling method: {self.method}")

        for key in [
            "samples",
            "weights",
            "logw",
            "logz",
            "sampler",
            "sampler_prior",
            "results",
            "optima",
            "tau",
            "tau_history",
        ]:
            self.__dict__.pop(key, None)
        self.logz_prior = None

        found = False
        if checkpoint is not None:
            checkpoint = os.fsdecode(checkpoint)
        if isinstance(checkpoint, str):
            if self.method == "pocomc":
                stem = checkpoint.removesuffix(".hdf5").removesuffix(".h5")
                found = glob.glob(
                    os.path.join(glob.escape(f"{stem}_pocomc_dump"), "*.state")
                )
            else:
                if not checkpoint.endswith((".hdf5", ".h5")):
                    checkpoint = next(
                        (
                            f"{checkpoint}{ext}"
                            for ext in [".hdf5", ".h5"]
                            if os.path.exists(f"{checkpoint}{ext}")
                        ),
                        f"{checkpoint}.hdf5",
                    )
                found = os.path.exists(checkpoint)
        if MPI_SIZE > 1:
            # the master's view: it may create the file before a worker looks
            found = MPI_COMM.bcast(bool(found), root=0)
        if found and self.method not in ["numpyro", "optimizer"]:
            if not resume:
                raise ValueError(
                    f"The checkpoint {checkpoint} exists: resume it with "
                    "resume=True, or delete it or pass another "
                    "checkpoint to start again."
                )
            print(f"Resuming from checkpoint: {checkpoint}")

        if self.method in sampler_methods:
            local_vars = {
                "log_likelihood": log_likelihood,
                "log_prior": log_prior,
                "prior_transform": prior_transform,
                "checkpoint": checkpoint,
                "resume": resume,
                "getzprior": getzprior,
            }

            if self.method == "optimizer":
                local_vars.update({"pinits": kwargs.pop("pinits", "median")})

            sampler_params = list(
                inspect.signature(
                    sampler_methods[self.method]
                ).parameters.keys()
            )
            sampler_kwargs = {
                key: local_vars[key]
                for key in sampler_params
                if key != "kwargs" and key in local_vars
            }

            if "periodic" in kwargs:
                kwargs["periodic"] = [
                    self._periodic_index(p) for p in kwargs["periodic"]
                ]

            if "periodic" not in kwargs and self.method in (
                "nautilus",
                "dynesty",
                "pocomc",
            ):
                auto_periodic = [
                    i for i, c in enumerate(self._circular()) if c is not None
                ]
                if auto_periodic:
                    kwargs["periodic"] = auto_periodic

            # on the master, as workers wait for its verdict, or its error
            finite = None
            if MPI_RANK == 0:
                draws = np.random.default_rng(0).uniform(
                    size=(64, len(self.labels))
                )
                try:
                    finite = any(
                        np.isfinite(
                            self._log_likelihood(self._prior_transform(u))
                        )
                        for u in draws
                    )
                except Exception as error:
                    if MPI_SIZE > 1:
                        MPI_COMM.bcast(repr(error), root=0)
                    raise
            if MPI_SIZE > 1:
                finite = MPI_COMM.bcast(finite, root=0)
            if isinstance(finite, str):
                raise RuntimeError(f"The MPI master process failed: {finite}")
            if not finite:
                raise ValueError(
                    "The log-likelihood is not finite at any of 64 draws "
                    "from the prior: check the model, data and priors."
                )

            opened = len(MultiPool._open)
            try:
                sampler_methods[self.method](**sampler_kwargs, **kwargs)
            except BaseException as error:
                close_pools(opened)
                stop_ranks(error)
                raise
        else:
            raise ValueError(f"Unknown sampling method: {self.method}")

        self.logz_data = self.img.data.at[self.mask].get()
        self.logz_data = self._noise_pure(
            *[jp.zeros(self.logz_data.shape) for key in self.pdfkwarg],
            **self._noise_args,
        )
        self.logz_data = self.logz_data.sum()
        self._check_subgrid()

    @root_only
    def _check_subgrid(self):
        """
        Warn if the model grid aliases at the fit.

        The model is computed again with one more sub-pixel per side; a
        change of chi^2 > 1 warns. Cusps with a free cbox are left out.
        """
        comps = [
            c
            for c in self.mod.components
            if not (isinstance(c, Profile) and c._cusp and not c._core)
        ]
        if not comps:
            return
        sub = self.img.subgrid + 1
        # bytes per sub-pixel, with the line-of-sight cube of a Disk
        los = [
            getattr(getattr(c, "vertical", None), "losbins", 0) for c in comps
        ]
        if (80 + 40 * max(los)) * sub**2 * self.img.data.size > 2**32:
            warnings.warn(
                f"The model grid is not checked for aliasing (subgrid {sub} "
                "would need over 4 GB)."
            )
            return
        if self.method == "optimizer":
            p = self.results.parameters
        else:
            p = self.getquantiles([0.50])[:, 0]

        grid, models = self.img.grid, []
        try:
            for g in (grid, WCSgrid(self.img.hdu, subgrid=sub)):
                self.img.grid = g
                models.append(
                    self.mod._getmodel(
                        self.img, p, self._doresp, self._doexp, comps
                    )[:2]
                )
        except (MemoryError, RuntimeError) as exc:  # XLA errors included
            warnings.warn(
                f"The model grid is not checked for aliasing ({exc!r})."
            )
            return
        finally:
            self.img.grid = grid
        (r0, s0), (r1, s1) = models
        xr, xs, _, _ = self._getmodel(p)

        def loglike(dr, ds):
            local = {
                "xr": self._masked(xr + dr),
                "xs": self._masked(xs + ds),
            }
            args = [local[key] for key in self.pdfkwarg]
            return jp.sum(self._noise_pure(*args, **self._noise_args))

        # -2 x the second difference: d^T C^-1 d for a Gaussian likelihood
        dr, ds = r1 - r0, s1 - s0
        chi2 = float(
            2.00 * loglike(0.00, 0.00) - loglike(dr, ds) - loglike(-dr, -ds)
        )
        if chi2 > 1.00:
            warnings.warn(
                f"At the fit, the model changes by chi^2 = {chi2:.3g} with "
                f"subgrid {sub}: the model grid aliases, which biases the "
                "fit. Run it again with a larger subgrid of the Image."
            )

    #   Compute standard Bayesian Model Selection estimators
    #   --------------------------------------------------------
    @root_only
    def bmc(self, verbose=True):
        """
        Compute Bayesian model comparison estimators.

        Calculates the Bayes factor and effective detection significance
        for model comparison against the null model (data only). Optionally
        computes prior-deboosted values if prior evidence is available.

        Parameters
        ----------
        verbose : bool, optional
            If True, print the computed statistics. Default is True.

        Returns
        -------
        lnBF_raw : float
            Natural logarithm of the raw Bayes factor (model vs. null).
        seff_raw : float
            Effective Gaussian detection significance for raw Bayes factor,
            computed as ``sign(ln BF) * sqrt(2 * |ln BF|)``.
        lnBF_cor : float or None
            Natural logarithm of the prior-deboosted Bayes factor.
            None if prior evidence was not computed.
        seff_cor : float or None
            Effective significance for prior-deboosted Bayes factor.
            None if prior evidence was not computed.

        Warnings
        --------
        UserWarning
            If prior evidence (logz_prior) is None, warns that prior
            deboosting cannot be applied.

        Notes
        -----
        The raw Bayes factor compares the model evidence to the null
        model evidence (data-only). The prior-deboosted Bayes factor
        additionally accounts for the prior volume to avoid Occam's
        razor penalty when the prior is uninformative.

        The effective significance approximates the detection significance
        in terms of Gaussian standard deviations using the Wilks' theorem
        approximation: ``sigma_eff = sign(ln BF) * sqrt(2 * |ln BF|)``.
        """
        if self.method in ["emcee", "numpyro", "optimizer"]:
            raise ValueError(
                f"Bayesian model comparison is not applicable for {self.method} results."
            )

        lnBF_raw = self.logz - self.logz_data
        seff_raw = np.sign(lnBF_raw) * np.sqrt(2.00 * np.abs(lnBF_raw))

        if verbose:
            print("\nnull-model comparison")
            print("=" * 21)
            print(f"ln(Bayes factor) : {lnBF_raw:10.3E}")
            print(f"effective sigma  : {seff_raw:10.3E}")

        if self.logz_prior is None:
            lnBF_cor = None
            seff_cor = None
            warnings.warn(
                "Prior evidence not computed. Cannot apply prior deboosting."
            )
        else:
            lnBF_cor = lnBF_raw - self.logz_prior
            seff_cor = np.sign(lnBF_cor) * np.sqrt(2.00 * np.abs(lnBF_cor))

            if verbose:
                print("\nprior deboosted")
                print("=" * 21)
                print(f"ln(Bayes factor) : {lnBF_cor:10.3E}")
                print(f"effective sigma  : {seff_cor:10.3E}\n")

        return lnBF_raw, seff_raw, lnBF_cor, seff_cor

    def __getstate__(self):
        """Pickle without the samplers (pools, progress bars)."""
        state = self.__dict__.copy()
        for key in ["sampler", "sampler_prior"]:
            state.pop(key, None)
        return state

    #   Dump results
    #   --------------------------------------------------------
    @root_only
    def dump(self, filename):
        """
        Save the fitter object to a pickle file.

        Serializes the entire fitter object state including samples,
        weights, sampler objects, and all attributes to a file using
        dill for enhanced pickling support.

        Parameters
        ----------
        filename : str or Path
            Output file path. If the filename does not have a pickle
            extension (.pickle, .pkl, .pck), ".pickle" is appended
            automatically.

        Notes
        -----
        Uses dill instead of pickle to handle complex objects like
        JAX-compiled functions and lambda functions. The file is
        written with the highest protocol for optimal compression.

        See Also
        --------
        load : Load a fitter object from a pickle file.
        """
        odict = {key: self.__dict__[key] for key in self.__dict__.keys()}
        # ensure filename has a pickle-like suffix
        p = Path(filename)
        if p.suffix.lower() not in [".pickle", ".pkl", ".pck"]:
            filename = str(p) + ".pickle"

        with open(filename, "wb") as f:
            dill.dump(odict, f, dill.HIGHEST_PROTOCOL)

    #   Compute per-parameter posterior quantiles
    #   --------------------------------------------------------
    def getquantiles(self, quantiles=[0.16, 0.50, 0.84]):
        """
        Compute weighted posterior quantiles for each free parameter.

        Periodic parameters (`self.periodic`, e.g. a position angle
        symmetric under theta -> theta + pi) whose prior spans whole
        periods, so that samples can wrap, use `circular_quantile`, with
        results in [low, low + period) of the prior; all other parameters
        use an ordinary weighted quantile.

        Parameters
        ----------
        quantiles : array_like, optional
            Quantiles to compute, in [0, 1]. Default is [0.16, 0.50, 0.84].

        Returns
        -------
        ndarray
            Array of shape (n_free_parameters, len(quantiles)), in the
            same parameter order as `self.labels`/`self.periodic`.
        """
        return np.array(
            [
                circular_quantile(
                    samp, self.weights, circ[0], quantiles, circ[1]
                )
                if circ is not None
                else weighted_quantile(samp, quantiles, self.weights)
                for circ, samp in zip(self._circular(), self.samples.T)
            ]
        )

    def _circular(self):
        """(period, prior low) of parameters whose samples can wrap, else None.

        Only priors spanning whole periods wrap onto equivalent values.
        """
        out = []
        for period, label in zip(self.periodic, self.labels):
            prior = self.mod.priors[label]
            if period is None or not isinstance(
                prior, numpyro.distributions.Distribution
            ):
                out.append(None)
                continue
            low, high = _support_bounds(prior)
            out.append(
                (period, low) if _whole_periods(low, high, period) else None
            )
        return out

    #   Generate best-fit/median model
    #   --------------------------------------------------------
    def getmodel(
        self,
        what="all",
        component=None,
        usebest=True,
        img=None,
        doresp=False,
        doexp=False,
        nsamples=100,
    ):
        """
        Generate best-fit or median model from sampling results.

        Computes model realizations using either the weighted median
        parameters or by marginalizing over all posterior samples.

        Parameters
        ----------
        what : str or list of str, optional
            Which model component(s) to return. Options include:

            - "all" : return all components (raw, smooth, background)
            - "raw" : raw model before convolution
            - "smo"/"smooth"/"smoothed"/"conv"/"convolved" : model after
              PSF convolution
            - "bkg"/"background" : background component

            Default is "all".
        component : None, str, int, Component, or list of these, optional
            Model component(s) to include in the computation:

            - None: all components (default)
            - str: a component id, its ``name=`` or ``comp_NN``
            - int: a position in the model (e.g., 0 for the first)
            - Component: a component of the model, matched by identity
            - list: several of the above

            This is useful for generating images of individual model
            components.
        usebest : bool, optional
            If True, compute model at weighted median parameters.
            If False, compute the pixel-wise median of the models of
            `nsamples` posterior draws. Default is True.
        img : Image, optional
            Image object to use for model computation. If None, uses
            self.img. Default is None.
        doresp : bool, optional
            Whether to apply instrument response. Default is False.
        doexp : bool, optional
            Whether to apply exposure map. Default is False.
        nsamples : int, optional
            Number of posterior draws with usebest=False, taken by
            systematic resampling of the weighted samples (the same for
            every call). Default is 100.

        Returns
        -------
        model_raw : ndarray
            Raw model before convolution. Returned if "all" or "raw"
            is requested.
        model_smooth : ndarray
            Model after convolution and background subtraction. Returned
            if "all" or a smoothed variant is requested.
        model_background : ndarray
            Background component. Returned if "all" or "bkg" is requested.

        Raises
        ------
        ValueError
            If an unknown model component name is provided in `what`, if
            `nsamples` is below 1 with usebest=False, if
            `component` matches no component of the model or names one
            twice, or if the model changed after this fitter was created.

        Notes
        -----
        For optimizer results, only usebest=True mode is supported.
        The weighted median uses importance weights for nested sampling
        results. With usebest=False, the median of the drawn models varies
        by about 1/sqrt(nsamples) of the posterior spread of each pixel.

        Examples
        --------
        >>> # Get full model with all components
        >>> mraw, msmo, mbkg = fit.getmodel()
        >>> # Get only the first component
        >>> mraw, msmo, mbkg = fit.getmodel(component=0)
        >>> # Get specific components by name
        >>> mraw, msmo, mbkg = fit.getmodel(component=['comp_00', 'comp_02'])
        """
        name_map = {
            "raw": "raw",
            "smo": "smoothed",
            "smooth": "smoothed",
            "smoothed": "smoothed",
            "conv": "convolved",
            "convolved": "convolved",
            "bkg": "background",
            "background": "background",
            "all": "all",
        }

        if MPI_RANK == 0:
            if isinstance(what, str):
                label = name_map.get(what.lower(), what)
                print(f"Generating {label} model")
            else:
                labels = [name_map.get(w.lower(), w) for w in what]
                if len(labels) == 2:
                    print(f"Generating {' and '.join(labels)} models")
                else:
                    print(
                        f"Generating {', '.join(labels[:-1])} and {labels[-1]} models"
                    )

        self._checkmodel()
        im = self.img if img is None else img
        names = [what] if isinstance(what, str) else what
        raw = (
            any(w.lower() in ["raw", "all"] for w in names)
            and im.psf is not None
            and any(getattr(c, "_core", False) for c in self.mod.components)
        )

        def gm(pp):
            args = (im, pp, doresp, doexp)
            mraw, msmo, mbkg, mneg = self.mod._getmodel(*args, component)
            if raw:  # cusps sampled, without the core term
                mraw = self.mod._getmodel(*args, component, core=False)[0]
            return mraw, msmo, mbkg, mneg

        if self.method == "optimizer":
            mraw, msmo, mbkg, _ = gm(self.results.parameters)
            msmo = msmo - mbkg
        else:
            if usebest:
                p = self.getquantiles([0.50])[:, 0]
                mraw, msmo, mbkg, _ = gm(p)
                msmo = msmo - mbkg
            else:
                if nsamples < 1:
                    raise ValueError(
                        f"nsamples is {nsamples}: draw at least one."
                    )
                maps = [[], [], []]
                for i in systematic_draws(self.weights, nsamples):
                    mraw_, msmo_, mbkg_, _ = gm(self.samples[i])
                    for out, m in zip(maps, [mraw_, msmo_ - mbkg_, mbkg_]):
                        out.append(np.asarray(m))
                mraw, msmo, mbkg = [np.median(m, axis=0) for m in maps]

        if isinstance(what, str):
            if what.lower() == "all":
                return mraw, msmo, mbkg
            else:
                what = [what]

        mout = []
        for w in what:
            if w.lower() in ["raw"]:
                mout.append(mraw)
            elif w.lower() in [
                "smo",
                "smooth",
                "smoothed",
                "conv",
                "convolved",
            ]:
                mout.append(msmo)
            elif w.lower() in ["bkg", "background"]:
                mout.append(mbkg)
            else:
                raise ValueError(f"Unknown model component: {w}")

        return mout if len(mout) > 1 else mout[0]

    #   Save best-fit/median model to file
    #   --------------------------------------------------------
    @root_only
    def savemodel(self, name, component=None, **kwargs):
        """
        Save best-fit or median model to a FITS file.

        Generates a model image using `getmodel()` and writes it to a
        FITS file with the WCS header from the input image preserved.

        Parameters
        ----------
        name : str or Path
            Output FITS filename. The '.fits' extension is added
            automatically if not present.
        component : None, str, int, Component, or list of these, optional
            Model component(s) to include in the saved image:

            - None: all components (default)
            - str: a component id, its ``name=`` or ``comp_NN``
            - int: a position in the model (e.g., 0 for the first)
            - Component: a component of the model, matched by identity
            - list: several of the above

            This is useful for saving images of individual model
            components.
        **kwargs : dict
            Additional keyword arguments passed to `getmodel()`.
            Common options include:

            - what : str, optional
                Model component to save. Default is 'convolved'.
                Options: 'raw', 'convolved'/'smoothed', 'background'.
            - usebest : bool, optional
                If True (default), use weighted median parameters.
                If False, compute median of model realizations.
            - doresp : bool, optional
                Apply response correction. Default is False.
            - doexp : bool, optional
                Apply exposure map. Default is False.

        Raises
        ------
        ValueError
            If `component` matches no component of the model or names one
            twice, or if the model changed after this fitter was created.

        See Also
        --------
        getmodel : Generate model images from posterior samples.
        dump : Save entire fitter object to pickle file.

        Examples
        --------
        >>> # Save the PSF-convolved model
        >>> fit.savemodel('best_fit_model.fits')
        >>>
        >>> # Save the raw (unconvolved) model
        >>> fit.savemodel('raw_model.fits', what='raw')
        >>>
        >>> # Save model computed by marginalizing over samples
        >>> fit.savemodel('median_model.fits', usebest=False)
        >>>
        >>> # Save multiple components as a multi-slice FITS
        >>> fit.savemodel('all_components.fits', what=['raw', 'convolved'])
        >>>
        >>> # Save only the first component
        >>> fit.savemodel('component_0.fits', component=0)
        """
        what = kwargs.pop("what", "convolved")
        mod = self.getmodel(what=what, component=component, **kwargs)

        # Normalize component names for header
        name_map = {
            "raw": "raw",
            "smo": "smoothed",
            "smooth": "smoothed",
            "smoothed": "smoothed",
            "conv": "convolved",
            "convolved": "convolved",
            "bkg": "background",
            "background": "background",
            "all": "all",
        }

        header = self.img.wcs.to_header(relax=True)

        if isinstance(what, list):
            data = np.array([np.array(m) for m in mod])
            header["NSLICES"] = (len(what), "Number of model slices")
            for i, w in enumerate(what):
                label = name_map.get(w.lower(), w)
                header[f"SLICE{i + 1}"] = (
                    label,
                    f"Model component in slice {i}",
                )
        else:
            data = np.array(mod)
            label = name_map.get(what.lower(), what)
            header["MODEL"] = (label, "Model component")

        hdu = fits.PrimaryHDU(data=data, header=header)
        hdu.writeto(name, overwrite=True)
        print(f"Saved to {name}")

    #   Print best-fit parameters
    #   --------------------------------------------------------
    def _intervals(self):
        """Median and the distances to the 84th and 16th percentiles."""
        out = []
        for (p16, p50, p84), circ in zip(
            self.getquantiles([0.16, 0.50, 0.84]), self._circular()
        ):
            upper, lower = p84 - p50, p50 - p16
            if circ is not None:
                half = circ[0] / 2.00
                upper = (upper + half) % circ[0] - half
                lower = (lower + half) % circ[0] - half
            out.append((p50, upper, lower))
        return out

    def _kpc(self, label, value, upper=None, lower=None):
        """Format a radius-like result in proper kpc at the model redshift, or ''."""
        factor = self.mod._kpc(label)
        if factor is None:
            return ""
        if upper is None:
            return f" ({value * factor:.4E} kpc)"
        return (
            f" ({value * factor:.4E} "
            f"+{upper * factor:.2E}/-{lower * factor:.2E} kpc)"
        )

    def __repr__(self):
        """Table of the parameters, their priors and the last results."""
        results = getattr(self, "results", None)
        samples = getattr(self, "samples", None)
        head, values = None, {}
        if getattr(self, "method", None) == "optimizer" and results:
            optima = getattr(self, "optima", [results])
            status = "converged" if results.success else "not converged"
            head = f"optimizer, best of {len(optima)} start(s), {status}"
            values = {
                label: f"{value:.4E}" + self._kpc(label, value)
                for label, value in zip(self.labels, results.parameters)
            }
        elif samples is not None:
            weights = np.asarray(self.weights, dtype=float)
            ess = weights.sum() ** 2 / (weights**2).sum()
            head = f"{self.method}, {len(samples)} samples, ESS {ess:.0f}"
            if getattr(self, "logz", None) is not None:
                head += f", log Z = {float(self.logz):.2f}"
            values = {
                label: f"{p50:.4E} +{upper:.2E}/-{lower:.2E}"
                + self._kpc(label, p50, upper, lower)
                for label, (p50, upper, lower) in zip(
                    self.labels, self._intervals()
                )
            }

        rows = [("parameter", "prior", "value" if values else "")]
        for key in self.mod.params:
            unit = self.mod.units[key]
            prior = _format_value(self.mod.priors[key], self.mod._source_label)
            rows.append(
                (
                    f"{key} [{unit}]" if unit else key,
                    prior,
                    values.get(key, ""),
                )
            )
        width = [max(len(row[i]) for row in rows) for i in range(2)]
        lines = [
            f"socca fitter: {len(self.mod.type)} component(s), "
            f"{len(self.labels)} free parameter(s)"
        ]
        if head is not None:
            lines.append(f"  results: {head}")
        lines += [
            f"  {name:<{width[0]}}  {prior:<{width[1]}}  {value}".rstrip()
            for name, prior, value in rows
        ]
        return "\n".join(lines)

    @root_only
    def parameters(self):
        """
        Print best-fit parameters with uncertainties.

        Computes and prints the weighted median (50th percentile) and
        asymmetric uncertainties (16th and 84th percentiles) for each
        fitted parameter, grouped by model component.

        The output format is::

            Type (id)
            ---------
            param : best-fit [+upper/-lower]

        where upper = 84th percentile - median and lower = median - 16th
        percentile. With a model redshift (``Model.set_cosmology``), radius-like
        parameters are followed by their values in proper kpc.

        Notes
        -----
        Requires that the sampler has been run and samples are available.
        Uses importance weights for nested sampling results.
        """
        self._checkmodel()
        print("\nBest-fit parameters")
        print("=" * 40)

        intervals = None if self.method == "optimizer" else self._intervals()

        # Group parameters by component
        components = {}
        for pi, label in enumerate(self.labels):
            owner = self.mod._owner[self.mod.params.index(label)]
            prefix = self.mod._prefix[owner]
            title = f"{self.mod.type[owner]} ({prefix})"
            components.setdefault(title, []).append(
                (pi, label[len(prefix) + 1 :])
            )

        # Print grouped by component
        for comp, params in components.items():
            print(f"\n{comp}")
            print("-" * len(comp))

            # Find max param name length for alignment
            max_len = max(len(p[1]) for p in params)

            for pi, param in params:
                label = self.labels[pi]
                if self.method == "optimizer":
                    value = self.results.parameters[pi]
                    print(
                        f"{param:<{max_len}} : {value:11.4E}"
                        + self._kpc(label, value)
                    )
                else:
                    p50, upper, lower = intervals[pi]
                    print(
                        f"{param:<{max_len}} : {p50:11.4E} [+{upper:10.4E}/-{lower:10.4E}]"
                        + self._kpc(label, p50, upper, lower)
                    )


#   Load results
#   --------------------------------------------------------
def load(filename):
    """
    Load a fitter object from a pickle file.

    Deserializes a previously saved fitter object, restoring all
    samples, weights, sampler objects, and attributes.

    Parameters
    ----------
    filename : str or Path
        Path to the pickle file created by fitter.dump().

    Returns
    -------
    fit : fitter
        Restored fitter object with all attributes and state.

    Raises
    ------
    ValueError
        If the pickle was saved by socca 1.4.0 or earlier (e.g. its model,
        or a removed LogPowerLaw prior), which this version cannot load.
        Other unpickling errors are raised as they are.

    Notes
    -----
    Uses dill for deserialization to handle complex objects like
    JAX-compiled functions. The loaded fitter object is fully
    functional and can be used for plotting, model generation,
    and further analysis.

    See Also
    --------
    fitter.dump : Save a fitter object to a pickle file.

    Examples
    --------
    >>> fit = load('results.pickle')
    >>> mraw, msmo, mbkg = fit.getmodel()
    """
    with open(filename, "rb") as f:
        try:
            odict = dill.load(f)
        except (AttributeError, ImportError) as err:
            if "socca" not in str(err):
                raise
            # pickles of socca 1.4.0 can name what this version removed
            raise ValueError(
                f"Could not load {filename} ({type(err).__name__}: {err}). "
                f"If it was saved by socca 1.4.0 or earlier, {_REFIT}"
            ) from err
    fit = fitter(img=odict["img"], mod=odict["mod"])
    for key in odict.keys():
        fit.__dict__[key] = odict[key]
    return fit
