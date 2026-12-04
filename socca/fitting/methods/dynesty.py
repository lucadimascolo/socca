"""Dynesty nested sampling backend."""

import dill

import dynesty
import dynesty.utils

dynesty.utils.pickle_module = dill

import inspect
import numpy as np
import os

from ...pool.mpi import FunctionTag, MPIPool, TransformTag
from ...pool.mpi import MPI_RANK, MPI_SIZE
from ...pool.mpi import receive_results, send_results

from ...pool.mp import MultiPool

from .utils import check_resume, warn_unused


#   Fitting method - Dynesty sampler
#   --------------------------------------------------------
def run_dynesty(
    self,
    log_likelihood,
    log_prior,
    prior_transform,
    checkpoint,
    resume,
    getzprior,
    **kwargs,
):
    """
    Run nested sampling using the Dynesty sampler.

    Performs Bayesian parameter estimation using nested sampling
    via the Dynesty package. Supports checkpointing, resuming,
    and optional prior evidence computation.

    Parameters
    ----------
    log_likelihood : callable
        Function that computes the log-likelihood given parameters.
    log_prior : callable
        Function that computes the log-prior given parameters.
    prior_transform : callable
        Function that transforms unit hypercube to parameter space.
    checkpoint : str or None
        Path to checkpoint file for saving/resuming the sampler state.
        If None, no checkpointing is performed.
    resume : bool
        If True and checkpoint file exists, resume from saved state.
        A finished run continues until it meets the new stopping
        criteria; maxiter and maxcall count from the resume.
    getzprior : bool
        If True, run a second nested sampling to estimate the prior
        evidence for Bayesian model comparison with prior deboosting.
    **kwargs : dict
        Additional keyword arguments passed to dynesty.NestedSampler
        and its run_nested method. Common options include:

        - nlive : int, number of live points (default: 1000)
        - dlogz : float, stopping criterion (default: 0.01)
        - seed : int, random seed, used unless rstate is given
          (default: None)

    Attributes Set
    --------------
    sampler : dynesty.NestedSampler
        The main Dynesty sampler object.
    samples : ndarray
        Posterior samples from nested sampling.
    weights : ndarray
        Importance weights for each sample.
    logz : float
        Log-evidence (marginal likelihood) estimate.
    sampler_prior : dynesty.NestedSampler or None
        Prior sampler object if getzprior=True, else None.
    logz_prior : float or None
        Prior evidence if getzprior=True, else None.

    Notes
    -----
    The method automatically extracts valid kwargs for NestedSampler
    and run_nested based on their function signatures.

    References
    ----------
    Speagle, J. S., MNRAS, 493, 3132 (2020)
    Dynesty documentation: https://dynesty.readthedocs.io/en/v3.0.0/
    """
    if checkpoint is None:
        resume = False

    ndims = len(self.mod.paridx)
    loglike = log_likelihood

    nlive = kwargs.pop("nlive", 1000)
    dlogz = kwargs.pop("dlogz", 0.01)

    if "ncores" in kwargs and "pool" in kwargs:
        raise ValueError("Cannot specify both 'ncores' and 'pool' arguments.")

    pool = None
    for key in ["ncores", "pool"]:
        pool = kwargs.pop(key, pool)

    ncores = None
    if isinstance(pool, int):
        ncores = pool
        pool = None

    sampler_kwargs = {}
    for key in inspect.signature(dynesty.NestedSampler).parameters.keys():
        if key not in [
            "loglikelihood",
            "prior_transform",
            "ndim",
            "nlive",
            "pool",
        ]:
            if key in kwargs:
                sampler_kwargs[key] = kwargs.pop(key)

    run_kwargs = {}
    for key in inspect.signature(
        dynesty.NestedSampler.run_nested
    ).parameters.keys():
        if key not in ["dlogz", "checkpoint_file", "resume"]:
            if key in kwargs:
                run_kwargs[key] = kwargs.pop(key)
    seed = kwargs.pop("seed", None)
    sampler_kwargs.setdefault("rstate", np.random.default_rng(seed))
    warn_unused(kwargs, "dynesty")

    if MPI_SIZE > 1:
        if MPI_RANK == 0:
            print(
                "\nDynesty might not benefit from MPI "
                "parallelization due to its sequential "
                "point proposal.\nConsider using "
                "method='nautilus' for MPI runs."
            )

        FunctionTag._func = log_likelihood
        TransformTag._func = prior_transform

        pool = MPIPool()

        if not pool.is_master():
            pool.wait()

            receive_results(self)
            return

    if ncores is not None and pool is None:
        pool = MultiPool(ncores, log_likelihood, prior_transform)

    print("\n* Running the main sampling step")
    transform = prior_transform
    if isinstance(pool, MPIPool):
        log_likelihood, transform = FunctionTag(), TransformTag()
    elif isinstance(pool, MultiPool):
        log_likelihood = pool.likelihood
        transform = pool.transform or prior_transform

    if not resume or not os.path.exists(checkpoint):
        sampler = dynesty.NestedSampler(
            loglikelihood=log_likelihood,
            prior_transform=transform,
            ndim=ndims,
            nlive=nlive,
            pool=pool,
            **sampler_kwargs,
        )
        sampler.run_nested(
            dlogz=dlogz, checkpoint_file=checkpoint, **run_kwargs
        )
    else:
        sampler = dynesty.NestedSampler.restore(checkpoint, pool=pool)
        check_resume(
            checkpoint, prior_transform, sampler.live_u, sampler.live_v
        )
        check_resume(checkpoint, loglike, sampler.live_v, sampler.live_logl)
        sampler.loglikelihood.loglikelihood.func = log_likelihood
        sampler.prior_transform.func = transform
        sampler.queue_size = sampler_kwargs.get("queue_size") or (
            pool.size if pool is not None else 1
        )
        if sampler.added_live:
            sampler._remove_live_points()
        sampler.run_nested(
            dlogz=dlogz, checkpoint_file=checkpoint, resume=True, **run_kwargs
        )

    results = sampler.results

    self.samples = results["samples"].copy()
    self.weights = results.importance_weights().copy()
    self.logw = results["logwt"].copy()
    self.logz = results["logz"][-1]

    if getzprior:
        print("\n* Sampling the prior probability")
        sampler_prior = dynesty.NestedSampler(
            log_prior,
            prior_transform,
            ndim=ndims,
            nlive=nlive,
            **sampler_kwargs,
        )
        sampler_prior.run_nested(dlogz=dlogz)
        self.logz_prior = sampler_prior.results["logz"][-1]
    else:
        self.logz_prior = None

    if ncores is not None or MPI_SIZE > 1:
        pool.close()

    if MPI_SIZE > 1:
        send_results(self)
