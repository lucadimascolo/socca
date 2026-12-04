"""L-BFGS-B MLE and MAP optimization backend."""

import scipy.optimize

import jax
import jax.numpy as jp
import numpy as np

import inspect

from ...pool import mp
from ...pool.mp import MultiPool
from ...pool.mpi import MPI_SIZE, MPIPool
from ...pool.mpi import receive_results, send_results
from .utils import get_pool, warn_unused


class _StartTag:
    """Picklable proxy for the optimization of one start, like FunctionTag."""

    _func = None  # set on every MPI rank; loky workers use mp._POOL_FUNC

    def __call__(self, x0):  # noqa: D102
        return (_StartTag._func or mp._POOL_FUNC)(x0)

    def __reduce__(self):  # noqa: D105
        return (_StartTag, ())


#   Fitting method - optimizer
#   --------------------------------------------------------
def run_optimizer(self, pinits, **kwargs):
    """
    Run maximum likelihood optimization using scipy.optimize.

    Finds the maximum likelihood estimate (MLE) or maximum a
    posteriori (MAP) estimate using L-BFGS-B optimization with
    automatic differentiation via JAX.

    Parameters
    ----------
    pinits : array_like, str
        Initial parameter values. Can be:

        - array_like : specific initial values in parameter space
            (will be transformed to unit hypercube internally)
        - "median" : start from the median of each prior (0.5 in
            unit hypercube)
        - "random" : start from random values in unit hypercube
    **kwargs : dict
        Additional keyword arguments. Optimizer-specific options:

        - nstarts : int, number of starts (default: 1): ``pinits``, then
            ``nstarts - 1`` random draws from the prior; the best
            optimum is kept
        - seed : int, seed of the random starts (default: None)
        - ncores / pool : run the starts in parallel, on ``ncores``
            processes or a pool with a ``map`` method; under MPI the
            starts are spread over the ranks

        - target : str, ``'mle'`` (default) or ``'map'``. Whether to
            maximize the likelihood alone (MLE) or the full posterior
            log-likelihood + log-prior (MAP).
        - tol : float, tolerance for termination
        - debug_nans : bool, raise on NaNs during the optimisation
            (default: False)
        - options : dict, solver-specific options passed to
            scipy.optimize.minimize

    Attributes Set
    --------------
    results : scipy.optimize.OptimizeResult
        Optimization result object of the best start, containing:

        - x : optimal parameters in unit hypercube
        - fun : negative log-likelihood at optimum
        - success : whether optimization succeeded
        - message : description of termination cause
        - parameters : optimal parameters
    optima : list of scipy.optimize.OptimizeResult
        The results of every start, in order.

    Raises
    ------
    ValueError
        If pinits is a string other than "median" or "random".

    Notes
    -----
    The optimization is performed in the unit hypercube space
    with bounds [0, 1] for each parameter. The objective function
    is the negative log-likelihood, and gradients are computed
    automatically using JAX. The L-BFGS-B method is used for
    box-constrained optimization.

    References
    ----------
    Byrd, R. H,, Lu, P., Nocedal, J., SIAM J. Sci. Statist. Comput 16, 1190 (1995)
    Zhu, C., Byrd, R. H., Nocedal, J. TOMS, 23, 550 (1997)
    scipy.optimize.minimize documentation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
    L-BFGS-B documentation: https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html#optimize-minimize-lbfgsb

    """
    nstarts = kwargs.pop("nstarts", 1)
    if not isinstance(nstarts, (int, np.integer)) or nstarts < 1:
        raise ValueError("nstarts must be a positive integer.")
    rng = np.random.default_rng(kwargs.pop("seed", None))

    pool, ncores = get_pool(kwargs)

    debug_nans = kwargs.pop("debug_nans", False)

    target = kwargs.pop("target", "mle")
    if target not in ("mle", "map"):
        raise ValueError("target must be 'mle' or 'map'.")

    opt_kwargs = {}
    for key in inspect.signature(scipy.optimize.minimize).parameters.keys():
        if key not in ["fun", "x0", "jac", "bounds", "method"]:
            if key in kwargs:
                opt_kwargs[key] = kwargs.pop(key)
    warn_unused(kwargs, "optimizer")

    def _opt_prior(pp):
        return jp.array(self._prior_transform(pp))

    def _opt_func(pp):
        pars = _opt_prior(pp)
        ll = self._log_likelihood(pars)
        lp = self._log_prior(pars) if target == "map" else 0.0
        logobj = ll + lp
        return jp.where(
            jp.isfinite(logobj), -logobj, jp.finfo(pp.dtype).max / 2
        )

    nans = bool(debug_nans or jax.config.jax_debug_nans)
    # compiled on first use: a jitted function does not pickle to workers
    compiled = []

    def opt_func_jac(pp):
        if not compiled:
            compiled.append(jax.jit(jax.value_and_grad(_opt_func)))
        val, grad = compiled[0](pp)
        grad = jp.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        return val, grad

    eps = 1e-6
    bounds = [(eps, 1.00 - eps) for _ in self.mod.paridx]

    def optimize(x0):
        with jax.debug_nans(nans):
            return scipy.optimize.minimize(
                fun=opt_func_jac,
                x0=x0,
                jac=True,
                bounds=bounds,
                method="L-BFGS-B",
                **opt_kwargs,
            )

    if isinstance(pinits, (list, tuple, np.ndarray, jp.ndarray)):
        pinits = jp.asarray(pinits)
        for pi, p in enumerate(pinits):
            key = self.mod.params[self.mod.paridx[pi]]
            pinits = pinits.at[pi].set(self.mod.priors[key].cdf(p))
    elif pinits == "median":
        pinits = jp.full(len(self.mod.paridx), 0.50)
    elif pinits == "random":
        pinits = jp.asarray(rng.uniform(size=len(self.mod.paridx)))
    else:
        raise ValueError(
            "Unknown pinits option. Use 'median', 'random', "
            "or provide an array-like object of initial values."
        )
    starts = [np.asarray(pinits)]
    starts += list(rng.uniform(size=(nstarts - 1, len(self.mod.paridx))))

    runner = optimize
    if MPI_SIZE > 1:
        _StartTag._func = optimize
        pool, runner = MPIPool(), _StartTag()
        if not pool.is_master():
            pool.wait()
            receive_results(self)
            return
    elif ncores is not None:
        pool, runner = MultiPool(ncores, optimize), _StartTag()

    if pool is None:
        self.optima = [runner(x0) for x0 in starts]
    else:
        self.optima = list(pool.map(runner, starts))
        if ncores is not None or MPI_SIZE > 1:
            pool.close()

    self.results = min(self.optima, key=lambda r: (not r.success, r.fun))
    self.results.parameters = np.array(self._prior_transform(self.results.x))

    if MPI_SIZE > 1:
        send_results(self, ["results", "optima"])
