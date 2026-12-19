# Parallelization

**``socca``** supports parallel likelihood evaluation to speed up sampling runs. Two parallelization modes are available: **multi-process** parallelization on a single machine, and **MPI-based** distributed parallelization across multiple nodes. Both modes are supported by the `nautilus`, `dynesty`, `pocomc` and `emcee` sampling backends.

```{important}
Parallelization is most beneficial when the likelihood evaluation is computationally expensive (e.g., involving large images, complex models, or PSF convolution on fine grids). If the likelihood is fast to evaluate, the overhead of inter-process communication can outweigh the speedup, resulting in *slower* runs than serial execution. This is especially true for `dynesty` and `pocomc`, where the sampler frequently synchronizes with the worker pool. `nautilus` is less affected due to its batch-oriented point proposal, but even in that case the gains diminish for cheap likelihoods, resulting in a sub-linear scaling with the number of processes/cores. 

As a rule of thumb, parallelization pays off when a single likelihood call takes at least a few milliseconds.
```

## Multi-process parallelization

The simplest way to parallelize a sampling run is to pass the `ncores` argument to the `run()` method. This spawns a pool of worker processes on the local machine, each evaluating the likelihood function independently:

```python
>>> fit = socca.fitter(img=img, mod=mod)
>>> fit.run(method='nautilus', ncores=4)
```

Under the hood, this creates a `MultiPool` from `socca.pool.mp`, using [loky](https://loky.readthedocs.io/) for robust process management. Workers do not re-import `__main__`, so no `if __name__ == "__main__":` guard _should_ be needed in user scripts.

The `ncores` argument is accepted by all four samplers, and by the optimizer, which runs its starts (`nstarts`) in parallel:

```python
>>> fit.run(method='nautilus', ncores=4)
>>> fit.run(method='dynesty', ncores=4, nlive=500)
>>> fit.run(method='pocomc', ncores=4)
>>> fit.run(method='emcee', ncores=4)
>>> fit.run(method='optimizer', ncores=4, nstarts=8)
```

Alternatively, you can pass a pre-built pool object via the `pool` argument. An integer value for `pool` is treated identically to `ncores`:

```python
>>> fit.run(method='nautilus', pool=4)  # equivalent to ncores=4
```

Please note that specifying `ncores` and `pool` at the same time will raise a `ValueError`. With `ncores=1` the likelihood runs in the main process, without a pool.

On Linux, each worker is pinned to its own share of whole cores, with the performance cores of a hybrid CPU spread evenly; with more workers than cores, to one CPU each. With JAX running on a GPU, `ncores` raises an error, since every worker would open the same device: use `ncores=1`, or set `JAX_PLATFORMS=cpu` before starting Python.

Under an MPI launcher on Linux, ranks keep the CPUs the launcher bound them to (e.g. `--bind-to core`); ranks that share their CPUs (no binding) take their own share of the cores each. With a CUDA build of JAX and several GPUs visible on a node, each rank keeps the GPU of its local rank, and more ranks than GPUs raises an error.


## MPI parallelization

For distributed computing across multiple nodes (e.g., on HPC clusters), **``socca``** supports MPI-based parallelization via [mpi4py](https://mpi4py.readthedocs.io/). MPI parallelization is activated automatically when the script is launched with `mpirun` or `mpiexec`:

```bash
mpirun -np 8 python my_fit_script.py
```

No changes to the Python script are required. **``socca``** detects the MPI environment by checking for standard environment variables set by common MPI launchers (Open MPI, MPICH, Intel MPI, PMIx, SLURM); without them, `mpi4py` is not imported and MPI is never initialised. Set `SOCCA_MPI=1` to force MPI on under another launcher, or `SOCCA_MPI=0` to turn it off. When multiple MPI ranks are detected, an `MPIPool` is created automatically and the likelihood evaluation is distributed across all ranks. The ranks are the workers: `ncores` raises a `ValueError` under MPI. An error that rank 0 does not catch, inside or outside `fit.run`, prints its traceback and ends every rank, rather than leaving the others waiting.

The rank-0 process (master) drives the sampler, while worker ranks enter a loop that receives batches of likelihood evaluations. After sampling completes, the results (`samples`, `weights`, `logw`, `logz`, `logz_prior`) are broadcast to all ranks.

### Installing MPI support

MPI support requires `mpi4py`:

```bash
pip install mpi4py
```

If `mpi4py` is not installed but the process is launched under an MPI environment, **``socca``** will raise an `ImportError` with installation instructions.

### Sampler compatibility

While all four samplers support MPI, `nautilus` is the recommended choice for distributed runs. Dynesty's sequential point proposal does not benefit as much from MPI parallelization, and a warning is printed when this combination is detected:

```
Dynesty might not benefit from MPI parallelization due to its sequential
point proposal. Consider using method='nautilus' for MPI runs.
```

## JAX vectorization

For `nautilus`, `pocomc` and `emcee`, `vectorize=True` evaluates each batch of points the sampler proposes at once, with `jax.vmap`, instead of one likelihood call per point:

```python
>>> fit.run(method='nautilus', vectorize=True)
```

The points are evaluated in chunks of `batch_size` points (padded, so the likelihood compiles once), which by default hold the whole batch, or each worker's share of it; pass `batch_size=` to `fit.run` to change it. It pays off for models that are costly per call, such as `gNFW` (about 30 times faster per point on one CPU core, for a 128×128 image), and makes little difference for `Sersic`. Seeded runs give the same results as without `vectorize`.

`vectorize=True` can be combined with `ncores` and with MPI: each batch is then split across the workers, and each worker evaluates its share at once. It cannot be combined with a `pool` object; `dynesty` ignores it, with a warning.

## NumPyro NUTS

The `numpyro` backend does not support MPI parallelization (an error is raised if attempted). However, the `ncores` or `pool` arguments set the number of MCMC chains. On the CPU, the chains run in parallel only if JAX has as many devices, which `numpyro.set_host_device_count` sets before the first JAX computation (before or after importing `socca`); otherwise they run one after the other:

```python
>>> import numpyro
>>> numpyro.set_host_device_count(4)
>>> fit.run(method='numpyro', ncores=4)  # runs 4 chains in parallel
```

## MPI-safe post-processing

When running under MPI, several post-processing methods are restricted to rank 0 to avoid redundant output or file conflicts. These include `parameters()`, `dump()`, `savemodel()`, and `bmc()`. On non-root ranks, these methods return `None` silently.

## Summary

| Method | Multi-process | MPI | Notes |
|:------:|:-------------:|:---:|-------|
| `'nautilus'` | `ncores` / `pool` | automatic | Recommended for MPI runs; supports `vectorize=True` |
| `'dynesty'` | `ncores` / `pool` | automatic | MPI supported, but might not be efficient |
| `'pocomc'` | `ncores` / `pool` | automatic | MPI supported, but might not be efficient; supports `vectorize=True` |
| `'emcee'` | `ncores` / `pool` | automatic | Supports `vectorize=True` |
| `'numpyro'` | `ncores` (chains) | not supported | `ncores` sets number of chains |
| `'optimizer'` | `ncores` / `pool` | automatic | Runs the `nstarts` starts in parallel |
