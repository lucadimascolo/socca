"""Training and validation data generation for the gNFW emulator."""

import os
import warnings

import h5py
import jax
import jax.numpy as jp
import numpy as np
from tqdm import tqdm

from .config import Profile
from ..model import bounds, getzero, integral


def generate_training_data(
    n_samples,
    n_radial,
    chunk_size=100,
    show_progress=True,
    output_path=None,
    seed=42,
    resume=True,
    quadrature="fixed",
):
    """Generate labelled training data for the gNFW emulator.

    Draws the slopes uniformly in the emulator's inputs (ln alpha, beta,
    ln(1 - gamma), over ``config.Profile``) and, for each, ``n_radial``
    radii uniformly along its projection grid (see ``model.bounds``).

    Parameters
    ----------
    n_samples : int
        Number of slope combinations.
    n_radial : int
        Number of radial points per combination.
    chunk_size : int, optional
        Number of combinations per JAX call (controls memory usage).
        Default is 100.
    show_progress : bool, optional
        Show a tqdm progress bar. Default is True.
    output_path : str or None, optional
        If given, intermediate results and the final dataset are written to
        this HDF5 file. Enables resume behaviour.
    seed : int, optional
        PRNG seed. Default is 42.
    resume : bool, optional
        If True and ``output_path`` exists with a completed dataset, return
        the cached result without recomputing. Default is True.
    quadrature : str, optional
        Quadrature of the Abel integral, ``"fixed"`` (default) or
        ``"adaptive"``, as in :func:`model.integral`.

    Returns
    -------
    dict
        Dictionary with keys ``x``, ``alpha``, ``beta``, ``gamma``,
        ``logy``. All values are 1-D JAX arrays of the same length.
    """
    if not resume and output_path and os.path.exists(output_path):
        os.remove(output_path)
    if resume and output_path and os.path.exists(output_path):
        with h5py.File(output_path, "r") as f:
            if f.attrs.get("complete", False):
                return {key: jp.array(f[key][:]) for key in f.keys()}

    ka, kb, kg, kx = jax.random.split(jax.random.PRNGKey(seed), 4)
    (a0, a1), (b0, b1), (g0, g1) = Profile.alpha, Profile.beta, Profile.gamma
    alpha = jp.exp(
        jax.random.uniform(
            ka, (n_samples,), minval=np.log(a0), maxval=np.log(a1)
        )
    )
    beta = jax.random.uniform(kb, (n_samples,), minval=b0, maxval=b1)
    gamma = 1.00 - jp.exp(
        jax.random.uniform(
            kg,
            (n_samples,),
            minval=np.log(1.00 - g1),
            maxval=np.log(1.00 - g0),
        )
    )
    lo, hi = bounds(alpha, beta, gamma, *np.log(Profile.x))
    s = jax.random.uniform(kx, (n_samples, n_radial))
    x = jp.exp(lo[:, None] + s * (hi - lo)[:, None])

    _integral_chunk = jax.jit(
        jax.vmap(
            lambda x, a, b, g: integral(x, a, b, g, quadrature=quadrature)
        )
    )
    n_chunks = (n_samples + chunk_size - 1) // chunk_size

    n_done = 0
    if output_path:
        if os.path.exists(output_path):
            with h5py.File(output_path, "r") as f:
                if "y_raw" in f:
                    n_done = int(f.attrs.get("n_samples_done", 0))
        if n_done == 0:
            with h5py.File(output_path, "w") as f:
                f.create_dataset(
                    "y_raw",
                    shape=(n_samples, n_radial),
                    dtype="float64",
                )
                f.attrs["n_samples_done"] = 0

    n_done_chunks = (
        (n_done + chunk_size - 1) // chunk_size if n_done > 0 else 0
    )
    iterator = range(n_chunks)
    if show_progress:
        iterator = tqdm(
            iterator,
            desc="Generating training data",
            initial=n_done_chunks,
            total=n_chunks,
        )

    y_chunks = []
    for c in iterator:
        s = c * chunk_size
        e = min(s + chunk_size, n_samples)

        if e <= n_done:
            continue

        y_chunk = _integral_chunk(x[s:e], alpha[s:e], beta[s:e], gamma[s:e])

        if output_path:
            with h5py.File(output_path, "a") as f:
                f["y_raw"][s:e] = np.array(y_chunk)
                f.attrs["n_samples_done"] = e
        else:
            y_chunks.append(y_chunk)

    if output_path:
        with h5py.File(output_path, "r") as f:
            y_all = jp.array(f["y_raw"][:])
    else:
        y_all = jp.concatenate(y_chunks, axis=0)

    # below 1e-20 of J(0), the profile no longer counts for the image
    logy0 = jp.log10(getzero(alpha, beta, gamma))
    logy_all = jp.maximum(jp.log10(y_all) - logy0[:, None], -20.00)

    data = {
        "x": x.ravel(),
        "alpha": jp.repeat(alpha, n_radial),
        "beta": jp.repeat(beta, n_radial),
        "gamma": jp.repeat(gamma, n_radial),
        "logy": logy_all.ravel(),
    }

    valid = jp.isfinite(data["logy"])
    n_dropped = int(jp.sum(~valid))
    if n_dropped > 0:
        n_before = len(data["logy"])
        warnings.warn(
            f"Dropped {n_dropped}/{n_before} samples with non-finite "
            f"log(y) ({100 * n_dropped / n_before:.1f}%)"
        )

    result = {key: val[valid] for key, val in data.items()}

    if output_path:
        with h5py.File(output_path, "w") as f:
            for key, val in result.items():
                f.create_dataset(key, data=np.array(val))
            f.attrs["complete"] = True

    return result
