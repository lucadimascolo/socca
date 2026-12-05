"""MLP emulator for the Abel-projected gNFW profile."""

import jax.numpy as jp
from flax import nnx

from .config import Emulator, Profile
from .weights import _inputs
from ..model import getzero


class MLP(nnx.Module):
    """Multi-layer perceptron emulator for the projected gNFW integral.

    Predicts log10(I(x; alpha, beta, gamma) / I(0; alpha, beta, gamma))
    from the position of x = r/rc on a range smooth in the slopes and the
    three gNFW slope parameters.

    Parameters
    ----------
    features : list of int
        Hidden layer widths.
    activation : callable
        Element-wise activation function (e.g. nnx.gelu).
    rngs : nnx.Rngs
        PRNG key container for parameter initialisation.
    """

    def __init__(self, features, activation, rngs):
        self.features = features
        self.activation = activation

        self.input_layer = nnx.Linear(4, features[0], rngs=rngs)

        hidden_layers = []
        for i in range(1, len(features)):
            hidden_layers.append(
                nnx.Linear(features[i - 1], features[i], rngs=rngs)
            )
        self.hidden_layers = nnx.List(hidden_layers)

        self.output_layer = nnx.Linear(features[-1], 1, rngs=rngs)

    def __call__(self, x, alpha, beta, gamma, log=False):
        """Evaluate the emulator.

        Parameters
        ----------
        x : ndarray
            Dimensionless projected radius (r / rc). Must be positive.
        alpha : float
            Intermediate slope.
        beta : float
            Outer slope.
        gamma : float
            Inner slope.
        log : bool, optional
            If True, return log10 of the normalized profile. Default is False.

        Returns
        -------
        ndarray
            Emulated profile values (or their log10) normalized by I(0).
        """
        z = _inputs(x, alpha, beta, gamma)
        z = self.input_layer(z)
        z = self.activation(z)

        for layer in self.hidden_layers:
            z_ = self.activation(layer(z))
            z = z + z_ if z.shape[-1] == z_.shape[-1] else z_

        logy = self.output_layer(z).squeeze(-1)
        return logy if log else jp.power(10.0, logy)


def create_model(seed=42, **kwargs):
    """Instantiate a new MLP emulator with random weights.

    Parameters
    ----------
    seed : int, optional
        PRNG seed for weight initialisation. Default is 42.
    **kwargs : dict
        Optional overrides for ``features`` and ``activation``.

    Returns
    -------
    MLP
        Untrained emulator instance.
    """
    rngs = nnx.Rngs(seed)
    features = kwargs.get("features", Emulator.features)
    activation = kwargs.get("activation", Emulator.activation)
    return MLP(features=features, activation=activation, rngs=rngs)


@nnx.jit
def predict(model, x, alpha, beta, gamma):
    """Evaluate the emulator and rescale to physical units.

    Returns the Abel-projected integral I(x; alpha, beta, gamma), normalised
    so that I(0) equals the exact analytical value from :func:`model.getzero`.
    The x=0 case is handled analytically.

    Parameters
    ----------
    model : MLP
        Trained emulator instance.
    x : ndarray
        Dimensionless projected radius (r / rc). May include x=0.
    alpha, beta, gamma : float
        gNFW slope parameters.

    Returns
    -------
    ndarray
        Projected integral values, same shape as x.
    """
    safe_x = jp.where(x > 0, x, jp.float64(Profile.x[0]))
    y0 = getzero(alpha, beta, gamma)
    return jp.where(
        x > 0, model(safe_x, alpha, beta, gamma, log=False) * y0, y0
    )
