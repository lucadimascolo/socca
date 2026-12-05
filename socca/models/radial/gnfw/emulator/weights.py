"""Evaluation of a trained gNFW emulator from its weights, without flax.

A trained :class:`~.emulator.MLP` pickled with dill can only be loaded
with the flax version that saved it, as the pickle refers to flax's
internal classes. Its weights are therefore also stored as plain arrays
(``.npz``), which :class:`Weights` evaluates with JAX alone.
"""

import jax
import jax.numpy as jp
import numpy as np

from .config import Profile


# Activations by name, as in config.EmulatorConfig (flax.nnx exports the
# jax.nn functions under the same names)
ACTIVATIONS = {
    "gelu": jax.nn.gelu,
    "relu": jax.nn.relu,
    "tanh": jp.tanh,
    "silu": jax.nn.silu,
}


def _inputs(x, alpha, beta, gamma):
    """Scale ln x on a range smooth in the slopes, ln alpha, beta and ln(1 - gamma) to [0, 1]."""
    x = jp.asarray(x, dtype=jp.float64)
    alpha, beta, gamma = (
        jp.broadcast_to(jp.float64(p), x.shape) for p in (alpha, beta, gamma)
    )
    # bounds() with softplus for its min/max with 0: kinks would be the emulator's
    lq = jp.log((1.00 - gamma) / (beta - 1.00))
    lo = (-jax.nn.softplus(-lq) - 12.00) / alpha
    hi = (jax.nn.softplus(lq) + 5.00) / alpha
    # ln(1 - gamma): the cusp at r = 0 goes as x^(1 - gamma)
    z = [
        (jp.log(x) - lo) / (hi - lo),
        jp.log(alpha / Profile.alpha[0])
        / np.log(Profile.alpha[1] / Profile.alpha[0]),
        (beta - Profile.beta[0]) / (Profile.beta[1] - Profile.beta[0]),
        jp.log((1.00 - gamma) / (1.00 - Profile.gamma[1]))
        / np.log((1.00 - Profile.gamma[0]) / (1.00 - Profile.gamma[1])),
    ]
    return jp.stack(z, axis=-1)


class Weights:
    """Trained gNFW emulator, evaluated from its weights.

    Called as :class:`~.emulator.MLP`, with the same results.

    Parameters
    ----------
    kernels, biases : list of ndarray
        Weights of the input, hidden and output layers, in order.
    activation : str
        Name of the activation function (see ``ACTIVATIONS``).
    """

    def __init__(self, kernels, biases, activation):
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"Unknown activation: {activation}. "
                f"Available: {list(ACTIVATIONS.keys())}"
            )
        self.kernels = [jp.asarray(k) for k in kernels]
        self.biases = [jp.asarray(b) for b in biases]
        self.activation_name = activation
        self.activation = ACTIVATIONS[activation]

    @classmethod
    def from_model(cls, model):
        """Weights of a trained :class:`~.emulator.MLP` (requires flax)."""
        names = [
            name for name, fn in ACTIVATIONS.items() if fn is model.activation
        ]
        if not names:
            raise ValueError(
                f"The activation {model.activation} has no name in "
                f"ACTIVATIONS: {list(ACTIVATIONS.keys())}."
            )
        layers = [
            model.input_layer,
            *model.hidden_layers,
            model.output_layer,
        ]
        return cls(
            [np.asarray(layer.kernel[...]) for layer in layers],
            [np.asarray(layer.bias[...]) for layer in layers],
            names[0],
        )

    @classmethod
    def load(cls, path):
        """Load weights saved by :meth:`save`."""
        with np.load(path) as data:
            n = int(data["n_layers"])
            return cls(
                [data[f"kernel_{i}"] for i in range(n)],
                [data[f"bias_{i}"] for i in range(n)],
                str(data["activation"]),
            )

    def save(self, path):
        """Save the weights as plain arrays in a ``.npz`` file."""
        arrays = {"n_layers": len(self.kernels)}
        for i, (k, b) in enumerate(zip(self.kernels, self.biases)):
            arrays[f"kernel_{i}"] = np.asarray(k)
            arrays[f"bias_{i}"] = np.asarray(b)
        np.savez(path, activation=self.activation_name, **arrays)

    def __call__(self, x, alpha, beta, gamma, log=False):
        """Evaluate the emulator, as :meth:`~.emulator.MLP.__call__`."""
        z = _inputs(x, alpha, beta, gamma)

        # The hidden layers are residual where their widths match
        z = self.activation(z @ self.kernels[0] + self.biases[0])
        for kernel, bias in zip(self.kernels[1:-1], self.biases[1:-1]):
            z_ = self.activation(z @ kernel + bias)
            z = z + z_ if z.shape[-1] == z_.shape[-1] else z_

        logy = (z @ self.kernels[-1] + self.biases[-1]).squeeze(-1)
        return logy if log else jp.power(10.0, logy)
