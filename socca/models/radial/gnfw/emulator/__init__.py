"""gNFW emulator subpackage.

Provides tools to train and use a neural-network emulator for the
Abel-projected generalised NFW pressure profile integral, as an
alternative to slow numerical quadrature.

Typical workflow
----------------
1. Generate training/validation data::

    from socca.models.radial.gnfw.emulator import data
    train = data.generate_training_data(20000, 200, output_path="train.h5")
    valid = data.generate_training_data(2000, 200, seed=1,
                                        output_path="valid.h5")

2. Train the emulator::

    from socca.models.radial.gnfw.emulator import train
    model, history = train(train, valid, checkpoint_path="gnfw.dill")

3. Save its weights, which load with any flax version (or none)::

    from socca.models.radial.gnfw.emulator import Weights
    Weights.from_model(model).save("gnfw.npz")

4. Use the emulator inside a gNFW profile::

    from socca.models.radial import gNFW
    gnfw = gNFW(emulator="gnfw.npz")

Optional dependencies
---------------------
Inference from weights (``.npz``, as for the bundled emulator) needs JAX
alone. Loading a training checkpoint (dill) requires the ``flax`` version
that saved it; training also requires ``optax`` and ``tqdm``
(``pip install socca[emulator]``). The flax-based and training
submodules are imported lazily, so that inference from weights never
pulls in flax.
"""

import importlib

from .. import model
from .weights import Weights

__all__ = [
    "data",
    "model",
    "io",
    "plot",
    "train",
    "MLP",
    "Weights",
    "create_model",
    "predict",
]

_LAZY = {"data", "io", "plot", "trainer"}

# These need flax
_LAZY_EMULATOR = {"MLP", "create_model", "predict"}


def __getattr__(name):
    """Lazily import training-only submodules and the ``train`` entry point."""
    if name in _LAZY:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    if name in _LAZY_EMULATOR:
        module = importlib.import_module(f"{__name__}.emulator")
        globals()[name] = getattr(module, name)
        return globals()[name]
    if name == "train":
        train = importlib.import_module(f"{__name__}.trainer").train
        globals()["train"] = train
        return train
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
