import warnings
from astropy.wcs import FITSFixedWarning

warnings.filterwarnings("ignore", category=FITSFixedWarning)

import os

os.environ["JAX_ENABLE_X64"] = "True"
os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=false " + os.environ.get("XLA_FLAGS", "")
).strip()

from . import hardware  # noqa: F401 (before jax starts)
import jax

jax.config.update("jax_enable_x64", True)

for _var in ["OMP", "MKL", "NUMEXPR", "OPENBLAS"]:
    os.environ.setdefault(f"{_var}_NUM_THREADS", "1")

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("socca")
except PackageNotFoundError:
    __version__ = "unknown"

from . import cosmology
from . import data
from . import priors
from . import noise
from . import models
from . import units
from . import utils

from .fitting import fitter, load

__all__ = [
    "cosmology",
    "data",
    "priors",
    "noise",
    "models",
    "units",
    "utils",
    "fitter",
    "load",
]
