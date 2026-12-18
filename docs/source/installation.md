# Installation
```{warning}
<code>socca</code> has been built using `python=3.12`. Although the installation is not bound to this specific version and different releases have been used successfully in the past, it is recommended to use the same version to avoid any compatibility issues.
```

To install <code>socca</code>, you can either clone the repository and install it locally, or install it directly from the GitHub repository. In the first case, you can run the following commands:

```
git clone https://github.com/lucadimascolo/socca.git
cd socca
python -m pip install .
```

If you plan to modify the source code or contribute to the project, you may prefer an editable installation:

```
python -m pip install -e .
```

Alternatively, you can install <code>socca</code> directly from the repository without cloning it locally:

```
python -m pip install git+https://github.com/lucadimascolo/socca.git
```

This will download and install the latest version of <code>socca</code> as well as all the required dependencies. Once the installation is completed, you should be ready to use <code>socca</code> to crunch your data.

```{note}
All dependencies required by <code>socca</code> are standard Python packages and should not cause major conflicts. Nevertheless, it is recommended to install <code>socca</code> inside a virtual environment (`venv`, `conda`, etc.) to avoid potential issues with existing packages.
```

## Running on a GPU

<code>socca</code> runs on whatever device JAX uses, so no option of <code>socca</code> is needed for a GPU: install the JAX build for your CUDA version in the same environment, following the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html). For NVIDIA GPUs on Linux, after installing <code>socca</code>, this is, for CUDA 13 or CUDA 12,

```
python -m pip install "jax[cuda13]==$(python -c 'import jax; print(jax.__version__)')"
python -m pip install "jax[cuda12]==$(python -c 'import jax; print(jax.__version__)')"
```

These keep the JAX version <code>socca</code> installed and add the CUDA plugin of that version, with the matching NVIDIA libraries. Pick the version your other packages use: a JAX plugin built for CUDA 12 next to CUDA 13 libraries (installed, for instance, with PyTorch) fails to load, and JAX falls back to the CPU. To check which device JAX uses:

```
python -c "import jax; print(jax.devices())"
```

<code>socca</code> computes in double precision, which most consumer and workstation GPUs run much more slowly than single precision: on those, a multi-core CPU can be faster. To keep JAX on the CPU when a GPU is present, set `JAX_PLATFORMS=cpu` before starting Python.
