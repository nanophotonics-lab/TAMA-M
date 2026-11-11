# Installation

## Python package

TAMA-M's `tama-m` pip distribution provides the Meep adjoint interface through the
`tama_m` Python import namespace. Installing it alone does not install Meep
or build the native sampler:

```bash
python -m pip install .
python -c "import tama_m; print(tama_m.__version__)"
```

Run these commands from the root of a cloned repository or unpacked source
distribution. Build Meep's native sampler from the included `native/meep` directory
as shown below.

## Meep

The conda environment and automated CI use PyMeep 1.34.0 MPICH,
MPICH 4.3.2, mpi4py 4.1.2, the compiler and native build dependencies.
Python 3.11, 3.12 and 3.13 are covered by the CI matrix, including the
NumPy 1.26 compatibility lane. The supplied conda environment pins Meep 1.34.0.

```bash
conda env create -f environment.yml
conda activate tama
python -m pip install .
python -m pip install --no-build-isolation ./native/meep
python -c "import tama_m; print(tama_m.native_sampler_available())"
python -c "import tama_m_native.native_sampler as n; print(n.__file__)"
```

The last path must point to a compiled extension. `build_native_sampler.sh`
provides the combined installation helper. Rebuild the native package after
changing PyMeep, MPI or the compiler environment, even if version strings match.
Local native wheels are environment-specific; they are not portable Meep wheels.
OpenMPI, macOS and native Windows builds are outside the validated native lane.

The `meep` extra depends on `tama-m-native==0.7.0a1`; it does not install
PyMeep from PyPI. Build the native distribution locally before using the extra.

### Meep 1.35.0

To use Meep 1.35.0, build the
[meep-1.35.0.tar.gz release archive](https://github.com/NanoComp/meep/releases/download/v1.35.0/meep-1.35.0.tar.gz)
with the [upstream build instructions](https://meep.readthedocs.io/en/latest/Build_From_Source/).
Install its Python module, headers and library into the same dependency environment.
Enable MPI and use that environment's MPI compiler and libraries. The commands
above for `environment.yml` alone install Meep 1.34.0.

After installing Meep 1.35.0, verify the imported version and rebuild TAMA-M's native
module against it:

```bash
python -c "import meep; assert meep.__version__ == '1.35.0'; print(meep.__file__)"
python -m pip install .
MEEP_CONDA_PREFIX="$CONDA_PREFIX" python -m pip install \
  --no-build-isolation --no-deps --force-reinstall ./native/meep
python -c "import tama_m; assert tama_m.native_sampler_available()"
```

A source installation can leave older conda package metadata in place. Use the
imported version and linked `libmeep` to identify the engine used for a benchmark.
Keep the release archive and build options with the benchmark record.

## Upgrading

The core and native distributions are now named `tama-m` and `tama-m-native`.
In the active Meep/MPI environment, remove the old distributions and install both
from the new repository root:

```bash
python -m pip uninstall tama tama-meep-native
python -m pip install .
python -m pip install --no-build-isolation ./native/meep
python -c "import tama_m; assert tama_m.native_sampler_available()"
```

Update Python imports from `tama` to `tama_m` and from `tama_meep_native` to
`tama_m_native`, including imports from their submodules. The old import names
have no compatibility aliases. The native source directory remains `native/meep`.
