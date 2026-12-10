# Installation

From the repository root or an unpacked source distribution, install TAMA-M and its C++ sampler in the same Linux environment as Meep:

```bash
conda env create -f environment.yml
conda activate tama
python -m pip install .
python -m pip install --no-build-isolation ./native
python examples/broadband_point.py --check
```

The environment installs Python 3.13, the MPICH build of PyMeep 1.35.0, MPICH 4.3.2, mpi4py 4.1.2, and the C++ build tools. The example runs a forward and an adjoint solve. A successful check prints `PASS: objective and 64 gradient components match.`

The package imports as `tama_m`. Pip installs the compiled sampler from `native/` as `tama-m-native`. To check that the current Python process can load both Meep and the sampler:

```bash
python - <<'PY'
import meep
import tama_m

print(meep.__version__, tama_m.native_sampler_available())
PY
```

## Upgrading

Activate the Meep environment and run these commands from the updated source tree:

```bash
python -m pip install .
python -m pip install --no-build-isolation --no-deps --force-reinstall ./native
python examples/broadband_point.py --check
```

Rebuild the sampler this way after replacing Meep or MPI. For a custom Meep build, set `MEEP_CONDA_PREFIX` to its installation prefix. The build requires Meep's headers, libraries, and `lib/pkgconfig/meep.pc` under that prefix. The file must report `Version: 1.35.0`. Use the corresponding Python module and MPI compiler.
