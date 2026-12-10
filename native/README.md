# TAMA-M native sampler

The `tama-m-native` distribution provides the C++ sampler for TAMA-M.
Build it in the conda environment that runs PyMeep 1.35.0.
The build uses that environment's Python, NumPy, MPI, C++ compiler,
CMake, Ninja, GSL and scikit-build-core.

Activate the conda environment defined in the repository's `environment.yml`.
From the TAMA-M repository root, install both packages and check the sampler.

```bash
python -m pip install .
python -m pip install --no-build-isolation ./native
python - <<'PY'
import tama_m

assert tama_m.native_sampler_available()
PY
```

You can also run `./build_native_sampler.sh` from the repository root.
It uses `MEEP_CONDA_PREFIX` if set, or `CONDA_PREFIX` otherwise.
It installs the Python core in editable mode and builds the native extension.

The extension installs as `tama_m_native.native_sampler`.
The Python core requires native API version 18.
Build a new wheel when the Python, Meep, NumPy or MPI ABI changes.

See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)
for the GPL-3.0-or-later license and component notices.
