# Troubleshooting

## The native sampler is unavailable

Run these checks in the same environment and with the same launcher as the
failing job. The first command shows which Python and Meep the job imports.
The second imports the compiled extension directly and exposes loader errors.

```bash
python - <<'PY'
import sys
import meep

print(sys.executable, meep.__version__, meep.__file__)
PY
python - <<'PY'
import tama_m_native.native_sampler as sampler

print(sampler.__file__)
PY
python - <<'PY'
import tama_m

print(tama_m.__file__, tama_m.native_sampler_available())
PY
```

The supported conda environment uses MPI-enabled PyMeep 1.35.0 and MPICH.
After changing Meep or MPI, rebuild the native package in that environment.
Run the following commands from the repository root.

```bash
python -m pip install --no-build-isolation --no-deps --force-reinstall ./native
python - <<'PY'
import tama_m

assert tama_m.native_sampler_available()
PY
```

If CMake cannot find MPI, the Meep headers, or a C++ compiler, use the
dependencies from [installation](installation.md).

## MPI cannot place a chunk boundary

For `Meep-native chunk topology cannot satisfy boundary constraints`, check
ordinary forward source positions and any additional protected points or
source volumes. The defaults require at least 4 grid cells per partition leaf
and a 2-cell gap from protected points and zero-extent sources along a split axis.
A smaller rank count can make a safe partition possible.
See [MPI chunk balancing](mpi.md) for the layout and timing reports.

## The gradient differs from a finite difference

Use the same scalar objective, time window, and material mapping for both
evaluations. Compare a directional derivative with the centered difference
of two value-only evaluations at opposite perturbations. With mirrors, use a
direction that preserves symmetry. With external filtering or projection,
apply its derivative before comparing in optimizer coordinates.
See [design gradients](design-gradients.md) and [periodic fabrication filters](fabrication.md).
