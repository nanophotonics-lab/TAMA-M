# TAMA-M

TAMA-M computes time-domain adjoint gradients with Meep. It samples the forward fields in the design region and reconstructs them between snapshots to evaluate gradients with respect to Meep `MaterialGrid` weights.

## Install and run

From the repository root on Linux:

```bash
conda env create -f environment.yml
conda activate tama
python -m pip install .
python -m pip install --no-build-isolation ./native
python examples/broadband_point.py --check
```

The [example](examples/broadband_point.py) evaluates two wavelength bands at a point and checks the objective and all 64 gradient components against the supplied reference. The environment uses the MPICH build of PyMeep 1.35.0.

## Python interface

Pass the design `mp.Block` from the simulation geometry to the objective constructor, then call `fom_and_grad(rho)` with its design weights. Use [`TDAObjective`](docs/tda-objective.md) for a single target or [`BroadbandTDAObjective`](docs/broadband-tda-objective.md) to combine targets and wavelength bands.

[Installation](docs/installation.md) · [API](docs/api.md) · [Documentation](https://tama-adjoint.readthedocs.io/en/latest/) · [Tests](docs/running-and-testing.md)

## License and citation

TAMA-M is distributed under [GPL-3.0-or-later](LICENSE). See the [third-party notices](THIRD_PARTY_NOTICES.txt) and [citation metadata](CITATION.cff).
