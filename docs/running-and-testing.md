# Running and testing

Run the commands below from the repository root after [installation](installation.md).

## Check the example

```bash
python examples/broadband_point.py --check
```

The example compares the objective and its 64 design derivatives with `examples/broadband_point_reference.json`. Run the same script without `--check` to print the computed values without comparing them.

## Regression tests

```bash
python -m pytest -q tests/common tests/meep
mpirun -np 2 python -m pytest -q -p no:cacheprovider tests/meep -m mpi2
mpirun -np 4 python -m pytest -q -p no:cacheprovider tests/meep -m mpi4
mpirun -np 8 python -m pytest -q -p no:cacheprovider tests/meep -m mpi8
```

The serial run checks the installed packages, objective values, and derivatives, including finite-difference comparisons. Use the MPI commands to exercise the marked tests at their specified process counts.
