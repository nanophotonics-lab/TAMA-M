# MPI chunk balancing

For temporal targets, both objectives use automatic chunk balancing with a
direct `SimulationSpec`, no mirrors, and no explicit `chunk_layout`.
To keep Meep's default partition throughout the run, pass `chunk_balancer=None`
to the objective. To prescribe a partition, pass an `mp.BinaryPartition`
as `SimulationSpec.chunk_layout`.

Run the packaged example on two ranks from the repository root.

```bash
mpiexec -n 2 python examples/broadband_point.py --check
```

## Source locations and partition boundaries

Before the first evaluation, the balancer initializes a source-free simulation
on the active MPI ranks to obtain Meep's partition tree. It preserves the
split axes and rank assignments and moves split positions to allowed grid planes.
Serial execution skips the probe.

Ordinary forward sources in `SimulationSpec.sources` constrain splits along
axes where the source has zero extent. This includes `mp.EigenModeSource`.
Indexed sources may cross chunk boundaries. The direct `SimulationSpec` path
injects temporal adjoint fields with indexed sources at the sampling stencils.

Supply `protected_points` or additional `source_volumes` to
`AdaptiveAdjointChunkBalancer` only for constraints the simulation does not already
supply. Pass that instance as the objective's `chunk_balancer`. Use one instance
per objective. After layout preparation, a source callable can return new
objects only if their supports retain the same centers and sizes.

An infeasible initial partition raises `ValueError`. The balancer preserves
the last safe layout if a later proposal violates the constraints. Mirror
and near-to-far simulations require fixed partitions. A near-to-far simulation
with mirrors requires Meep's default partition.

## Reading the reports

`problem.last_source_boundary_decision` records the initial `method`
(`"serial"` or `"layout"`), `reason`, and `chunk_layout` when automatic
balancing is active. A value-only call prepares the layout. It does not
advance calibration.

In MPI, calibration uses 3 to 8 successful gradient evaluations. It measures
Meep and TAMA-M work on each rank during the normal optimization runs.
It keeps the layout with the lowest measured maximum rank work.
After at least 3 observations, either of these conditions ends calibration.

- Two consecutive observations meet the imbalance threshold (default maximum-to-mean ratio of 1.05).
- Two consecutive observations improve the previous best maximum rank work by less than 1%.

A trial at least 2% slower than the best restores the best layout and resets
both streaks. The eighth observation ends calibration in all cases.
`problem.last_chunk_balance` gives the latest rank times, imbalance ratio,
number of moved boundaries, and reason for the decision.
