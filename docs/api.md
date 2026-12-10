# Python API

Install the `tama-m` distribution and import it as `tama_m`. Check that the
active Python process can load Meep and the compiled sampler.

```python
import tama_m as tm

print(tm.__version__, tm.native_sampler_available())
```

## Construct a problem

1. Define the cell, sources, materials and boundary conditions with `tm.SimulationSpec`.
2. For a design gradient, pass a Meep `Block` containing a `MaterialGrid`, or a `meep.adjoint.DesignRegion` backed by one.
3. Choose a target. Use `tm.TDAObjective` for one unfiltered observation or a discrete-frequency far field. Use `tm.BroadbandTDAObjective` for wavelength bands or a joint objective.

Both classes accept the same evaluation calls. Here, `problem` is the constructed objective and `rho` is its flat array of material weights.

| Call | Result |
| --- | --- |
| `problem.fom(rho)` | Scalar value from one forward run |
| `problem.evaluate(rho, need_gradient=False)` | `(value, None)` |
| `problem.fom_and_grad(rho)`, `problem.evaluate(rho)`, or `problem(rho)` | `(value, gradient)` from one forward run and one adjoint run |

For a fixed geometry, omit `design`, `designs`, and `update_design`, and call `problem.fom()`.
For independent regions, pass `designs` in design-vector order. Concatenate the C-order flattened weights in that order.
The gradient is a flat real NumPy array in the same order. If `update_design` transforms the optimizer variables, apply that transformation's transposed Jacobian to the returned material-weight gradient.

[Single-target example](tda-objective.md) · [Broadband example](broadband-tda-objective.md) · [Design gradients](design-gradients.md)

## Other public exports

| Names in `tama_m` | Purpose |
| --- | --- |
| `FieldTarget`, `FluxTarget`, `EigenmodeCoefficientTarget`, `Near2FarTarget` | Define the field, signed power, modal coefficient, or far-field observation. See [targets](targets.md). |
| `nyquist_sampling_interval(max_frequency, dt)` | Return the largest design-history stride that satisfies the Nyquist limit. |
| `centered_grid_coords(center, shape, spacing)`, `FastFieldGrid`, `FastGradientGrid` | Generate 2D sample coordinates, sample fields, or accumulate gradient contributions. |
| `periodic_conic_filter`, `periodic_conic_filter_vjp` | Filter design variables and apply the filter's transpose to a gradient. See [fabrication filters](fabrication.md). |
| `AdaptiveAdjointChunkBalancer`, `AdaptiveChunkBalanceReport`, `AdaptiveSourceBoundaryDecision` | Configure MPI chunk balancing and inspect timing or source-placement decisions. See [MPI](mpi.md). |

`import tama_m` loads the interface. Accessing a Meep-dependent export loads its implementation.
Build the separate `tama-m-native` distribution in the active Meep environment. See [installation](installation.md).
