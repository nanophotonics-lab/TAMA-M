# Periodic fabrication filter

Use `periodic_conic_filter` to smooth material weights across a periodic
unit-cell boundary. Its transpose, `periodic_conic_filter_vjp`, maps the
gradient with respect to the filtered weights back to the raw weights.

Pass a real 2D or 3D array. Give `radius` and `spacing` in the same length
units. Use a single spacing for all axes or supply one value per array axis.
By default, the filter smooths and wraps every axis. For a 3D array,
`periodic_axes=(0, 1)` filters each x-y layer independently.
Select axes on which opposite design edges represent the same physical unit-cell seam.

At distance `d`, the kernel weight is proportional to
`max(0, 1 - d / radius)`. The filter uses the shortest distance across
periodic boundaries and normalizes the kernel to preserve constant densities.
The radius sets the smoothing distance. A minimum linewidth or gap requires
a separate check of the projected geometry.

## Using the filter with an objective

This function takes a single-region TAMA-M objective, a 2D or 3D array of raw
weights, and the filter settings. It returns the objective value and a flat
gradient in the same C order as the optimizer vector.

```python
import tama_m as tm


def filtered_fom_and_grad(problem, raw_grid, *, radius, spacing):
    settings = dict(radius=radius, spacing=spacing, periodic_axes=(0, 1))
    filtered = tm.periodic_conic_filter(raw_grid, **settings)
    value, material_gradient = problem.fom_and_grad(filtered.ravel())
    gradient = tm.periodic_conic_filter_vjp(
        material_gradient.reshape(raw_grid.shape), **settings
    )
    return value, gradient.ravel()
```

When `MaterialGrid` applies internal projection, its gradient already
includes the projection derivative. To project the filtered array externally,
use `meep.adjoint.tanh_projection` before calling the objective.
Leave the grid's internal `beta` at zero for that setup. Apply the external
projection's vector-Jacobian product before the conic-filter transpose.
[Design gradients](design-gradients.md) describes the material derivative.
