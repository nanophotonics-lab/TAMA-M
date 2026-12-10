# TDAObjective

Use `TDAObjective` for one field, flux, eigenmode, or near-to-far target. Temporal targets use the unfiltered monitor samples.

## Simulation and design

This 2D example sends an electric-field pulse through a square with 64 material weights. Run this block before the examples that refer to this scene.

```python
import meep as mp
import numpy as np
import tama_m as tm

rho = np.full(8 * 8, 0.5)
design = mp.Block(
    center=mp.Vector3(),
    size=mp.Vector3(1, 1),
    material=mp.MaterialGrid(mp.Vector3(8, 8), mp.air, mp.Medium(epsilon=4)),
)
simulation = tm.SimulationSpec(
    cell_size=mp.Vector3(4, 3),
    resolution=20,
    boundary_layers=[mp.PML(0.5)],
    geometry=[design],
    sources=[
        mp.Source(
            mp.GaussianSource(frequency=0.75, fwidth=0.5),
            component=mp.Ez,
            center=mp.Vector3(-1, 0),
        )
    ],
)
```

## Evaluate a point target

Place a monitor on the far side of the design. The default objective here is
`0.5 * dt * sum(abs(ez)**2)`. The returned gradient contains one entry per material weight.

```python
target = tm.FieldTarget(mp.Vector3(1, 0), mp.Ez)
problem = tm.TDAObjective(
    design=design,
    simulation=simulation,
    target=target,
    t_final=50,
)
value, gradient = problem.fom_and_grad(rho)
print(value, gradient.shape)
```

## Supply an objective

For a `FieldTarget`, the callback receives one history array per component in the requested order, followed by the Meep time step `dt`.
For a `Near2FarTarget`, the callback receives `(far_fields, dt)`. The last axis of `far_fields` contains the selected components in the requested order.
Use `autograd.numpy` for operations that TAMA-M differentiates. For example, this callback integrates the fourth power of the field magnitude.

```python
import autograd.numpy as npa


def fourth_power(ez, dt):
    return dt * npa.sum(npa.abs(ez) ** 4)


problem = tm.TDAObjective(
    design=design,
    simulation=simulation,
    target=target,
    t_final=50,
    objective=fourth_power,
)
value, gradient = problem.fom_and_grad(rho)
```

A custom objective must return a scalar. TAMA-M takes its real part and warns once if the imaginary part is nonzero.
To supply the derivative yourself, pass both `objective` and `adjoint_signal_fn`.
Each returned array `q` must match its input history `u` and satisfy
`delta J = dt * Re(sum(q * delta u))`. Sum over all inputs for a multi-component field target.
For `fourth_power`, the manual derivative is `4 * abs(ez)**2 * conj(ez)`. A flux derivative must be real.

## Simulation settings

- Set `t_final` in Meep time units to capture the physical response. The initialized Meep simulation supplies `dt`.
- The default `sampling_interval=1` stores design fields every time step. Use `max_frequency` to choose a Nyquist stride or set a stride explicitly. Target histories retain the full sample rate. See [design gradients](design-gradients.md).
- Sparse histories use windowed-sinc reconstruction. `reconstruction_window` defaults to `"kaiser"` with `reconstruction_window_params={"beta": 6}`. `reconstruction_half_width=64` uses 64 stored samples on each side.
- The default `history_dtype` is `numpy.complex128`. Real Meep fields use the corresponding real dtype. Complex fields require a complex dtype.
- Use `simulation=SimulationSpec(...)` for regional, flux, eigenmode, or cylindrical gradients and for near-to-far evaluations. A custom `sim_factory` can construct separate Cartesian simulations for a point target.
- TAMA-M manages the adjoint simulation automatically. The built-in builder can restart the forward simulation when all geometry materials are Meep `Medium` or `MaterialGrid` objects. Near-to-far gradients always reuse the forward mesh.

[Target shapes and normalization](targets.md) · [Evaluation methods](api.md) · [Broadband objectives](broadband-tda-objective.md)
