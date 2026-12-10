# Design gradients and grid coordinates

Pass a Meep `Block` containing a `MaterialGrid` to the objective as `design`.
Use the same block in `SimulationSpec.geometry`. TAMA-M obtains the design shape and
dielectric contrast from the grid. It samples the fields at native Yee sites and
returns one derivative for each material weight.

## Independent design regions

Use `designs=[...]` for several regions. Give each block its own `MaterialGrid`.
Regions can touch at a face, but their interiors must not overlap.
Both objective classes accept a matching `meep.adjoint.DesignRegion` in place
of a block. Its grid, center, and size must match the block in the geometry.

The following 2D example computes one gradient for two blocks. Each region uses
NumPy C order. The flat vector and gradient follow the order of `designs`.

```python
import meep as mp
import numpy as np
import tama_m as tm

shapes = [(3, 4), (2, 3)]
blocks = [
    mp.Block(
        center=mp.Vector3(x, 0),
        size=mp.Vector3(0.4, 0.6),
        material=mp.MaterialGrid(mp.Vector3(*shape), mp.air, mp.Medium(epsilon=4)),
    )
    for x, shape in zip((-0.4, 0.4), shapes)
]
simulation = tm.SimulationSpec(
    cell_size=mp.Vector3(4, 3),
    geometry=blocks,
    boundary_layers=[mp.PML(0.5)],
    sources=[
        mp.Source(
            mp.GaussianSource(frequency=0.75, fwidth=0.5),
            component=mp.Ez,
            center=mp.Vector3(-1, 0),
        )
    ],
)
problem = tm.TDAObjective(
    simulation=simulation,
    designs=blocks,
    target=tm.FieldTarget(mp.Vector3(1, 0), mp.Ez),
    t_final=30,
)
weights = [np.full(shape, 0.5) for shape in shapes]
x = np.concatenate([w.ravel() for w in weights])
value, gradient = problem.fom_and_grad(x)
first, second = np.split(gradient, [weights[0].size])
gradient_a = first.reshape(shapes[0])
gradient_b = second.reshape(shapes[1])
```

All regions share one forward run and one adjoint run for the scalar objective.
External mappings, such as a shared variable or a spatial filter, require their
own chain rule. See the [periodic fabrication filter](fabrication.md).

## Materials and boundaries

Use an axis-aligned block with finite, positive size along each active axis.
Use linear, lossless, nondispersive endpoint media. Their permittivity tensors
must be real, symmetric, and positive definite. Both endpoints must have the
same positive isotropic permeability. Use the default grid type and zero damping.

Keep the design outside PML and absorber layers. Plans that differentiate the
material operator require an additional half Meep grid cell of clearance.
`SimulationSpec` accepts Meep's default metallic boundaries or Gamma-point
periodic boundaries with `k_point=mp.Vector3()`. For an x-y periodic cell in
3D, apply PML only along z.

For scalar isotropic media with averaging and internal projection disabled,
TAMA-M applies the endpoint permittivity contrast to the interpolation derivative.
The general case differentiates the discrete inverse-permittivity operator against
the grid weights. It evaluates local material changes without an FDTD run per weight.
Internal `MaterialGrid` projection and averaging are already part of this derivative.

Meep applies grid interface averaging when both `eps_averaging` and
`MaterialGrid.do_averaging` are enabled. TAMA-M then caps `subpixel_tol` at
`1e-8`. For 3D or anisotropic grid averaging, let TAMA-M initialize the fields
of any simulation returned by a custom factory.
If integration reaches Meep's evaluation limit, override `SimulationSpec.make`
and set `sim.subpixel_maxeval` on the simulation returned by `super().make(...)`
before initialization.

A gradient can be undefined at a hard projection threshold or where a
perturbation crosses a zero-normal averaging branch at mixed density.
The latter branch is smooth for the Cartesian 2D `Ez` row with isotropic
endpoints, finite `beta`, and `eta=0.5`.

## Supported components

In uncoupled 2D Cartesian simulations, a TMz target uses `Ez` for scalar
gradients. A TEz target uses `Ex` and `Ey`. A target observing both
polarizations uses both sets. The forward source must excite the relevant
polarization. In 3D, a scalar gradient uses all three electric components.

The general material derivative uses displacement fields. It retains all three
constitutive rows for cylindrical designs, coupled materials, and 3D designs.
For uncoupled isotropic 2D designs it can retain only the polarization's rows.
Material functions and globally averaged fixed geometry also require all three rows.

For scalar cylindrical gradients at `m=0`, an `Ep`, `Hr`, or `Hz` target
uses `Ep`. An `Er`, `Ez`, or `Hp` target uses `Er` and `Ez`.
At `|m|=1`, the gradient uses all three electric components.

## Cartesian mirror symmetry

Use a direct `SimulationSpec` with `symmetries`, for example
`[mp.Mirror(mp.Y, phase=-1)]`. Each mirror must use a distinct active axis
and a phase of +1 or -1. Each design block must map onto itself. Its
weights and endpoint tensors must respect the mirror. Fixed geometry and
sources must also obey the symmetry.

When both averaging flags are active, use an even number of weights along
each mirror axis, or a single weight. The full-sized gradient gives a
directional derivative for symmetry-preserving perturbations. Preserve that
symmetry when filtering and updating the design.

## Cylindrical coordinates and angular modes

Use `dimensions=mp.CYLINDRICAL` in a direct `SimulationSpec`. Set the
`MaterialGrid` size to `mp.Vector3(nr, 1, nz)`. Flatten the weights from
shape `(nr, nz)`. A block may touch the axis and must stay at nonnegative
radius. Cylindrical gradients support angular modes `m=-1`, `0`, and `+1`
without additional Meep symmetries. Each objective evaluates one mode and
uses `-m` for the adjoint.

For a cylindrical material with off-diagonal permittivity, keep the coupled
stencil outside PML. The adjoint correction requires displacement fields
without polarization subtraction in those chunks and excludes integrated adjoint sources.

At `r=0`, only `Ez` and `Hz` can be nonzero for `m=0`. Only the radial and
azimuthal components can be nonzero for `|m|=1`. A gradient rejects a
nonzero-weight sample of a component that vanishes on the axis. For regional
quadrature, zero-weight axis samples may remain in the observation array.
See [targets](targets.md) for surface weights and eigenmode normalization.

## Field history storage

Each rank stores its forward design history in temporary, memory-mapped files.
Space scales with the number of stored time samples, the number of local field
entries, and the bytes per entry. Tensor stencils may need extra neighboring
samples. Set `TMPDIR` before launching Python or MPI to select scratch storage.

The default `history_dtype=np.complex128` uses `float64` when Meep's fields are
real. Choose `np.complex64` for single-precision histories (`float32` for real
fields). Complex fields require a complex history dtype.
See [TDAObjective](tda-objective.md) and [BroadbandTDAObjective](broadband-tda-objective.md)
for design-history sampling controls.

For a separate low-level sampling task, `centered_grid_coords` returns two
coordinate lists for `FastFieldGrid` or `FastGradientGrid`. Those samplers
require an initialized 2D Cartesian simulation without mirror symmetry.
