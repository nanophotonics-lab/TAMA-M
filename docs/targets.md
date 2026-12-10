# Targets

Each target defines the data that TAMA-M passes to an objective. Use the [single-target scene](tda-objective.md#simulation-and-design) to evaluate the examples on this page.

## Field targets

`FieldTarget` samples one or more electric or magnetic components. Supply a point, a Meep volume, or an ordered sequence of points.

```python
import meep as mp
import tama_m as tm

center = mp.Vector3(1, 0)
size = mp.Vector3(0, 0.8)
point = tm.FieldTarget(center, mp.Ez)
line = tm.FieldTarget(mp.Volume(center=center, size=size), component=(mp.Ez, mp.Hy))
```

A single `Vector3` or zero-size `Volume` gives one value per time step.
A point sequence retains a spatial axis, even with one entry. Use `sample_shape` to reshape explicit points in C order.

An extended volume uses endpoint trapezoidal quadrature at the simulation resolution. Explicit points use unit weights.
The default objective is `0.5 * dt * sum(w * abs(u)**2)`, summed over time, points and components.
Custom callbacks receive the unweighted fields. Include the intended spatial measure in your callback if you integrate over a region.

With `N` recorded samples, each component has shape `(N, *sample_shape)` for a region, or `(N,)` for a point.
When you request both E and H, TAMA-M averages adjacent H samples onto the E time grid. Each component then has `N - 1` time samples.

## Flux targets

`FluxTarget` returns the signed flux through a line in 2D or a plane in 3D.
This target measures the flux through the line defined above, with positive power flowing along +x.

```python
flux = tm.FluxTarget(mp.FluxRegion(center=center, size=size, direction=mp.X))
```

For explicit points, supply a signed axis-unit `normal`. Each point has unit weight unless you supply `spatial_weights`.
A `FluxRegion` supplies trapezoidal weights. Its signed, real `weight` scales the flux.
In cylindrical coordinates the region includes the physical `2*pi*r` factor. Include it yourself for explicit surface quadrature, with zero weight at the axis.

For each time sample, TAMA-M integrates `Re(normal · (conj(E) × H))` with H centered onto E in time.
For real Cartesian fields, this gives instantaneous power. For complex fields or a single cylindrical angular mode, the integral gives a Hermitian flux whose physical power normalization depends on the field convention.
The signed-power history has length `N - 1`. Its default objective is `dt * sum(power)`.
One tangential `component` selects its E/H pair. A sequence must specify complete pairs.
The flux sums the selected field contributions and has no additional phasor factor of one half. To calculate a transmission ratio, normalize to the incident flux.

## Eigenmode coefficient targets

`EigenmodeCoefficientTarget` returns the complex overlap with one fixed reference mode.
The example uses Meep's mode solver for the first mode at frequency 0.75. The port lies outside the design.

```python
mode = tm.EigenmodeCoefficientTarget(
    mp.ModeRegion(center=center, size=size),
    frequency=0.75,
    eig_parity=mp.ODD_Z,
)
```

A `ModeRegion` or a `Volume` defines the integration surface and the default mode-solver aperture.
For explicit points, supply a signed `normal` and quadrature weights for the surface measure.
A Cartesian mode solve with explicit points also needs a `mode_region` that contains all points and a reference `frequency`.
Choose a design-independent, reciprocal, dispersionless, nonmagnetic port for the mode solve.
`mode` is the one-based band index. The default positive normal selects forward propagation.

Alternatively, supply `reference_mode_fields` with both tangential E/H pairs sampled at the target points.
Use zeros for a vanishing pair. Cylindrical ports require these fields and `reference_m` equal to the simulation's `m`.
Explicit cylindrical weights must include `2*pi*r`, as for flux targets.

The reference mode must carry positive power along the normal. When the field equals that mode and the overlap includes all tangential components, `abs(a)**2` equals the modal power.
The coefficient history has `N - 1` samples. The default objective is `dt * sum(abs(a)**2)`.
The optional `component` selects tangential contributions to the overlap. The full reference mode sets the normalization.

## Near-to-far targets

`Near2FarTarget` uses Meep's near-to-far transform at discrete frequencies.
This example records the contribution from one near surface and requests the electric z component at one far point.

```python
far = tm.Near2FarTarget(
    mp.Near2FarRegion(center=center, size=size, direction=mp.X),
    frequencies=(0.70, 0.80),
    far_points=mp.Vector3(10, 0),
    component=mp.Ez,
)
```

Supply one or more finite, axis-aligned near surfaces. Use at least half a grid cell of clearance from PML and cell boundaries.
A cylindrical axial cap may reach the axis. Near surfaces and the far-field propagation region must share one homogeneous, isotropic, lossless medium.
Choose surfaces that capture the radiation you intend to measure.

The callback receives a complex array shaped `(points, frequencies, selected_components)`, here `(1, 2, 1)`.
The last axis follows the requested order. With no selection it contains all six components, E followed by H, in x/y/z or r/φ/z order.
The default objective sums `0.5 * abs(E)**2` over the selected electric components, points and frequencies.
To include magnetic components in the objective, provide a custom callback.

`last_far_fields` retains **all six** components. For `TDAObjective`, it is one array.
For `BroadbandTDAObjective`, it is a tuple containing only the near-to-far arrays in target order.
`last_actual_time` reports the end of the recording, including any extension for sparse design sampling.

Use the direct `SimulationSpec` builder and a fixed mesh. With mirror symmetry, use Meep's default chunk layout.
Cylindrical near-to-far gradients support `m=-1, 0, +1` and use the adjoint angular mode `-m`.
See the [broadband guide](broadband-tda-objective.md) for mixed temporal and spectral observations.
