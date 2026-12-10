from dataclasses import dataclass, field, replace
from collections.abc import Mapping
from types import MappingProxyType
from typing import Callable, Optional, Sequence, Tuple, Union

import meep as mp
import numpy as np

from .chunking import _MEEP_AXES
from .coords import _meep_dimensions
from .flux import _normalize_axis_normal, flux_component_pairs
from .objectives import (
    _CARTESIAN_ELECTRIC_COMPONENTS,
    _CARTESIAN_MAGNETIC_COMPONENTS,
    _CYLINDRICAL_ELECTRIC_COMPONENTS,
    _CYLINDRICAL_MAGNETIC_COMPONENTS,
)


@dataclass
class SimulationSpec:
    """Reusable Meep `Simulation` construction arguments.

    `make` passes `cell_size` and `resolution` to `mp.Simulation`. It passes
    `boundary_layers`, `geometry`, `sources`, `symmetries`, `geometry_center`,
    `chunk_layout`, `dimensions`, `eps_averaging`, `k_point`, `m`, and
    `courant` (as `Courant`) only when they differ from Meep's defaults.
    To set other Meep options, override `make` in a subclass and pass the
    instance as `simulation=spec`. With the built-in `make`, the objectives
    also accept `sim_factory=spec.make`. With a custom factory, adaptive
    chunk balancing is unavailable, gradients are available only for point
    `FieldTarget`s in Cartesian simulations without mirrors, and
    `Near2FarTarget` is not accepted.

    Args:
        cell_size: Meep simulation cell size.
        boundary_layers: Boundary layers passed to `mp.Simulation`.
        geometry: Geometry objects passed to `mp.Simulation`.
        sources: Default source list, or a zero-argument callable returning one.
        resolution: Meep spatial resolution. Defaults to 10.
        courant: Meep Courant factor. Defaults to Meep's default `0.5`.
        geometry_center: Optional Meep `geometry_center`.
        chunk_layout: Optional MPI chunk layout passed to Meep. Leaving this
            unset enables automatic chunk balancing for temporal targets
            without mirrors. The objective keeps the calibrated layout in its
            own copy of the specification. An explicit layout remains
            user-managed.
        dimensions: Optional simulation dimensionality, including
            `mp.CYLINDRICAL`.
        eps_averaging: Optional Meep subpixel averaging flag.
        k_point: Meep boundary-condition selector. The default `False` keeps
            Meep's perfect-metal boundary behavior. Use `mp.Vector3()` for
            normal-incidence Gamma-point periodic boundaries. Nonzero Bloch
            wavevectors are rejected.
        m: Integer angular mode number for cylindrical simulations.
            `TDAObjective` and `BroadbandTDAObjective` gradients support
            `m=-1`, `0`, and `+1`.
        symmetries: Meep `Mirror` objects. Geometry, design updates, and sources
            must obey the specified parity.
    """

    cell_size: mp.Vector3
    boundary_layers: Sequence = ()
    geometry: Sequence = ()
    sources: Union[Sequence, Callable[[], Sequence]] = ()
    resolution: float = 10
    geometry_center: Optional[mp.Vector3] = None
    chunk_layout: Optional[mp.BinaryPartition] = None
    dimensions: Optional[int] = None
    eps_averaging: Optional[bool] = None
    m: int = 0
    courant: float = 0.5
    k_point: Union[bool, mp.Vector3] = False
    symmetries: Sequence = ()

    def __post_init__(self) -> None:
        self.symmetries = tuple(self.symmetries)
        for symmetry in self.symmetries:
            if not isinstance(symmetry, mp.Mirror):
                raise ValueError("symmetries must be mp.Mirror objects")
            if symmetry.phase not in (-1, 1):
                raise ValueError("Mirror phase must be +1 or -1")
        if isinstance(self.resolution, (bool, np.bool_)):
            raise ValueError("resolution must be a positive finite number")
        self.resolution = float(self.resolution)
        if not np.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("resolution must be a positive finite number")
        if isinstance(self.dimensions, (bool, np.bool_)) or self.dimensions not in (
            None,
            1,
            2,
            3,
            mp.CYLINDRICAL,
        ):
            raise ValueError("dimensions must be None, 1, 2, 3, or mp.CYLINDRICAL")
        if isinstance(self.courant, (bool, np.bool_)):
            raise ValueError("courant must be a positive finite number")
        self.courant = float(self.courant)
        if not np.isfinite(self.courant) or self.courant <= 0:
            raise ValueError("courant must be a positive finite number")
        if self.k_point is not False:
            if not isinstance(self.k_point, mp.Vector3):
                raise TypeError("k_point must be False or a Meep Vector3")
            coordinates = np.asarray(
                (self.k_point.x, self.k_point.y, self.k_point.z),
                dtype=np.complex128,
            )
            if not np.all(np.isfinite(coordinates)):
                raise ValueError("k_point coordinates must be finite")
            if np.any(coordinates != 0.0):
                raise ValueError(
                    "SimulationSpec supports only k_point=False or "
                    "Gamma-point k_point=mp.Vector3()"
                )
        self.m = self._normalize_m(self.m)
        if self.m != 0 and not self.is_cylindrical:
            raise ValueError("nonzero m requires dimensions=mp.CYLINDRICAL")

    @property
    def is_cylindrical(self) -> bool:
        """Whether this specification constructs a cylindrical simulation."""
        return self.dimensions == mp.CYLINDRICAL

    @staticmethod
    def _normalize_m(value) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("m must be an integer")
        return int(value)

    def resolve_sources(self, sources=None):
        """Resolve the configured or supplied Meep source sequence.

        Args:
            sources: Replacement source sequence or a callable returning it. The default
                uses the sources stored in this simulation specification.
        """
        selected = self.sources if sources is None else sources
        return selected() if callable(selected) else selected

    def make(
        self,
        sources: Optional[Union[Sequence, Callable[[], Sequence]]] = None,
        *,
        m: Optional[int] = None,
    ) -> mp.Simulation:
        """Create a Meep `Simulation`.

        Args:
            sources: Optional replacement source list. When omitted, the
                bundled `sources` value is used.
            m: Optional angular-mode override used to construct an adjoint
                cylindrical simulation without mutating this specification.

        Returns:
            Newly constructed Meep simulation.
        """
        kwargs = {"cell_size": self.cell_size, "resolution": self.resolution}
        for key, value in (
            ("boundary_layers", list(self.boundary_layers)),
            ("geometry", list(self.geometry)),
            ("sources", self.resolve_sources(sources)),
            ("symmetries", list(self.symmetries)),
        ):
            if value:
                kwargs[key] = value
        selected_m = self.m if m is None else self._normalize_m(m)
        if selected_m != 0 and not self.is_cylindrical:
            raise ValueError("nonzero m requires dimensions=mp.CYLINDRICAL")
        if self.courant != 0.5:
            kwargs["Courant"] = self.courant
        if self.geometry_center is not None and self.geometry_center != mp.Vector3():
            kwargs["geometry_center"] = self.geometry_center
        if self.chunk_layout is not None:
            kwargs["chunk_layout"] = self.chunk_layout
        if self.dimensions not in (None, 3):
            kwargs["dimensions"] = self.dimensions
        if self.eps_averaging not in (None, True):
            kwargs["eps_averaging"] = self.eps_averaging
        if self.k_point is not False:
            kwargs["k_point"] = self.k_point
        if selected_m:
            kwargs["m"] = selected_m
        return mp.Simulation(**kwargs)


def _spec_for_factory(simulation, factory):
    """Recognize the built-in bound constructor even when passed as sim_factory."""
    if simulation is None and getattr(factory, "__func__", None) is SimulationSpec.make:
        return factory.__self__
    return simulation


def _refresh_layout_spec(simulation, run_spec, *, calibrated):
    # Balancers cache the spec by identity. Keep it and refresh the caller's settings.
    layout = run_spec.chunk_layout if calibrated else simulation.chunk_layout
    vars(run_spec).update(vars(simulation))
    run_spec.chunk_layout = layout


def _can_restart_forward(simulation, factory, *, near2far=False):
    """Decide whether the adjoint uses the initialized forward geometry."""
    if (
        not isinstance(simulation, SimulationSpec)
        or getattr(factory, "__func__", None) is not SimulationSpec.make
        or factory != simulation.make
    ):
        return False
    # Indexed near-to-far sources belong to the forward mesh, including any
    # spatial material functions that Meep evaluated when initializing it.
    return near2far or all(
        isinstance(obj.material, (mp.Medium, mp.MaterialGrid))
        for obj in simulation.geometry
    )


_CARTESIAN_FIELDS = _CARTESIAN_ELECTRIC_COMPONENTS + _CARTESIAN_MAGNETIC_COMPONENTS
_CYLINDRICAL_FIELDS = (
    _CYLINDRICAL_ELECTRIC_COMPONENTS + _CYLINDRICAL_MAGNETIC_COMPONENTS
)


def _validate_field_components(components, cylindrical):
    fields = _CYLINDRICAL_FIELDS if cylindrical else _CARTESIAN_FIELDS
    if any(component not in fields for component in components):
        coordinates = "cylindrical" if cylindrical else "Cartesian"
        raise ValueError(
            f"field components must match the {coordinates} coordinate system"
        )


class _ComponentTarget:
    """Normalize the public selection and retain its order for field sampling."""

    component: Optional[Union[int, Sequence[int]]]

    @property
    def _selected_components(self):
        if self.component is None or isinstance(self.component, tuple):
            return self.component
        return (self.component,)

    def __post_init__(self):
        value = self.component
        if value is None:
            return
        if isinstance(value, (set, frozenset, Mapping)):
            raise ValueError("components must be ordered")
        if isinstance(value, (int, np.integer)):
            values = (value,)
        else:
            try:
                values = tuple(value)
            except TypeError:
                raise ValueError(
                    "component must be a Meep E or H component or an ordered sequence"
                ) from None
        fields = _CARTESIAN_FIELDS + _CYLINDRICAL_FIELDS
        if not values or any(
            isinstance(c, (bool, np.bool_))
            or not isinstance(c, (int, np.integer))
            or c not in fields
            for c in values
        ):
            raise ValueError(
                "component must specify one or more Meep E or H components"
            )
        if len(set(values)) != len(values):
            raise ValueError("components must be distinct")
        object.__setattr__(self, "component", values[0] if len(values) == 1 else values)


@dataclass(frozen=True)
class Near2FarTarget(_ComponentTarget):
    """Discrete-frequency far fields from Meep near-surface monitors.

    The objective receives complex fields of shape `(points, frequencies, C)`.
    By default C=6, ordered Ex, Ey, Ez, Hx, Hy, Hz in Cartesian coordinates
    and Er, Ep, Ez, Hr, Hp, Hz in cylindrical coordinates. The optional
    `component` selects and orders the far-field output channels.
    Supply one or more near surfaces. Far-field observations accept a point,
    an ordered point list, or a Meep Volume sampled at the simulation resolution.
    Frequencies and explicit points retain input order.
    The near surfaces and propagation region must share a homogeneous,
    isotropic, lossless medium. Cartesian 2D/3D and cylindrical simulations
    accumulate every time step (DFT decimation factor 1). Cylindrical near
    regions are radial or axial lines in (r, 0, z). Axial caps may reach r=0.
    Cylindrical far points use (r, 0, z) with r >= 0. Design gradients support
    angular modes m=-1, 0, +1.

    Args:
        near_regions: One Meep near-to-far surface or a sequence of surfaces.
        frequencies: Positive Meep frequencies for the near-field Fourier transforms.
        far_points: Observation point, ordered sequence of points, or Meep Volume.
        component: One far-field component or an ordered sequence. The default
            returns all six. A single selection retains a length-one channel axis.
    """

    near_regions: Union[mp.Near2FarRegion, Sequence[mp.Near2FarRegion]]
    frequencies: Sequence[float]
    far_points: Union[mp.Vector3, Sequence[mp.Vector3], mp.Volume]
    component: Optional[Union[int, Sequence[int]]] = field(default=None, kw_only=True)

    def _component_indices(self, cylindrical=False):
        """Indices in Meep's six-channel far-field output, in callback order."""
        fields = _CYLINDRICAL_FIELDS if cylindrical else _CARTESIAN_FIELDS
        selected = self._selected_components
        if selected is None:
            return tuple(range(len(fields)))
        if any(c not in fields for c in selected):
            raise ValueError(
                "far-field components must match the simulation coordinate system"
            )
        return tuple(fields.index(c) for c in selected)

    def __post_init__(self) -> None:
        super().__post_init__()
        regions = (
            (self.near_regions,)
            if isinstance(self.near_regions, mp.Near2FarRegion)
            else tuple(self.near_regions)
        )
        if not regions or any(not isinstance(r, mp.Near2FarRegion) for r in regions):
            raise ValueError("near_regions must contain Meep Near2FarRegion objects")
        if not np.isrealobj(self.frequencies):
            raise ValueError("frequencies must be real")
        frequencies = np.asarray(self.frequencies, dtype=float)
        if (
            frequencies.ndim != 1
            or not frequencies.size
            or not np.all(np.isfinite(frequencies))
            or np.any(frequencies <= 0)
        ):
            raise ValueError(
                "frequencies must be a nonempty sequence of positive finite values"
            )
        object.__setattr__(self, "near_regions", regions)
        object.__setattr__(self, "frequencies", tuple(frequencies.tolist()))
        if isinstance(self.far_points, mp.Volume):
            return
        points = (
            (self.far_points,)
            if isinstance(self.far_points, mp.Vector3)
            else tuple(self.far_points)
        )
        if not points or any(
            not isinstance(p, mp.Vector3)
            or not np.isrealobj(tuple(p))
            or not np.all(np.isfinite(tuple(p)))
            for p in points
        ):
            raise ValueError(
                "far_points must contain finite real Meep Vector3 positions"
            )
        object.__setattr__(self, "far_points", points)

    def _resolve_region(self, simulation, resolution=None):
        if not isinstance(self.far_points, mp.Volume):
            return self
        points, _, _ = _region_quadrature(self.far_points, simulation, resolution)
        return replace(self, far_points=points)


def _resolve_target_region(target, simulation, resolution):
    if isinstance(
        target, (FieldTarget, FluxTarget, EigenmodeCoefficientTarget, Near2FarTarget)
    ):
        return target._resolve_region(simulation, resolution)
    return target


@dataclass(frozen=True)
class FieldTarget(_ComponentTarget):
    """Record one or more field components at a point or across a region.

    A Vector3 or a zero-size Volume selects a single point. An extended Volume
    uses trapezoidal quadrature at the simulation resolution. An explicit
    sequence of points uses unit weights and retains a spatial axis, even
    when it has one entry.
    Regional callbacks receive unweighted samples in the shape of sample_shape.

    Args:
        positions: Meep Vector3, Volume, or ordered sequence of points.
        component: One Meep E or H component, or an ordered sequence to record together.
        sample_shape: Shape of the spatial axes for a regional field history.
    """

    positions: Union[mp.Vector3, mp.Volume, Sequence[mp.Vector3]]
    component: Union[int, Sequence[int]]
    sample_shape: Optional[Tuple[int, ...]] = field(default=None, kw_only=True)
    spatial_weights: Optional[Tuple[float, ...]] = field(default=None, init=False)

    @property
    def is_point(self) -> bool:
        return isinstance(self.positions, mp.Vector3)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.component is None:
            raise ValueError("FieldTarget requires a field component")
        if isinstance(self.positions, mp.Volume) and not any(self.positions.size):
            object.__setattr__(self, "positions", self.positions.center)

        if self.is_point and self.sample_shape is not None:
            raise ValueError("sample_shape applies to a regional field target")
        if isinstance(self.positions, mp.Volume):
            return
        positions = (self.positions,) if self.is_point else tuple(self.positions)
        if not positions:
            raise ValueError("FieldTarget positions must not be empty")
        for p in positions:
            if not isinstance(p, mp.Vector3):
                raise TypeError(
                    "FieldTarget positions must contain Meep Vector3 values"
                )
            coords = np.asarray(tuple(p))
            if np.iscomplexobj(coords):
                raise TypeError("FieldTarget positions must have real coordinates")
            try:
                coords = coords.astype(float)
            except (ValueError, TypeError) as exc:
                raise TypeError(
                    "FieldTarget positions must have numeric coordinates"
                ) from exc
            if not np.all(np.isfinite(coords)):
                raise ValueError("FieldTarget positions must have finite coordinates")
        if self.is_point:
            return

        if self.sample_shape is None:
            sample_shape = (len(positions),)
        else:
            sample_shape = tuple(self.sample_shape)
            if any(
                isinstance(count, bool)
                or not isinstance(count, (int, np.integer))
                or count <= 0
                for count in sample_shape
            ):
                raise ValueError(
                    "FieldTarget sample_shape entries must be positive integers"
                )
            if int(np.prod(sample_shape, dtype=np.int64)) != len(positions):
                raise ValueError("FieldTarget sample_shape must match positions")

        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "sample_shape", sample_shape)
        object.__setattr__(self, "spatial_weights", (1.0,) * len(positions))

    def _resolve_region(self, simulation, resolution=None):
        if not isinstance(self.positions, mp.Volume):
            return self
        points, weights, shape = _region_quadrature(
            self.positions, simulation, resolution
        )
        if not np.all(np.isfinite(weights)) or not np.any(weights > 0):
            raise ValueError("FieldTarget volume must have finite, positive measure")
        target = replace(
            self,
            positions=points,
            sample_shape=shape if self.sample_shape is None else self.sample_shape,
        )
        object.__setattr__(target, "spatial_weights", tuple(weights.tolist()))
        return target


def _region_axes(simulation):
    if not hasattr(simulation, "cell_size"):
        raise ValueError(
            "A Meep region requires simulation geometry or explicit positions"
        )
    return _MEEP_AXES[_meep_dimensions(simulation)]


def _region_quadrature(region, simulation, resolution=None):
    """Return the Cartesian-product samples, trapezoidal weights, and shape."""
    axes = _region_axes(simulation)
    cylindrical = axes == (0, 2)
    resolution = getattr(simulation, "resolution", resolution)
    center = np.asarray(tuple(region.center))
    size = np.asarray(tuple(region.size))
    if (
        np.iscomplexobj(center)
        or np.iscomplexobj(size)
        or not np.all(np.isfinite((center, size)))
        or np.any(size < 0)
    ):
        raise ValueError(
            "Meep regions require a finite real center and nonnegative finite size"
        )
    if any(center[i] != 0 or size[i] != 0 for i in range(3) if i not in axes):
        raise ValueError(
            "Meep region extends outside the active simulation coordinates"
        )
    if cylindrical and center[0] < size[0] / 2:
        raise ValueError("cylindrical region extends below r=0")

    coordinates, weights = [], []
    for midpoint, length in zip(center, size):
        if length == 0:
            coordinates.append([midpoint])
            weights.append([1.0])
            continue
        # A grid-aligned span can round one ULP above an integer.
        intervals = max(1, int(np.ceil(np.nextafter(length * resolution, 0.0))))
        endpoints = (midpoint - length / 2, midpoint + length / 2)
        coordinates.append(np.linspace(*endpoints, intervals + 1))
        axis_weights = np.full(intervals + 1, length / intervals)
        axis_weights[[0, -1]] *= 0.5
        weights.append(axis_weights)

    positions, spatial_weights = [], []
    shape = tuple(len(axis) for axis in coordinates)
    for i, j, k in np.ndindex(*shape):
        point = mp.Vector3(coordinates[0][i], coordinates[1][j], coordinates[2][k])
        weight = weights[0][i] * weights[1][j] * weights[2][k]
        if cylindrical:
            weight *= 2 * np.pi * point.x
        positions.append(point)
        spatial_weights.append(weight)
    return (
        positions,
        np.asarray(spatial_weights),
        tuple(n for n in shape if n > 1) or (1,),
    )


def _surface_normal(region, simulation, normal=None):
    """Infer an oriented axis normal for a Cartesian or cylindrical surface."""
    axes = _region_axes(simulation)
    size = tuple(region.size)
    axis = getattr(region, "direction", mp.AUTOMATIC)
    if axes == (0, 2) and axis == mp.R:
        axis = 0
    sign = 1
    if normal is not None:
        explicit_axis, sign = _normalize_axis_normal(normal)
        if axis not in (mp.AUTOMATIC, explicit_axis):
            raise ValueError("region direction conflicts with target normal")
        axis = explicit_axis
    if axis == mp.AUTOMATIC:
        normals = [i for i in axes if size[i] == 0]
        if len(normals) != 1:
            raise ValueError("ambiguous surface normal. Specify a normal direction")
        axis = normals[0]
    if axis not in axes or size[axis] != 0:
        raise ValueError("region direction must be normal to the surface")
    coordinates = [0, 0, 0]
    coordinates[axis] = sign
    return mp.Vector3(*coordinates)


@dataclass(frozen=True)
class FluxTarget(_ComponentTarget):
    """Signed Poynting functional through a surface.

    Args:
        positions: Ordered physical points or a Meep FluxRegion. A region
            uses endpoint trapezoidal quadrature at the simulation resolution,
            including the physical `2*pi*r` measure in cylindrical coordinates.
        normal: Signed axis unit vector defining positive power flow. Required
            for explicit points. A region takes its normal from its direction
            or geometry and multiplies the flux by its real weight.
        component: Tangential field selecting its signed E/H flux term, or a sequence
            specifying complete pairs. The default sums both terms.
        spatial_weights: For explicit points, nonnegative quadrature weights with
            one entry per position. The default assigns unit weight to every
            point. Cylindrical weights must include the full physical
            `2*pi*r` measure. Complex and single-mode cylindrical fields yield
            a modal functional rather than automatically normalized total
            physical power.
    """

    positions: Union[Sequence[mp.Vector3], mp.FluxRegion]
    normal: Optional[mp.Vector3] = None
    spatial_weights: Optional[Sequence[float]] = None
    component: Optional[Union[int, Sequence[int]]] = field(default=None, kw_only=True)

    def _component_pairs(self, cylindrical=False):
        """Selected signed Poynting terms for the surface normal."""
        pairs = flux_component_pairs(self.normal, cylindrical=cylindrical)
        if self._selected_components is None:
            return pairs
        selected = set(self._selected_components)
        if len(selected) == 1:
            for pair in pairs:
                if self.component in pair[:2]:
                    return (pair,)
        pairs = tuple(p for p in pairs if p[0] in selected and p[1] in selected)
        if {
            c for electric, magnetic, _ in pairs for c in (electric, magnetic)
        } != selected:
            raise ValueError(
                "flux components must form complete tangential E/H pairs for the normal"
            )
        return pairs

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.positions, mp.FluxRegion):
            if self.spatial_weights is not None:
                raise ValueError("FluxRegion supplies its own quadrature weights")
            return
        positions = tuple(self.positions)
        if not positions:
            raise ValueError("FluxTarget positions must not be empty")
        if any(
            not all(hasattr(position, axis) for axis in ("x", "y", "z"))
            for position in positions
        ):
            raise TypeError("FluxTarget positions must contain Meep Vector3 values")
        for position in positions:
            raw_coordinates = np.asarray((position.x, position.y, position.z))
            if np.iscomplexobj(raw_coordinates):
                raise TypeError("FluxTarget positions must have real coordinates")
            try:
                coordinates = np.asarray(raw_coordinates, dtype=float)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    "FluxTarget positions must have numeric coordinates"
                ) from exc
            if not np.all(np.isfinite(coordinates)):
                raise ValueError("FluxTarget positions must have finite coordinates")

        axis, orientation = _normalize_axis_normal(self.normal)
        normal_coordinates = [0.0, 0.0, 0.0]
        normal_coordinates[axis] = orientation

        if self.spatial_weights is None:
            spatial_weights = np.ones(len(positions), dtype=float)
        else:
            raw_spatial_weights = np.asarray(self.spatial_weights)
            if np.iscomplexobj(raw_spatial_weights):
                raise TypeError("FluxTarget spatial_weights must be real")
            spatial_weights = np.asarray(
                raw_spatial_weights,
                dtype=float,
            ).reshape(-1)
            if spatial_weights.size != len(positions):
                raise ValueError("FluxTarget spatial_weights must match positions")
            if (
                not np.all(np.isfinite(spatial_weights))
                or np.any(spatial_weights < 0.0)
                or not np.any(spatial_weights > 0.0)
            ):
                raise ValueError(
                    "FluxTarget spatial_weights must be finite, "
                    "nonnegative, and contain a positive value"
                )

        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "normal", mp.Vector3(*normal_coordinates))
        object.__setattr__(
            self,
            "spatial_weights",
            tuple(float(value) for value in spatial_weights),
        )

    def _resolve_region(self, simulation, resolution=None):
        """Sample a Meep region in the coordinate system of the simulation."""
        region = self.positions
        if not isinstance(region, mp.FluxRegion):
            return self
        scale = region.weight.real
        if region.weight.imag or not np.isfinite(scale) or scale == 0:
            raise ValueError("FluxRegion weight must be finite, real, and nonzero")
        normal = _surface_normal(region, simulation, self.normal)
        positions, weights, _ = _region_quadrature(region, simulation, resolution)
        return FluxTarget(
            positions,
            normal * np.sign(scale),
            weights * abs(scale),
            component=self.component,
        )


@dataclass(frozen=True)
class EigenmodeCoefficientTarget(_ComponentTarget):
    """Time-domain overlap with a fixed reference eigenmode.

    Args:
        positions: Ordered quadrature points, a Meep ModeRegion, or a Volume.
            A region supplies the integration surface and default eigenmode volume.
            Region samples are ordered by increasing x, y, z with z varying
            fastest. Region quadrature includes both endpoints on each axis.
        normal: Signed axis unit vector selecting the propagation direction.
            For a region it defaults to the positive surface normal.
            A cylindrical target accepts only radial or axial normals.
        component: One tangential field or an ordered sequence contributing to the
            overlap. By default all tangential fields contribute. The normalization
            uses the full reference mode.
        mode_region: Optional Cartesian line or plane supplied to Meep's eigenmode
            solver. Use it when the eigensolve aperture differs from the
            integration surface. It must be normal to `normal` and contain
            every position.
            It must not intersect design-dependent material because the solved
            reference profile is fixed after its first evaluation. The port
            medium must be reciprocal. Explicit points require this volume
            and `frequency` when `reference_mode_fields` is omitted.
        frequency: Optional positive reference frequency for the fixed
            eigenmode. Required with `mode_region` when
            `reference_mode_fields` is omitted.
        mode: Positive one-based Meep eigenmode band index.
        spatial_weights: Optional nonnegative quadrature weights for explicit
            points, defaulting to one per point. Regions use automatic
            trapezoidal weights. Supplied cylindrical weights must include
            the full physical `2*pi*r` measure.
        eig_parity: Meep eigenmode parity bit mask.
        eig_resolution: Nonnegative Meep eigenmode-solver resolution. Zero
            selects Meep's default.
        eig_tolerance: Positive Meep eigenmode-solver tolerance.
        reference_mode_fields: Optional fixed reference-mode samples keyed by
            Meep field component. Each one-dimensional array must follow
            `positions`. Cylindrical simulations require this input because
            Meep's eigenmode solver does not support cylindrical coordinates.
            Supply both tangential E/H pairs. Zero arrays may
            represent a vanishing pair.
        reference_m: Angular mode represented by cylindrical
            `reference_mode_fields`. It must match the forward simulation's
            `m` and requires `reference_mode_fields`.
    """

    positions: Union[Sequence[mp.Vector3], mp.ModeRegion, mp.Volume]
    normal: Optional[mp.Vector3] = None
    mode_region: Optional[mp.Volume] = None
    frequency: Optional[float] = None
    mode: int = 1
    spatial_weights: Optional[Sequence[float]] = None
    eig_parity: int = mp.NO_PARITY
    eig_resolution: float = 0
    eig_tolerance: float = 1e-12
    reference_mode_fields: Optional[Mapping[int, Sequence[complex]]] = None
    reference_m: Optional[int] = None
    component: Optional[Union[int, Sequence[int]]] = field(default=None, kw_only=True)

    def _field_components(self, cylindrical=False):
        """Simulated tangential components used in the overlap numerator."""
        pairs = flux_component_pairs(self.normal, cylindrical=cylindrical)
        tangential = tuple(
            c for electric, magnetic, _ in pairs for c in (electric, magnetic)
        )
        selected = self._selected_components
        if selected is None:
            return tangential
        if any(c not in tangential for c in selected):
            raise ValueError(
                "modal components must be tangential to the target surface"
            )
        return selected

    def _resolve_region(self, simulation, resolution=None):
        region = self.positions
        if not isinstance(region, (mp.ModeRegion, mp.Volume)):
            return self
        normal = _surface_normal(region, simulation, self.normal)
        positions, weights, _ = _region_quadrature(region, simulation, resolution)
        volume = self.mode_region
        if volume is None and self.reference_mode_fields is None:
            volume = (
                region
                if isinstance(region, mp.Volume)
                else mp.Volume(region.center, region.size)
            )
        return replace(
            self,
            positions=positions,
            normal=normal,
            mode_region=volume,
            spatial_weights=weights,
        )

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.positions, (mp.ModeRegion, mp.Volume)):
            if self.spatial_weights is not None:
                raise ValueError("Mode regions supply their own quadrature weights")
            if isinstance(self.positions, mp.ModeRegion) and self.positions.weight != 1:
                raise ValueError(
                    "ModeRegion weight must be 1. Use normal to select propagation direction"
                )
            if self.reference_mode_fields is None and self.frequency is None:
                raise ValueError(
                    "EigenmodeCoefficientTarget requires frequency or reference_mode_fields"
                )
            return
        try:
            surface = FluxTarget(
                self.positions,
                self.normal,
                self.spatial_weights,
            )
        except (TypeError, ValueError) as exc:
            message = str(exc).replace(
                "FluxTarget",
                "EigenmodeCoefficientTarget",
            )
            raise type(exc)(message) from exc
        positions = surface.positions
        normal = surface.normal
        spatial_weights = surface.spatial_weights
        axis, _ = _normalize_axis_normal(normal)
        position_coordinates = np.asarray(
            [(position.x, position.y, position.z) for position in positions],
            dtype=float,
        )

        reference_mode_fields = self.reference_mode_fields
        if reference_mode_fields is None and (
            self.mode_region is None or self.frequency is None
        ):
            raise ValueError(
                "EigenmodeCoefficientTarget requires mode_region and "
                "frequency or reference_mode_fields"
            )

        if self.mode_region is not None:
            if not isinstance(self.mode_region, mp.Volume):
                raise TypeError(
                    "EigenmodeCoefficientTarget mode_region must be a Meep Volume"
                )
            region_center = np.asarray(
                (
                    self.mode_region.center.x,
                    self.mode_region.center.y,
                    self.mode_region.center.z,
                ),
                dtype=float,
            )
            region_size = np.asarray(
                (
                    self.mode_region.size.x,
                    self.mode_region.size.y,
                    self.mode_region.size.z,
                ),
                dtype=float,
            )
            if (
                not np.all(np.isfinite(region_center))
                or not np.all(np.isfinite(region_size))
                or np.any(region_size < 0.0)
            ):
                raise ValueError(
                    "EigenmodeCoefficientTarget mode_region center and size "
                    "must be finite with nonnegative size"
                )
            tolerance = 1.0e-12
            if abs(region_size[axis]) > tolerance:
                raise ValueError(
                    "EigenmodeCoefficientTarget mode_region must have zero size "
                    "along normal"
                )
            tangential_axes = tuple(index for index in range(3) if index != axis)
            if not any(region_size[index] > tolerance for index in tangential_axes):
                raise ValueError(
                    "EigenmodeCoefficientTarget mode_region must have positive "
                    "tangential extent"
                )
            region_low = region_center - 0.5 * region_size - tolerance
            region_high = region_center + 0.5 * region_size + tolerance
            if np.any(position_coordinates < region_low) or np.any(
                position_coordinates > region_high
            ):
                raise ValueError(
                    "EigenmodeCoefficientTarget positions must lie in mode_region"
                )

        def real_solver_setting(name, value, *, allow_zero):
            if np.iscomplexobj(np.asarray(value)):
                raise TypeError(f"EigenmodeCoefficientTarget {name} must be real")
            try:
                normalized = float(value)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"EigenmodeCoefficientTarget {name} must be a real scalar"
                ) from exc
            invalid_sign = normalized < 0.0 if allow_zero else normalized <= 0.0
            if not np.isfinite(normalized) or invalid_sign:
                bound = "nonnegative" if allow_zero else "positive"
                raise ValueError(
                    f"EigenmodeCoefficientTarget {name} must be finite and {bound}"
                )
            return normalized

        frequency = (
            None
            if self.frequency is None
            else real_solver_setting(
                "frequency",
                self.frequency,
                allow_zero=False,
            )
        )

        if (
            isinstance(self.mode, (bool, np.bool_))
            or not isinstance(self.mode, (int, np.integer))
            or self.mode <= 0
        ):
            raise ValueError(
                "EigenmodeCoefficientTarget mode must be a positive integer"
            )
        if (
            isinstance(self.eig_parity, (bool, np.bool_))
            or not isinstance(self.eig_parity, (int, np.integer))
            or self.eig_parity < 0
        ):
            raise ValueError(
                "EigenmodeCoefficientTarget eig_parity must be a nonnegative integer"
            )

        eig_resolution = real_solver_setting(
            "eig_resolution",
            self.eig_resolution,
            allow_zero=True,
        )
        eig_tolerance = real_solver_setting(
            "eig_tolerance",
            self.eig_tolerance,
            allow_zero=False,
        )

        normalized_reference_fields = None
        if reference_mode_fields is not None:
            if not isinstance(reference_mode_fields, Mapping):
                raise TypeError(
                    "EigenmodeCoefficientTarget reference_mode_fields must "
                    "map Meep components to arrays"
                )
            if not reference_mode_fields:
                raise ValueError(
                    "EigenmodeCoefficientTarget reference_mode_fields must "
                    "not be empty"
                )
            normalized_reference_fields = {}
            for component, values in reference_mode_fields.items():
                if isinstance(component, (bool, np.bool_)) or not isinstance(
                    component, (int, np.integer)
                ):
                    raise TypeError(
                        "EigenmodeCoefficientTarget reference_mode_fields "
                        "keys must be Meep components"
                    )
                try:
                    field_values = np.asarray(
                        values,
                        dtype=np.complex128,
                    )
                except (TypeError, ValueError) as exc:
                    raise TypeError(
                        "EigenmodeCoefficientTarget reference_mode_fields "
                        "values must be numeric"
                    ) from exc
                if field_values.ndim != 1 or field_values.size != len(positions):
                    raise ValueError(
                        "EigenmodeCoefficientTarget reference_mode_fields "
                        "must match positions"
                    )
                if not np.all(np.isfinite(field_values)):
                    raise ValueError(
                        "EigenmodeCoefficientTarget reference_mode_fields "
                        "must be finite"
                    )
                normalized_reference_fields[int(component)] = tuple(
                    complex(value) for value in field_values
                )
            normalized_reference_fields = MappingProxyType(normalized_reference_fields)

        reference_m = self.reference_m
        if reference_m is not None:
            if isinstance(reference_m, (bool, np.bool_)) or not isinstance(
                reference_m, (int, np.integer)
            ):
                raise ValueError(
                    "EigenmodeCoefficientTarget reference_m must be an integer"
                )
            reference_m = int(reference_m)
            if normalized_reference_fields is None:
                raise ValueError(
                    "EigenmodeCoefficientTarget reference_m requires "
                    "reference_mode_fields"
                )

        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "frequency", frequency)
        object.__setattr__(self, "mode", int(self.mode))
        object.__setattr__(self, "eig_parity", int(self.eig_parity))
        object.__setattr__(self, "eig_resolution", eig_resolution)
        object.__setattr__(self, "eig_tolerance", eig_tolerance)
        object.__setattr__(
            self,
            "reference_mode_fields",
            normalized_reference_fields,
        )
        object.__setattr__(self, "reference_m", reference_m)
        object.__setattr__(
            self,
            "spatial_weights",
            spatial_weights,
        )
