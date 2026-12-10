import warnings
from typing import Optional

from autograd import value_and_grad
from autograd.tracer import getval
import autograd.numpy as npa
import meep as mp
import numpy as np
from numpy.typing import NDArray
import scipy.interpolate as spi

from .coords import _is_cylindrical_simulation, _meep_dimensions
from .sampling_grid import (
    FastFieldGrid,
    make_native_tabulated_cubic,
    make_native_tabulated_bspline_bank,
    make_native_tabulated_real_bspline_bank,
    make_native_tabulated_real_cubic_bank,
    merge_indexed_sourcedata,
    shift_native_tabulated_bspline,
)


def _field_component_intensity(*args, spatial_weights=1.0):
    *fields, dt = args
    return (
        0.5
        * dt
        * sum(npa.sum(npa.abs(field) ** 2 * spatial_weights) for field in fields)
    )


def _objective_value_and_grad(problem, objective, *args, need_gradient, argnum=0):
    """Evaluate the real part of a scalar objective and optionally differentiate it."""

    def real_objective(*inputs):
        value = objective(*inputs)
        # Inspect the primal for the warning and keep the projection on Autograd's tape.
        primal = getval(value)
        if np.ndim(primal) != 0:
            raise ValueError("objective must return a scalar")
        if np.iscomplexobj(primal):
            if not problem._warned_complex_objective and np.imag(primal) != 0:
                if mp.my_rank() == 0:
                    warnings.warn(
                        "Objective returned a nonzero imaginary part. "
                        "The objective value and gradient use its real part.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                problem._warned_complex_objective = True
            return npa.real(value)
        return value

    if need_gradient:
        value, derivatives = value_and_grad(real_objective, argnum=argnum)(*args)
    else:
        value, derivatives = real_objective(*args), None
    return float(value), derivatives


def _component_fields(history, components):
    magnetic = tuple(mp.is_magnetic(c) for c in components)
    fields = tuple(np.moveaxis(history, -1, 0))
    if any(magnetic) and not all(magnetic):
        if history.shape[0] < 2:
            raise ValueError(
                "mixed electric/magnetic targets require at least two samples"
            )
        fields = tuple(
            0.5 * (f[:-1] + f[1:]) if is_h else f[:-1]
            for f, is_h in zip(fields, magnetic)
        )
    return fields


def _field_component_fom(
    problem,
    history,
    components,
    dt,
    objective,
    adjoint_signal_fn,
    *,
    need_gradient,
    evaluate_fom=True,
    spatial_weights=None,
):
    """Evaluate ordered field arrays and return covectors on their native Yee clocks."""
    fields = _component_fields(history, components)

    value = None
    if objective is None or objective is _field_component_intensity:
        weights = 1.0 if spatial_weights is None else spatial_weights
        if evaluate_fom:
            value = _field_component_intensity(*fields, dt, spatial_weights=weights)
        if need_gradient:
            covectors = tuple(f.conj() * weights for f in fields)
    else:
        autodiff = need_gradient and adjoint_signal_fn is None
        if evaluate_fom or autodiff:
            value, derivatives = _objective_value_and_grad(
                problem,
                objective,
                *fields,
                dt,
                need_gradient=autodiff,
                argnum=tuple(range(len(fields))),
            )
        if autodiff:
            covectors = tuple(d / dt for d in derivatives)
        elif need_gradient:
            covectors = adjoint_signal_fn(*fields, dt)

    value = float(value) if evaluate_fom else None
    if not need_gradient:
        return value, None
    if np.shape(covectors) != (len(components), *fields[0].shape):
        raise ValueError(
            "adjoint_signal_fn must return one covector per field component "
            "in input order, each matching its field history"
        )
    return value, _component_field_pullback(covectors, history.shape, components)


def _component_field_pullback(covectors, shape, components):
    signals = np.stack(covectors, axis=-1)
    magnetic = tuple(mp.is_magnetic(c) for c in components)
    if not any(magnetic) or all(magnetic):
        return signals
    # Transpose of time centering, including both ends of the H record.
    raw = np.zeros(shape, dtype=np.result_type(signals.dtype, np.float64))
    for i, is_h in enumerate(magnetic):
        if is_h:
            raw[:-1, ..., i] += 0.5 * signals[..., i]
            raw[1:, ..., i] += 0.5 * signals[..., i]
        else:
            raw[:-1, ..., i] = signals[..., i]
    return raw


def _tabulated_cubic_source(times: np.ndarray, values: np.ndarray):
    """Return a native cubic callable."""
    if np.asarray(times).size >= 4:
        spline = spi.make_interp_spline(times, values, k=3)
        coefficients = np.asarray(spline.c)
        if coefficients.ndim == 1:
            coefficients = coefficients[:, np.newaxis]
        return make_native_tabulated_bspline_bank(
            spline.t,
            coefficients,
        )[0]
    spline = spi.CubicSpline(times, values, extrapolate=False)
    return make_native_tabulated_cubic(spline.x, spline.c)


def _tabulated_cubic_sources(times: np.ndarray, values: np.ndarray):
    """Return channel callables sharing one compact coefficient bank."""
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("cubic source values must have shape (time, channel)")
    if values.shape[0] != np.asarray(times).size:
        raise ValueError("cubic source times must match the value rows")
    if values.shape[1] == 0:
        return ()
    if values.shape[0] < 4:
        if np.iscomplexobj(values) and np.any(values.imag != 0.0):
            return tuple(
                _tabulated_cubic_source(times, values[:, channel])
                for channel in range(values.shape[1])
            )
        spline = spi.CubicSpline(
            times,
            np.asarray(values.real, dtype=np.float64),
            axis=0,
            extrapolate=False,
        )
        return make_native_tabulated_real_cubic_bank(spline.x, spline.c)
    complex_values = bool(np.iscomplexobj(values) and np.any(values.imag != 0.0))
    spline = spi.make_interp_spline(
        times,
        values if complex_values else np.asarray(values.real, dtype=np.float64),
        k=3,
        axis=0,
    )
    if complex_values:
        return make_native_tabulated_bspline_bank(
            spline.t,
            spline.c,
        )
    return make_native_tabulated_real_bspline_bank(
        spline.t,
        spline.c,
    )


def _shift_tabulated_cubic_source(source, time_shift: float):
    """Return a shifted view of a compact native cubic B-spline."""
    return shift_native_tabulated_bspline(source, time_shift)


def _time_step_from_simulation(sim: mp.Simulation) -> Optional[float]:
    fields = getattr(sim, "fields", None)
    dt = getattr(fields, "dt", None)
    if dt is not None:
        return float(dt)

    init_sim = getattr(sim, "init_sim", None)
    if callable(init_sim):
        init_sim()
        fields = getattr(sim, "fields", None)
        dt = getattr(fields, "dt", None)
        if dt is not None:
            return float(dt)

    return None


def _simulation_time_step(
    sim: mp.Simulation,
    explicit_dt: Optional[float] = None,
) -> Optional[float]:
    """Return Meep's time step and validate an explicit value."""
    sim_dt = _time_step_from_simulation(sim)
    if sim_dt is None:
        return None if explicit_dt is None else float(explicit_dt)
    if explicit_dt is not None and not np.isclose(
        sim_dt,
        float(explicit_dt),
        rtol=1.0e-12,
        atol=0.0,
    ):
        raise ValueError(
            f"explicit dt={float(explicit_dt):.17g} does not match "
            f"Meep fields.dt={sim_dt:.17g}"
        )
    return sim_dt


def _sample_time_from_simulation(
    sim: mp.Simulation, sample_index: int, sample_dt: float
) -> float:
    meep_time = getattr(sim, "meep_time", None)
    if callable(meep_time):
        return float(meep_time())
    return float(sample_index) * sample_dt


def _adjoint_source_time(sim: mp.Simulation) -> float:
    # round_time is for termination. Its float32 rounding shifts source samples.
    meep_time = getattr(sim, "meep_time", None)
    return float(meep_time() if callable(meep_time) else sim.round_time())


_CARTESIAN_ELECTRIC_COMPONENTS = (mp.Ex, mp.Ey, mp.Ez)
_CARTESIAN_MAGNETIC_COMPONENTS = (mp.Hx, mp.Hy, mp.Hz)
_CYLINDRICAL_ELECTRIC_COMPONENTS = (mp.Er, mp.Ep, mp.Ez)
_CYLINDRICAL_MAGNETIC_COMPONENTS = (mp.Hr, mp.Hp, mp.Hz)


def _is_cartesian_2d_simulation(simulation) -> bool:
    return _meep_dimensions(simulation) == 2


def _target_in_pml(sim, positions, layers):
    grid = getattr(getattr(sim, "fields", None), "user_volume", None)
    if grid is None:
        return False
    axes = [
        (direction, index)
        for direction, index in ((mp.X, 0), (mp.Y, 1), (mp.Z, 2), (mp.R, 0))
        if grid.has_boundary(mp.High, direction)
    ]
    points = np.asarray([tuple(point) for point in positions])
    inside = np.ones(len(points), dtype=bool)
    for direction, index in axes:
        low = grid.boundary_location(mp.Low, direction)
        high = grid.boundary_location(mp.High, direction)
        inside &= (points[:, index] >= low) & (points[:, index] <= high)
    for layer in layers:
        for direction, index in axes:
            if layer.direction not in (mp.ALL, direction):
                continue
            for side in (mp.Low, mp.High):
                if layer.side not in (mp.ALL, side) or not grid.has_boundary(
                    side, direction
                ):
                    continue
                boundary = grid.boundary_location(side, direction)
                in_layer = (
                    points[:, index] < boundary + layer.thickness
                    if side == mp.Low
                    else points[:, index] > boundary - layer.thickness
                )
                if np.any(inside & in_layer):
                    return True
    return False


def _warn_if_target_in_pml(objective, sim, positions):
    """Warn once when a temporal observation lies inside a Meep PML."""
    if objective._warned_pml_target or not len(positions):
        return
    layers = [
        layer
        for layer in getattr(sim, "boundary_layers", ())
        if isinstance(layer, mp.PML) and not isinstance(layer, mp.Absorber)
    ]
    if not layers:
        return
    message = (
        "A time-domain target lies inside a Meep PML. "
        "Its adjoint gradient can be inaccurate."
    )
    status = 0
    if mp.am_master() and _target_in_pml(sim, positions, layers):
        try:
            warnings.warn(message, UserWarning, stacklevel=2)
            status = 1
        except UserWarning:
            status = -1
    if mp.count_processors() > 1:
        # All ranks must leave the evaluation together when warnings are errors.
        status = mp.sum_to_all(status)
    if status < 0:
        raise UserWarning(message)
    objective._warned_pml_target = bool(status)


def _validate_indexed_monitor_support(
    simulation,
    components,
    offsets,
    *,
    positions=(),
    weights=(),
) -> None:
    """Reject unsupported points whose field component is allocated.

    A globally unallocated component is a valid decoupled zero-field channel,
    so it is not treated as an invalid spatial location.
    """
    components = tuple(components)
    offsets = np.asarray(offsets, dtype=np.intp)
    if offsets.shape != (len(components) + 1,):
        raise RuntimeError("indexed monitor offsets do not match monitor points")
    local_support = (np.diff(offsets) > 0).astype(np.float64)
    fields = getattr(simulation, "fields", None)
    have_component = getattr(fields, "have_component", None)
    if callable(have_component):
        local_allocated = np.asarray(
            [bool(have_component(component)) for component in components],
            dtype=np.float64,
        )
    else:
        # Assume components are allocated when Meep does not report allocation.
        local_allocated = np.ones(len(components), dtype=np.float64)
    support_state = np.vstack((local_support, local_allocated))
    if mp.count_processors() > 1:
        support_state = FastFieldGrid.reduce_real_inplace(support_state)
    unsupported = np.flatnonzero((support_state[0] == 0.0) & (support_state[1] > 0.0))
    if unsupported.size and len(positions) and _is_cylindrical_simulation(simulation):
        mode = getattr(simulation, "m", 0) or 0
        unsupported = np.asarray(
            [
                i
                for i in unsupported
                if weights[i] != 0.0
                or not _vanishes_on_cylindrical_axis(components[i], mode, positions[i])
            ]
        )
    if unsupported.size:
        indices = ", ".join(str(int(index)) for index in unsupported)
        raise ValueError(
            f"monitor positions have no interpolation support at indices: {indices}"
        )


def _validate_cylindrical_target_position(position) -> None:
    """Require an `(r, 0, z)` point in the cylindrical half-plane."""
    tolerance = 1.0e-12
    if float(position.x) < -tolerance:
        raise ValueError("cylindrical target positions require nonnegative radius")
    if abs(float(position.y)) > tolerance:
        raise ValueError("cylindrical target positions must lie in the r-z plane")


def _vanishes_on_cylindrical_axis(component: int, m: int, position: mp.Vector3) -> bool:
    if abs(float(position.x)) > 1e-12:
        return False
    if m == 0:
        return component in (mp.Er, mp.Ep, mp.Hr, mp.Hp)
    return abs(m) == 1 and component in (mp.Ez, mp.Hz)


def _validate_cylindrical_axis_target(
    component: int, m: int, position: mp.Vector3, weight: float = 1.0
) -> None:
    """Reject a requested nonzero-weight field constrained to zero on the axis."""
    if weight != 0.0 and _vanishes_on_cylindrical_axis(component, m, position):
        raise ValueError(f"cylindrical component {component} vanishes at r=0 for m={m}")


def _electric_components(
    component: int,
    dimensions: int,
    *,
    cylindrical: bool = False,
    m: int = 0,
) -> tuple[int, ...]:
    """Return electric components required by an isotropic design gradient."""
    if cylindrical:
        valid_components = (
            _CYLINDRICAL_ELECTRIC_COMPONENTS + _CYLINDRICAL_MAGNETIC_COMPONENTS
        )
        if component not in valid_components:
            raise ValueError(
                "exact cylindrical design gradients require an "
                "Er/Ep/Ez/Hr/Hp/Hz target"
            )
        if dimensions != 2:
            raise ValueError(
                "exact cylindrical design gradients require a 2D r-z design"
            )
        if m == 0:
            if component in (mp.Ep, mp.Hr, mp.Hz):
                return (mp.Ep,)
            return (mp.Er, mp.Ez)
        return _CYLINDRICAL_ELECTRIC_COMPONENTS

    valid_components = _CARTESIAN_ELECTRIC_COMPONENTS + _CARTESIAN_MAGNETIC_COMPONENTS
    if component not in valid_components:
        raise ValueError("exact design gradients require an Ex/Ey/Ez/Hx/Hy/Hz target")
    if dimensions == 3:
        return (mp.Ex, mp.Ey, mp.Ez)
    if dimensions != 2:
        raise ValueError("exact design gradients require a 2D or 3D Cartesian design")
    if component in (mp.Ez, mp.Hx, mp.Hy):
        return (mp.Ez,)
    if component in (mp.Hz, mp.Ex, mp.Ey):
        return (mp.Ex, mp.Ey)
    raise AssertionError("unreachable")


def _adjoint_point_sources(
    time_source,
    component: int,
    center: mp.Vector3,
    indexed_stencil=None,
) -> list:
    """Create one adjoint source or an exact indexed point transpose."""
    if indexed_stencil is None:
        return [mp.Source(time_source, component=component, center=center)]

    source_data, weights = indexed_stencil
    weights = np.asarray(weights, dtype=np.complex128)
    if weights.ndim != 1 or len(source_data) != weights.size:
        raise ValueError(
            "indexed point-adjoint stencil must contain one "
            "source-data object per weight"
        )
    grouped_indices = {}
    for index, source_datum in enumerate(source_data):
        try:
            key = (
                int(source_datum.near_fd_comp),
                int(source_datum.fc_idx),
            )
        except (AttributeError, TypeError, ValueError):
            key = ("unbatchable", index)
        grouped_indices.setdefault(key, []).append(index)

    sources = []
    for indices in grouped_indices.values():
        grouped_source_data = [source_data[index] for index in indices]
        source_datum = (
            grouped_source_data[0]
            if len(grouped_source_data) == 1
            else merge_indexed_sourcedata(grouped_source_data)
        )
        sources.append(
            mp.IndexedSource(
                time_source,
                source_datum,
                np.ascontiguousarray(weights[indices], dtype=np.complex128),
            )
        )
    return sources


def _adjoint_indexed_profile_sources(
    time_source,
    point_amplitudes: np.ndarray,
    indexed_stencil,
) -> list:
    """Create batched exact sources for one separable spatial profile."""
    amplitudes = np.asarray(point_amplitudes, dtype=np.complex128)
    offsets, source_data, interpolation_weights = indexed_stencil
    offsets = np.asarray(offsets, dtype=np.intp)
    interpolation_weights = np.asarray(
        interpolation_weights,
        dtype=np.complex128,
    )
    if (
        amplitudes.ndim != 1
        or offsets.shape != (amplitudes.size + 1,)
        or offsets[0] != 0
        or offsets[-1] != interpolation_weights.size
        or len(source_data) != interpolation_weights.size
    ):
        raise ValueError(
            "indexed profile stencil must contain one CSR row per amplitude"
        )

    grouped_entries = {}
    for point_index, point_amplitude in enumerate(amplitudes):
        for entry_index in range(
            int(offsets[point_index]),
            int(offsets[point_index + 1]),
        ):
            source_datum = source_data[entry_index]
            try:
                key = (
                    int(source_datum.near_fd_comp),
                    int(source_datum.fc_idx),
                )
            except (AttributeError, TypeError, ValueError):
                key = ("unbatchable", entry_index)
            grouped_entries.setdefault(key, []).append(
                (
                    source_datum,
                    point_amplitude * interpolation_weights[entry_index],
                )
            )

    sources = []
    for entries in grouped_entries.values():
        grouped_source_data = [entry[0] for entry in entries]
        source_datum = (
            grouped_source_data[0]
            if len(grouped_source_data) == 1
            else merge_indexed_sourcedata(grouped_source_data)
        )
        sources.append(
            mp.IndexedSource(
                time_source,
                source_datum,
                np.ascontiguousarray(
                    [entry[1] for entry in entries],
                    dtype=np.complex128,
                ),
            )
        )
    return sources


class _PointFieldMonitor:
    """Build the adjoint point source for fields recorded by `FastPointMonitor`."""

    def __init__(
        self,
        monitor_position: mp.Vector3,
        component: int,
    ) -> None:
        """Define a point monitor and its matching time-domain adjoint source.

        Args:
            monitor_position: Physical point at which the forward field is
                sampled and the adjoint source is placed.
            component: Meep field component, e.g. `mp.Ez`.
        """
        self.monitor_position = monitor_position
        self.component = component

    @property
    def positions(self) -> tuple[mp.Vector3, ...]:
        return (self.monitor_position,)

    @property
    def sample_shape(self) -> tuple:
        return ()

    @property
    def spatial_weights(self) -> NDArray[np.float64]:
        return np.ones(1, dtype=float)

    def adjoint_sources(
        self,
        adjoint_signal: NDArray[np.complex128],
        sample_times: NDArray[np.float64],
        actual_time: float,
        *,
        component=None,
        indexed_stencil=None,
    ) -> list:
        """Create the time-reversed source from a sampled bilinear covector.

        Args:
            adjoint_signal: Continuous-time adjoint signal sampled on the
                forward monitor time grid.
            sample_times: Forward monitor sample times.
            actual_time: Time-reversal endpoint on the component's source time grid.
            component: Meep source component. Defaults to the monitored component.
            indexed_stencil: Optional exact rank-local monitor-transpose source
                data and weights.

        Returns:
            List of Meep sources to pass back into the simulation factory.
        """
        component = self.component if component is None else component
        source_parity = -1.0 if mp.is_magnetic(component) else 1.0
        adj_sig = source_parity * adjoint_signal[::-1].copy()
        sample_times = np.asarray(sample_times, dtype=float)
        if sample_times.shape[0] != adj_sig.shape[0]:
            raise ValueError("sample_times must match adjoint_signal length")
        t_adj = float(actual_time) - sample_times[::-1]
        adjoint_source = _tabulated_cubic_source(t_adj, adj_sig)
        return _adjoint_point_sources(
            mp.CustomSource(src_func=adjoint_source),
            component,
            self.monitor_position,
            indexed_stencil,
        )


class _RegionFieldMonitor:
    """Exact multi-point field target adapter for TDAObjective."""

    def __init__(
        self,
        positions,
        component: int,
        sample_shape,
        spatial_weights,
    ) -> None:
        """Configure field sampling and spatial integration over a region.

        Args:
            positions: Ordered sample points in Meep coordinates.
            component: Meep field component to sample.
            sample_shape: Spatial dimensions of the field history after the time axis.
            spatial_weights: One quadrature weight per point, in position order.
        """
        self.positions = tuple(positions)
        self.component = component
        self.sample_shape = tuple(sample_shape)
        self.spatial_weights = np.asarray(spatial_weights, dtype=float).reshape(
            self.sample_shape
        )

    def reshape_history(
        self,
        flat_history: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        """Restore the spatial axes of a regional field history.

        Args:
            flat_history: Array with time rows and one column per point in position order.
        """
        flat_history = np.asarray(flat_history)
        return flat_history.reshape((flat_history.shape[0],) + self.sample_shape)

    def adjoint_sources(
        self,
        adjoint_signal: NDArray[np.complex128],
        sample_times: NDArray[np.float64],
        actual_time: float,
        *,
        component=None,
        indexed_stencils,
    ) -> list:
        """Create exact point-specific sources from a regional covector.

        Args:
            adjoint_signal: Covector with time first and one sample per regional point.
            sample_times: Forward monitor times in the order of the covector rows.
            actual_time: Time-reversal endpoint on the component's source time grid.
            component: Meep source component. Defaults to the monitored component.
            indexed_stencils: Rank-local transpose source data and interpolation
                weights for each point, in position order.
        """
        flat_signal = np.asarray(adjoint_signal).reshape(
            (np.asarray(adjoint_signal).shape[0], len(self.positions))
        )
        sample_times = np.asarray(sample_times, dtype=float)
        if sample_times.shape[0] != flat_signal.shape[0]:
            raise ValueError("sample_times must match adjoint_signal length")
        if (
            indexed_stencils is None
            or len(indexed_stencils) != len(self.positions)
            or any(stencil is None for stencil in indexed_stencils)
        ):
            raise ValueError(
                "regional adjoint sources require one exact indexed stencil "
                "per position"
            )

        component = self.component if component is None else component
        source_parity = -1.0 if mp.is_magnetic(component) else 1.0
        flat_signal = source_parity * flat_signal[::-1].copy()
        t_adj = float(actual_time) - sample_times[::-1]
        active_indices = [
            point_index
            for point_index, indexed_stencil in enumerate(indexed_stencils)
            if len(indexed_stencil[0]) != 0
        ]
        time_sources = _tabulated_cubic_sources(
            t_adj,
            flat_signal[:, active_indices],
        )
        sources = []
        for point_index, time_source in zip(active_indices, time_sources):
            position = self.positions[point_index]
            indexed_stencil = indexed_stencils[point_index]
            sources.extend(
                _adjoint_point_sources(
                    mp.CustomSource(src_func=time_source),
                    component,
                    position,
                    indexed_stencil,
                )
            )
        return sources
