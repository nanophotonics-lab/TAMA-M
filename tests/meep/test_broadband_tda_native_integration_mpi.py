from contextlib import contextmanager

import autograd.numpy as npa
from autograd.extend import defvjp, primitive
from _objective_test_helpers import custom_make_spec
import meep as mp
import numpy as np
import pytest
import scipy.interpolate as spi

import tama_m as tm
import tama_m.broadband_tda_objective as broadband_module
from tama_m.sampling_grid import FastPointMonitor as _NativePointMonitor


class _ReferencePointMonitor:
    def __init__(self, sim, component, positions):
        self.sim = sim
        self.component = component
        self.positions = positions
        self._native_monitor = _NativePointMonitor(
            sim,
            component,
            positions,
        )

    def sample(self):
        return np.asarray(
            [
                self.sim.get_field_point(self.component, position)
                for position in self.positions
            ]
        )

    def sample_history_into(self, destination):
        values = self.sample()
        destination[:] = (
            values.real if np.issubdtype(destination.dtype, np.floating) else values
        )

    @staticmethod
    def reduce_history(history):
        return history

    def indexed_transpose_stencil(self):
        return self._native_monitor.indexed_transpose_stencil()


def _reference_cubic_source(times, values):
    values = np.asarray(values)
    is_real = not np.iscomplexobj(values) or not np.any(values.imag != 0.0)
    interpolation = spi.interp1d(
        times,
        values.real if is_real else values,
        kind="cubic",
        fill_value=0.0 if is_real else 0j,
        bounds_error=False,
    )
    if is_real:
        return lambda time: float(interpolation(time))
    return lambda time: complex(interpolation(time))


def _reference_cubic_sources(times, values):
    values = np.asarray(values)
    return tuple(
        _reference_cubic_source(times, values[:, channel])
        for channel in range(values.shape[1])
    )


def _reference_shifted_cubic_source(source, time_shift):
    return lambda time: source(time - time_shift)


def _reference_forward_loop(
    sim,
    monitor_bindings,
    native_history,
    *,
    run_until,
    sampling_interval,
    fine_step_count,
):
    """Reference per-step Python forward recording."""
    state = {"sample_count": 0, "design_count": 0}
    monitor_times = []
    design_capacity = fine_step_count // sampling_interval + 1

    def record(active_simulation):
        sample_index = state["sample_count"]
        for monitor, history in monitor_bindings:
            monitor.sample_history_into(history[sample_index])
        monitor_times.append(active_simulation.round_time())
        if native_history is not None and sample_index % sampling_interval == 0:
            native_history.sample_forward(
                active_simulation,
                state["design_count"],
                design_capacity,
            )
            state["design_count"] += 1
        state["sample_count"] += 1

    sim.run(record, until=run_until)
    assert state["sample_count"] == fine_step_count + 1
    return (
        state["sample_count"],
        state["design_count"],
        np.asarray(monitor_times, dtype=float),
        0.0,
    )


@contextmanager
def _reference_python_paths():
    original_monitor = broadband_module.FastPointMonitor
    original_sources = broadband_module._tabulated_cubic_sources
    original_shift = broadband_module._shift_tabulated_cubic_source
    original_forward_loop = broadband_module._run_native_forward_loop
    try:
        broadband_module.FastPointMonitor = _ReferencePointMonitor
        broadband_module._tabulated_cubic_sources = _reference_cubic_sources
        broadband_module._shift_tabulated_cubic_source = _reference_shifted_cubic_source
        broadband_module._run_native_forward_loop = _reference_forward_loop
        yield
    finally:
        broadband_module.FastPointMonitor = original_monitor
        broadband_module._tabulated_cubic_sources = original_sources
        broadband_module._shift_tabulated_cubic_source = original_shift
        broadband_module._run_native_forward_loop = original_forward_loop


def _make_objective(
    custom_make=False,
    use_simulation_spec=False,
    max_frequency=None,
    t_final=1.0,
    reconstruction_window="kaiser",
    source_amplitude=1.0,
    force_complex_fields=False,
    mixed_targets=False,
    regional_targets=False,
    flux_targets=False,
    eigenmode_targets=False,
    flux_target_positions=None,
    flux_target_normals=None,
    regional_target_positions=None,
    band_indices=None,
    target_history_block_size=None,
    full_vector_sources=False,
    objective=None,
):
    resolution = 8
    dt = 0.5 / resolution
    cell_size = mp.Vector3(6, 6)
    source_position = mp.Vector3(-1.1, -0.3)
    monitor_positions = [mp.Vector3(0.7, -0.4), mp.Vector3(0.7, 0.4)]
    layout = (
        mp.BinaryPartition(data=[(mp.X, 0.0), 0, 1])
        if mp.count_processors() == 2
        else None
    )
    forward_source_components = (
        (mp.Ez, mp.Hz) if full_vector_sources else (mp.Hz if mixed_targets else mp.Ez,)
    )
    forward_sources = [
        mp.Source(
            mp.GaussianSource(frequency=1.5, fwidth=1.0),
            component=source_component,
            center=source_position,
            amplitude=source_amplitude,
        )
        for source_component in forward_source_components
    ]
    air = mp.Medium(epsilon=1.0)
    dielectric = mp.Medium(epsilon=2.0)
    design_center = mp.Vector3()
    design_size = mp.Vector3(1.0, 1.0)
    material_grid = mp.MaterialGrid(
        mp.Vector3(2, 2),
        air,
        dielectric,
    )
    design = mp.Block(center=design_center, size=design_size, material=material_grid)
    geometry = [design]

    def sim_factory(sources=None):
        return mp.Simulation(
            cell_size=cell_size,
            resolution=resolution,
            chunk_layout=layout,
            geometry=geometry,
            sources=forward_sources if sources is None else sources,
            force_complex_fields=force_complex_fields,
            eps_averaging=False,
        )

    simulation_args = (
        {
            "simulation": tm.SimulationSpec(
                cell_size=cell_size,
                geometry=geometry,
                sources=forward_sources,
                resolution=resolution,
                chunk_layout=layout,
                eps_averaging=False,
            )
        }
        if (
            use_simulation_spec
            or custom_make
            or regional_targets
            or flux_targets
            or eigenmode_targets
        )
        else {"sim_factory": sim_factory}
    )
    if custom_make:
        custom_make_spec(simulation_args["simulation"])
    selected_band_indices = (
        tuple(range(2)) if band_indices is None else tuple(band_indices)
    )
    flux_target_positions = (
        (
            (mp.Vector3(0.0, -0.4),),
            (mp.Vector3(0.0, 0.4),),
        )
        if flux_target_positions is None
        else flux_target_positions
    )
    regional_target_positions = (
        (
            (mp.Vector3(0.0, -0.5), mp.Vector3(0.12, -0.35)),
            (
                mp.Vector3(0.0, 0.25),
                mp.Vector3(-0.1, 0.4),
                mp.Vector3(0.1, 0.5),
            ),
        )
        if regional_target_positions is None
        else regional_target_positions
    )
    target_args = (
        {
            "targets": [
                tm.EigenmodeCoefficientTarget(
                    positions=(
                        mp.Vector3(0.7, -0.4),
                        mp.Vector3(0.7, 0.4),
                    ),
                    normal=mp.Vector3(1.0),
                    mode_region=mp.Volume(
                        center=mp.Vector3(0.7),
                        size=mp.Vector3(0.0, 4.0),
                    ),
                    frequency=(1.65, 1.25)[band_index],
                    spatial_weights=(0.5, 0.5),
                    eig_parity=mp.ODD_Z,
                )
                for band_index in selected_band_indices
            ]
        }
        if eigenmode_targets
        else (
            {
                "targets": [
                    tm.FluxTarget(
                        flux_target_positions[band_index],
                        normal=(
                            mp.Vector3(1.0)
                            if flux_target_normals is None
                            else flux_target_normals[band_index]
                        ),
                    )
                    for band_index in selected_band_indices
                ]
            }
            if flux_targets
            else (
                {
                    "targets": [
                        tm.FieldTarget(
                            monitor_positions[0],
                            mp.Ex,
                        ),
                        tm.FieldTarget(
                            monitor_positions[1],
                            mp.Ey,
                        ),
                    ]
                }
                if mixed_targets
                else (
                    {
                        "targets": [
                            tm.FieldTarget(
                                regional_target_positions[band_index],
                                mp.Ez,
                                sample_shape=(
                                    len(regional_target_positions[band_index]),
                                ),
                            )
                            for band_index in selected_band_indices
                        ]
                    }
                    if regional_targets
                    else {
                        "targets": [
                            tm.FieldTarget(
                                monitor_positions[i],
                                mp.Ez,
                            )
                            for i in selected_band_indices
                        ],
                    }
                )
            )
        )
    )
    return tm.BroadbandTDAObjective(
        design=design,
        t_final=t_final,
        wavelength_bands=[
            ((0.5, 0.7), (0.7, 0.9))[band_index] for band_index in selected_band_indices
        ],
        objective=objective,
        kernel_length=5,
        dt=dt,
        max_frequency=max_frequency,
        reconstruction_window=reconstruction_window,
        target_history_block_size=target_history_block_size,
        **simulation_args,
        **target_args,
    )


def _use_serial_target_transforms(objective):
    objective._distributed_filter_monitor_signals = objective.filter_monitor_signals

    def serial_transform(signals, transform, *, output_time_count=None):
        if output_time_count is None:
            output_time_count = signals.shape[0]
        result = np.empty(
            (output_time_count, signals.shape[1]),
            dtype=signals.dtype,
        )
        for target_index, target_slice in enumerate(objective._target_slices):
            transformed = np.asarray(transform(target_index))
            result[:, target_slice] = transformed.reshape(
                transformed.shape[0],
                -1,
            )
        return result

    objective._distributed_target_transform = serial_transform


@pytest.mark.parametrize("target_kind", ("regional", "flux"))
def test_blockwise_builtin_target_history_matches_serial_reference(target_kind):
    if mp.count_processors() != 1:
        pytest.skip("serial parity check")
    target_args = (
        {"regional_targets": True}
        if target_kind == "regional"
        else {"flux_targets": True, "full_vector_sources": True}
    )
    x = np.full(4, 0.5)
    reference_value, reference_gradient = _make_objective(
        use_simulation_spec=True,
        **target_args,
    ).evaluate(x)
    blockwise = _make_objective(
        use_simulation_spec=True,
        target_history_block_size=1,
        **target_args,
    )
    value, gradient = blockwise.evaluate(x)

    assert blockwise.last_target_history_mode == "distributed"
    assert blockwise.last_target_history_layout["peak_work_columns"] <= 1
    assert np.allclose(value, reference_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        gradient,
        reference_gradient,
        rtol=1.0e-10,
        atol=1.0e-12,
    )


def test_custom_regional_callback_uses_full_history():
    if mp.count_processors() != 1:
        pytest.skip("serial fallback check")
    x = np.full(4, 0.5)
    regions = (
        (mp.Vector3(-0.4, -0.2), mp.Vector3(-0.4, 0.2)),
        (mp.Vector3(0.4, -0.2), mp.Vector3(0.4, 0.2)),
    )
    reference_value, reference_gradient = _make_objective(
        use_simulation_spec=True,
        regional_targets=True,
        regional_target_positions=regions,
    ).evaluate(x)
    objective = _make_objective(
        use_simulation_spec=True,
        regional_targets=True,
        regional_target_positions=regions,
        target_history_block_size=1,
        objective=_summed_field_energy,
    )
    value, gradient = objective.evaluate(x)

    assert objective.last_target_history_mode == "full_history"
    assert objective.last_target_history_layout is None
    assert np.allclose(value, reference_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        gradient,
        reference_gradient,
        rtol=1.0e-10,
        atol=1.0e-12,
    )


def test_distributed_target_failure_cleans_native_history_memmaps():
    if mp.count_processors() != 1:
        pytest.skip("serial cleanup check")
    objective = _make_objective(
        use_simulation_spec=True,
        regional_targets=True,
        target_history_block_size=1,
    )
    history_files = []
    make_history_memmap = objective._make_history_memmap

    def tracked_memmap(shape, *, dtype=None):
        history, file = make_history_memmap(shape, dtype=dtype)
        history_files.append(file)
        return history, file

    objective._make_history_memmap = tracked_memmap
    transform = objective._distributed_builtin_band_objectives

    def fail_target_transform(layout):
        del layout
        raise RuntimeError("injected target failure")

    objective._distributed_builtin_band_objectives = fail_target_transform
    with pytest.raises(RuntimeError, match="injected target failure"):
        objective.evaluate(np.full(4, 0.5))

    assert history_files
    assert all(file.closed for file in history_files)
    objective._distributed_builtin_band_objectives = transform
    assert np.isfinite(objective.fom(np.full(4, 0.5)))


def _summed_field_energy(bands, dt):
    return 0.5 * dt * sum(npa.sum(npa.abs(field) ** 2) for field in bands)


def _objective_with_rank_local_failure(stage):
    @primitive
    def score(value):
        if stage == "objective" and mp.my_rank() == 1:
            raise ValueError("intentional objective callback failure")
        return value

    def score_vjp(answer, value):
        def pullback(covector):
            if stage == "pullback" and mp.my_rank() == 1:
                raise ValueError("intentional pullback callback failure")
            return covector

        return pullback

    defvjp(score, score_vjp)
    return lambda bands, dt: score(_summed_field_energy(bands, dt))


@pytest.mark.mpi2
@pytest.mark.parametrize("eigenmode_targets", (False, True), ids=("field", "modal"))
@pytest.mark.parametrize(
    ("failure_stage", "need_gradient"),
    (("objective", False), ("objective", True), ("pullback", True)),
)
def test_rank_local_objective_failure_is_synchronized(
    eigenmode_targets, failure_stage, need_gradient
):
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    objective = _make_objective(
        use_simulation_spec=True,
        eigenmode_targets=eigenmode_targets,
        objective=_objective_with_rank_local_failure(failure_stage),
    )
    expected_error = ValueError if mp.my_rank() == 1 else RuntimeError
    message = "intentional.*callback failure" if mp.my_rank() == 1 else "another.*rank"
    with pytest.raises(expected_error, match=message):
        objective.evaluate(np.full(4, 0.5), need_gradient=need_gradient)


@pytest.mark.mpi4
@pytest.mark.mpi8
def test_objective_failure_stays_within_active_process_group():
    if mp.comm.Get_size() not in (4, 8):
        pytest.skip("requires four or eight MPI ranks")

    group_index = mp.divide_parallel_processes(2)
    try:

        def group_objective(bands, dt):
            if group_index == 0 and mp.my_rank() == 1:
                raise ValueError("intentional subgroup callback failure")
            return _summed_field_energy(bands, dt)

        objective = _make_objective(use_simulation_spec=True, objective=group_objective)
        if group_index == 0:
            expected_error = ValueError if mp.my_rank() == 1 else RuntimeError
            with pytest.raises(expected_error, match="callback|another.*rank"):
                objective.fom_and_grad(np.full(4, 0.5))
        else:
            value, gradient = objective.fom_and_grad(np.full(4, 0.5))
            assert np.isfinite(value)
            assert np.all(np.isfinite(gradient))
    finally:
        mp.end_divide_parallel()


@pytest.mark.mpi2
def test_native_joint_objective_matches_builtin_field_energy():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    reference_value, reference_gradient = _make_objective().evaluate(np.zeros(4))

    objective = _make_objective(objective=_summed_field_energy)
    value, gradient = objective.evaluate(np.zeros(4))

    assert np.allclose(value, reference_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        gradient,
        reference_gradient,
        rtol=1.0e-11,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
def test_broadband_rejects_rank_inconsistent_objective_presence():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    callback = _summed_field_energy if mp.my_rank() == 0 else None
    with pytest.raises(RuntimeError, match="objective"):
        _make_objective(objective=callback).fom(np.full(4, 0.5))


@pytest.mark.mpi2
def test_native_broadband_tda_paths_match_reference_python_paths():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    reference_objective = _make_objective()
    _use_serial_target_transforms(reference_objective)
    with _reference_python_paths():
        reference_value, reference_gradient = reference_objective.evaluate(np.zeros(4))

    native_value, native_gradient = _make_objective().evaluate(np.zeros(4))

    assert np.allclose(native_value, reference_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        native_gradient,
        reference_gradient,
        rtol=1.0e-11,
        atol=1.0e-12,
    )

    regional_value, regional_gradient = _make_objective(
        regional_targets=True,
        custom_make=True,
    ).evaluate(np.zeros(4))
    reused_value, reused_gradient = _make_objective(
        regional_targets=True,
        use_simulation_spec=True,
    ).evaluate(np.zeros(4))

    assert np.allclose(
        reused_value,
        regional_value,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert np.allclose(
        reused_gradient,
        regional_gradient,
        rtol=1.0e-11,
        atol=1.0e-12,
    )

    separate_value, separate_gradient = _make_objective(
        eigenmode_targets=True,
        custom_make=True,
    ).evaluate(np.zeros(4))
    reused_value, reused_gradient = _make_objective(
        eigenmode_targets=True,
        use_simulation_spec=True,
    ).evaluate(np.zeros(4))

    assert np.allclose(
        reused_value,
        separate_value,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert np.allclose(
        reused_gradient,
        separate_gradient,
        rtol=1.0e-11,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
def test_multiple_eigenmode_targets_stream_and_match_independent_bands(
    monkeypatch,
):
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    native_forward_loop = broadband_module._run_native_forward_loop
    monitor_widths = []

    def record_monitor_widths(sim, monitor_bindings, native_history, **kwargs):
        monitor_widths.append(
            tuple(history.shape[1] for _, history in monitor_bindings)
        )
        return native_forward_loop(
            sim,
            monitor_bindings,
            native_history,
            **kwargs,
        )

    def reject_raw_point_histories(*args, **kwargs):
        raise AssertionError("raw point-monitor histories were allocated")

    monkeypatch.setattr(
        broadband_module,
        "_run_native_forward_loop",
        record_monitor_widths,
    )
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        reject_raw_point_histories,
    )

    band_weights = (0.4, 1.7)

    def weighted_modal_energy(bands, dt):
        return dt * sum(
            w * npa.sum(npa.abs(a) ** 2) for w, a in zip(band_weights, bands)
        )

    combined_objective = _make_objective(
        eigenmode_targets=True,
        use_simulation_spec=True,
        objective=weighted_modal_energy,
    )
    combined_value, combined_gradient = combined_objective.evaluate(np.zeros(4))
    independent_results = [
        _make_objective(
            eigenmode_targets=True,
            use_simulation_spec=True,
            band_indices=(band_index,),
        ).evaluate(np.zeros(4))
        for band_index in range(2)
    ]

    assert monitor_widths[0] == (2, 2)
    assert np.allclose(
        combined_value,
        sum(
            weight * value
            for weight, (value, _) in zip(
                band_weights,
                independent_results,
            )
        ),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert np.allclose(
        combined_gradient,
        sum(
            weight * gradient
            for weight, (_, gradient) in zip(
                band_weights,
                independent_results,
            )
        ),
        rtol=1.0e-11,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
def test_native_mixed_target_groups_match_reference_python_paths():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    reference_objective = _make_objective(mixed_targets=True)
    _use_serial_target_transforms(reference_objective)
    with _reference_python_paths():
        reference_value, reference_gradient = reference_objective.evaluate(np.zeros(4))

    native_value, native_gradient = _make_objective(
        mixed_targets=True,
    ).evaluate(np.zeros(4))

    assert np.allclose(native_value, reference_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        native_gradient,
        reference_gradient,
        rtol=1.0e-11,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
def test_simulation_spec_reuse_matches_separate_simulations():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    separate_value, separate_gradient = _make_objective(
        custom_make=True,
    ).evaluate(np.zeros(4))
    reused_value, reused_gradient = _make_objective(
        use_simulation_spec=True,
    ).evaluate(np.zeros(4))

    assert np.allclose(reused_value, separate_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        reused_gradient,
        separate_gradient,
        rtol=1.0e-11,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
def test_flux_target_reuse_matches_separate_simulations():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    separate_value, separate_gradient = _make_objective(
        flux_targets=True,
        custom_make=True,
    ).evaluate(np.zeros(4))
    reused_value, reused_gradient = _make_objective(
        flux_targets=True,
        use_simulation_spec=True,
    ).evaluate(np.zeros(4))

    assert np.allclose(
        reused_value,
        separate_value,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert np.allclose(
        reused_gradient,
        separate_gradient,
        rtol=1.0e-11,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
def test_duplicate_regional_channels_match_independent_band_objectives():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    shared_region = (
        mp.Vector3(0.0, -0.4),
        mp.Vector3(0.0, 0.4),
    )
    regional_target_positions = (shared_region, shared_region)
    combined = _make_objective(
        regional_targets=True,
        use_simulation_spec=True,
        regional_target_positions=regional_target_positions,
    )
    combined_value, combined_gradient = combined.evaluate(np.zeros(4))

    independent_values = []
    independent_gradients = []
    for band_index in range(2):
        value, gradient = _make_objective(
            regional_targets=True,
            use_simulation_spec=True,
            regional_target_positions=regional_target_positions,
            band_indices=(band_index,),
        ).evaluate(np.zeros(4))
        independent_values.append(value)
        independent_gradients.append(gradient)

    assert len(combined._flat_target_positions) == 4
    assert len(combined._monitor_target_positions) == 2
    assert np.allclose(
        combined_value,
        np.sum(independent_values),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert np.allclose(
        combined_gradient,
        np.sum(independent_gradients, axis=0),
        rtol=1.0e-10,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
def test_duplicate_flux_channels_match_independent_band_objectives():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    shared_surface = (
        mp.Vector3(0.0, -0.4),
        mp.Vector3(0.0, 0.4),
    )
    flux_target_positions = (shared_surface, shared_surface)
    combined = _make_objective(
        flux_targets=True,
        use_simulation_spec=True,
        flux_target_positions=flux_target_positions,
    )
    combined_value, combined_gradient = combined.evaluate(np.zeros(4))

    independent_values = []
    independent_gradients = []
    for band_index in range(2):
        value, gradient = _make_objective(
            flux_targets=True,
            use_simulation_spec=True,
            flux_target_positions=flux_target_positions,
            band_indices=(band_index,),
        ).evaluate(np.zeros(4))
        independent_values.append(value)
        independent_gradients.append(gradient)

    assert len(combined._flat_target_positions) == 16
    assert len(combined._monitor_target_positions) == 8
    assert np.allclose(
        combined_value,
        np.sum(independent_values),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert np.allclose(
        combined_gradient,
        np.sum(independent_gradients, axis=0),
        rtol=1.0e-10,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
@pytest.mark.mpi4
@pytest.mark.mpi8
@pytest.mark.parametrize("target_kind", ("regional", "flux"))
def test_distributed_builtin_history_matches_reference_and_tracks_storage(
    target_kind,
):
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    if target_kind == "regional":
        shared_region = (
            mp.Vector3(-0.7, -0.4),
            mp.Vector3(0.07, 0.0),
            mp.Vector3(0.7, 0.4),
        )
        target_args = {
            "regional_targets": True,
            "regional_target_positions": (shared_region, shared_region),
        }
    else:
        shared_surface = (
            mp.Vector3(-0.7, 0.0),
            mp.Vector3(0.0, 0.0),
            mp.Vector3(0.7, 0.0),
        )
        target_args = {
            "flux_targets": True,
            "flux_target_positions": (shared_surface, shared_surface),
            "flux_target_normals": (mp.Vector3(0.0, 1.0),) * 2,
            "full_vector_sources": True,
        }

    x = np.full(4, 0.5)
    reference = _make_objective(
        use_simulation_spec=True,
        **target_args,
    )
    reference_value, reference_gradient = reference.evaluate(x)
    distributed = _make_objective(
        use_simulation_spec=True,
        target_history_block_size=1,
        **target_args,
    )
    value, gradient = distributed.evaluate(x)

    assert distributed.last_target_history_mode == "distributed"
    layout = distributed.last_target_history_layout
    assert layout["peak_work_columns"] <= 1
    assert layout["replicated_channels"] > 0
    total_stored_channels = int(mp.sum_to_all(layout["stored_channels"]))
    assert (
        int(mp.sum_to_all(layout["local_unique_channels"]))
        + layout["replicated_channels"]
        == layout["total_channels"]
    )
    assert layout["stored_channels"] == (
        layout["local_unique_channels"] + layout["replicated_channels"]
    )
    assert layout["allocated_history_bytes"] == (
        layout["allocated_rows"]
        * layout["stored_channels"]
        * layout["history_itemsize"]
    )
    assert layout["full_history_bytes"] == (
        layout["allocated_rows"] * layout["total_channels"] * layout["history_itemsize"]
    )
    if mp.count_processors() == 2:
        assert total_stored_channels < (
            mp.count_processors() * layout["total_channels"]
        )
    if target_kind == "flux":
        assert layout["replicated_channels"] >= 4
    assert np.allclose(value, reference_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        gradient,
        reference_gradient,
        rtol=1.0e-10,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
def test_distributed_flux_history_preserves_implicit_zero_components():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    x = np.full(4, 0.5)
    reference_value, reference_gradient = _make_objective(
        flux_targets=True,
        use_simulation_spec=True,
    ).evaluate(x)
    objective = _make_objective(
        flux_targets=True,
        use_simulation_spec=True,
        target_history_block_size=1,
    )
    value, gradient = objective.evaluate(x)

    layout = objective.last_target_history_layout
    assert layout["implicit_zero_channels"] > 0
    assert layout["stored_channels"] < layout["total_channels"]
    assert np.allclose(value, reference_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        gradient,
        reference_gradient,
        rtol=1.0e-10,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
@pytest.mark.parametrize(
    "flux_target_normals",
    (
        (mp.Vector3(1.0), mp.Vector3(0.0, 1.0)),
        (mp.Vector3(0.0, 1.0), mp.Vector3(1.0)),
    ),
)
def test_overlapping_flux_ownership_closure_is_target_order_independent(
    flux_target_normals,
):
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    shared_point = ((mp.Vector3(),),) * 2
    objective = _make_objective(
        flux_targets=True,
        flux_target_positions=shared_point,
        flux_target_normals=flux_target_normals,
        use_simulation_spec=True,
        target_history_block_size=1,
    )

    class Monitor:
        def configure_history_indices(self, indices):
            self.indices = np.asarray(indices)

    groups = []
    for component, target_indices in objective._monitor_groups:
        owner = 1 if component == mp.Ex else 0
        local_support = np.full(
            len(target_indices),
            mp.my_rank() == owner,
            dtype=np.intp,
        )
        groups.append(
            {
                "indices": np.asarray(target_indices, dtype=np.intp),
                "monitor": Monitor(),
                "indexed_stencil": (
                    np.concatenate(([0], np.cumsum(local_support))),
                    (),
                    np.empty(0),
                ),
            }
        )

    layout = objective._configure_distributed_monitor_histories(
        groups,
        row_count=3,
        dtype=np.float64,
    )

    assert layout["total_channels"] == 6
    assert layout["replicated_channels"] == 6
    assert layout["implicit_zero_channels"] == 0
    assert np.all(layout["owners"] == -1)


@pytest.mark.mpi2
def test_distributed_target_history_allows_an_empty_local_partition():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    left_region = ((mp.Vector3(-0.7, -0.4),),) * 2
    x = np.full(4, 0.5)
    reference_value, reference_gradient = _make_objective(
        regional_targets=True,
        regional_target_positions=left_region,
        use_simulation_spec=True,
    ).evaluate(x)
    objective = _make_objective(
        regional_targets=True,
        regional_target_positions=left_region,
        use_simulation_spec=True,
        target_history_block_size=1,
    )
    value, gradient = objective.evaluate(x)

    layout = objective.last_target_history_layout
    assert int(mp.sum_to_all(layout["stored_channels"] == 0)) == 1
    assert int(mp.sum_to_all(layout["stored_channels"])) == 1
    assert np.allclose(value, reference_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        gradient,
        reference_gradient,
        rtol=1.0e-10,
        atol=1.0e-12,
    )


@pytest.mark.mpi2
def test_distributed_source_construction_failure_is_synchronized():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    objective = _make_objective(
        regional_targets=True,
        use_simulation_spec=True,
        target_history_block_size=1,
    )
    if mp.my_rank() == 1:

        def fail_source_construction(*args):
            del args
            raise ValueError("intentional source construction failure")

        objective._build_distributed_adjoint_sources = fail_source_construction

    with pytest.raises(
        (ValueError, RuntimeError),
        match="intentional|another MPI rank",
    ):
        objective.evaluate(np.full(4, 0.5))


@pytest.mark.mpi2
def test_distributed_history_configuration_failure_is_synchronized(
    monkeypatch,
):
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    if mp.my_rank() == 1:

        def fail_history_configuration(self, indices):
            del self, indices
            raise ValueError("intentional history configuration failure")

        monkeypatch.setattr(
            broadband_module.FastPointMonitor,
            "configure_history_indices",
            fail_history_configuration,
        )
    objective = _make_objective(
        regional_targets=True,
        use_simulation_spec=True,
        target_history_block_size=1,
    )

    with pytest.raises(
        (ValueError, RuntimeError),
        match="intentional|another MPI rank",
    ):
        objective.fom(np.full(4, 0.5))


@pytest.mark.mpi2
def test_distributed_reduction_workspace_failure_is_synchronized():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    shared_region = (
        mp.Vector3(-0.7, -0.4),
        mp.Vector3(0.07, 0.0),
        mp.Vector3(0.7, 0.4),
    )
    objective = _make_objective(
        regional_targets=True,
        regional_target_positions=(shared_region, shared_region),
        use_simulation_spec=True,
        target_history_block_size=1,
    )
    if mp.my_rank() == 1:

        def fail_workspace_allocation(shape, dtype):
            del shape, dtype
            raise MemoryError("intentional reduction workspace failure")

        objective._make_distributed_reduction_scratch = fail_workspace_allocation

    with pytest.raises(
        (MemoryError, RuntimeError),
        match="intentional|another MPI rank",
    ):
        objective.fom(np.full(4, 0.5))


@pytest.mark.mpi2
@pytest.mark.parametrize("failure_stage", ("objective", "pullback"))
def test_duplicate_flux_callback_failure_is_synchronized(failure_stage):
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    shared_surface = (
        mp.Vector3(0.0, -0.4),
        mp.Vector3(0.0, 0.4),
    )
    objective = _make_objective(
        flux_targets=True,
        use_simulation_spec=True,
        flux_target_positions=(shared_surface, shared_surface),
        objective=_objective_with_rank_local_failure(failure_stage),
    )

    with pytest.raises(
        (ValueError, RuntimeError),
        match="intentional|another MPI rank",
    ):
        objective.evaluate(np.zeros(4))


@pytest.mark.mpi2
def test_native_nyquist_path_matches_reference_python_paths():
    if mp.count_processors() < 2:
        pytest.skip("requires at least two MPI ranks")

    reference_objective = _make_objective(max_frequency=3.0)
    _use_serial_target_transforms(reference_objective)
    with _reference_python_paths():
        reference_value, reference_gradient = reference_objective.evaluate(np.zeros(4))

    native_objective = _make_objective(max_frequency=3.0)
    native_value, native_gradient = native_objective.evaluate(np.zeros(4))

    assert reference_objective.last_sampling_interval == 2
    assert native_objective.last_sampling_interval == 2
    assert np.allclose(native_value, reference_value, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(
        native_gradient,
        reference_gradient,
        rtol=1.0e-11,
        atol=1.0e-12,
    )


def test_broadband_tda_nyquist_alignment_preserves_objective_value():
    design = np.zeros(4)
    full_value, _ = _make_objective().evaluate(
        design,
        need_gradient=False,
    )
    nyquist_objective = _make_objective(max_frequency=3.0)
    nyquist_value_with_gradient, _ = nyquist_objective.evaluate(design)
    nyquist_value_only, _ = nyquist_objective.evaluate(
        design,
        need_gradient=False,
    )

    assert nyquist_objective.last_sampling_interval == 2
    assert np.allclose(
        nyquist_value_with_gradient,
        full_value,
        rtol=1.0e-12,
        atol=1.0e-15,
    )
    assert np.allclose(
        nyquist_value_only,
        full_value,
        rtol=1.0e-12,
        atol=1.0e-15,
    )


def test_broadband_tda_nyquist_gradient_matches_full_rate_after_field_decay():
    design = np.zeros(4)
    _, full_gradient = _make_objective(t_final=8.0).evaluate(design)
    _, sparse_gradient = _make_objective(
        max_frequency=3.0,
        t_final=8.0,
        reconstruction_window="hann",
    ).evaluate(design)

    relative_error = np.linalg.norm(sparse_gradient - full_gradient) / np.linalg.norm(
        full_gradient
    )
    assert relative_error < 1.0e-3


def test_complex_source_phase_preserves_broadband_tda_value_and_gradient():
    design = np.zeros(4)
    real_value, real_gradient = _make_objective(
        t_final=4.0,
        source_amplitude=1.0,
        force_complex_fields=True,
    ).evaluate(design)
    imaginary_value, imaginary_gradient = _make_objective(
        t_final=4.0,
        source_amplitude=1.0j,
        force_complex_fields=True,
    ).evaluate(design)

    assert np.linalg.norm(real_gradient) > 0.0
    assert np.allclose(imaginary_value, real_value, rtol=1.0e-12, atol=1.0e-15)
    assert np.allclose(
        imaginary_gradient,
        real_gradient,
        rtol=1.0e-11,
        atol=1.0e-12,
    )
