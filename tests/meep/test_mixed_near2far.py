"""Temporal and near-to-far targets share a forward and adjoint simulation."""

from dataclasses import replace
from unittest.mock import patch

import autograd.numpy as npa
import meep as mp
import numpy as np
import pytest

import tama_m as tm
from tama_m import broadband_tda_objective as multi_module
from tama_m import near2far as far_module


def _problem(kind="field"):
    component = mp.Hz if kind == "magnetic" else mp.Ez
    low, high = mp.Medium(epsilon=1), mp.Medium(epsilon=3)
    grid = mp.MaterialGrid(mp.Vector3(3, 3), low, high)
    design = mp.Block(size=mp.Vector3(0.4, 0.4), material=grid)
    simulation = tm.SimulationSpec(
        cell_size=mp.Vector3(3, 3),
        resolution=12,
        courant=0.25,
        boundary_layers=[mp.PML(0.4)],
        eps_averaging=False,
        geometry=[mp.Block(size=design.size, material=grid)],
        sources=[
            mp.Source(
                mp.GaussianSource(0.7, fwidth=0.4),
                component=component,
                center=mp.Vector3(-0.55, 0.09),
            )
        ],
    )
    positions = (mp.Vector3(0.7, -0.15), mp.Vector3(0.7, 0.15))
    if kind in ("field", "magnetic"):
        temporal = tm.FieldTarget(positions, component)
    elif kind == "flux":
        temporal = tm.FluxTarget(positions, mp.Vector3(1), (0.3, 0.3))
    else:
        temporal = tm.EigenmodeCoefficientTarget(
            positions,
            mp.Vector3(1),
            spatial_weights=(0.3, 0.3),
            reference_mode_fields={
                mp.Ez: (1.0, 1.0),
                mp.Hy: (-1.0, -1.0),
                mp.Ey: (0.0, 0.0),
                mp.Hz: (0.0, 0.0),
            },
        )
    far = tm.Near2FarTarget(
        [mp.Near2FarRegion(center=mp.Vector3(0.8), size=mp.Vector3(0, 1.6))],
        (0.65, 0.75),
        (mp.Vector3(3, 0.4), mp.Vector3(2, -2)),
    )
    common = dict(design=design, simulation=simulation, t_final=24, chunk_balancer=None)
    return temporal, far, common


def _scalarize(values):
    return 0.4 * values[0] + 0.6 * values[1] + 0.2 * values[0] * values[1]


@pytest.mark.mpi2
@pytest.mark.parametrize(
    "path, sign", [("single", 1), ("broadband", -1), ("blocked", 1), ("mixed", -1)]
)
def test_flux_region_matches_explicit_surface(path, sign):
    _, far, common = _problem("flux")
    center = mp.Vector3(0.7)
    region = mp.FluxRegion(center=center, size=mp.Vector3(0, 0.5), weight=sign)
    surface = tm.FluxTarget(positions=region)
    points = [center + mp.Vector3(0, j / 12) for j in range(-3, 4)]
    weights = np.array([0.5, 1, 1, 1, 1, 1, 0.5]) / 12
    reference = tm.FluxTarget(points, normal=mp.Vector3(sign), spatial_weights=weights)
    rho = np.linspace(0.3, 0.7, 9)

    def evaluate(target):
        if path == "single":
            problem = tm.TDAObjective(target=target, **common)
        else:
            targets = (far, target) if path == "mixed" else (target,)
            bands = (None, (1.1, 2.0)) if path == "mixed" else ((1.1, 2.0),)
            problem = tm.BroadbandTDAObjective(
                targets=targets,
                wavelength_bands=bands,
                kernel_length=31,
                target_history_block_size=2 if path == "blocked" else None,
                **common,
            )
        return problem.fom_and_grad(rho)

    expected, expected_gradient = evaluate(reference)
    value, gradient = evaluate(surface)
    assert abs(expected) > 1e-8
    assert np.linalg.norm(expected_gradient) > 1e-8
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-12, atol=1e-13)


@pytest.mark.mpi2
@pytest.mark.parametrize("path", ["point", "shared_bands", "far", "mixed"])
def test_meep_volume_inputs_match_explicit_observations(path):
    _, far, common = _problem()
    center = mp.Vector3(0.7, 0.125)
    far_center = mp.Vector3(2.5, 0.25)
    far_volume = mp.Volume(center=far_center, size=mp.Vector3(0, 0.25))
    field_volume = mp.Volume(center=center, size=mp.Vector3(0, 0.25))
    offsets = [mp.Vector3(0, j / 24) for j in (-3, -1, 1, 3)]

    def make_problem(regions):
        if path in ("point", "shared_bands"):
            point = tm.FieldTarget(
                mp.Volume(center=center) if regions else center, mp.Ez
            )
            if path == "point":
                return tm.TDAObjective(target=point, **common)
            return tm.BroadbandTDAObjective(
                targets=point if regions else (point, point),
                wavelength_bands=((1.1, 1.4), (1.4, 2.0)),
                kernel_length=31,
                objective=lambda signals, dt: dt
                * npa.sum(npa.abs(signals[0] + 0.3 * signals[1]) ** 2),
                **common,
            )
        far_target = replace(
            far,
            near_regions=far.near_regions[0] if regions else far.near_regions,
            far_points=far_volume if regions else [far_center + d for d in offsets],
            component=(mp.Ez, mp.Hy),
        )
        if path == "far":
            return tm.TDAObjective(target=far_target, **common)
        field = tm.FieldTarget(
            field_volume if regions else [center + d for d in offsets], mp.Ez
        )

        def coupled(signals, dt):
            far_values, near_values = signals
            assert far_values.shape == (4, 2, 2) and near_values.shape[1:] == (4,)
            return (
                npa.abs(
                    far_values[0, 0, 0]
                    + 0.25j * far_values[-1, 1, 1]
                    + dt * npa.sum(near_values[:, 1])
                )
                ** 2
            )

        return tm.BroadbandTDAObjective(
            targets=(far_target, field),
            wavelength_bands=(None, (1.1, 2.0)),
            kernel_length=31,
            objective=coupled,
            **common,
        )

    rho = np.linspace(0.3, 0.7, 9)
    expected, expected_gradient = make_problem(False).fom_and_grad(rho)
    problem = make_problem(True)
    value, gradient = problem.fom_and_grad(rho)
    assert abs(expected) > 1e-8 and np.linalg.norm(expected_gradient) > 1e-8
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-12, atol=1e-13)
    if path in ("shared_bands", "mixed"):
        direction = np.arange(1, rho.size + 1, dtype=float)
        direction /= np.linalg.norm(direction)
        h = 1e-4
        fd = (problem.fom(rho + h * direction) - problem.fom(rho - h * direction)) / (
            2 * h
        )
        assert abs(fd) > 1e-8
        np.testing.assert_allclose(gradient @ direction, fd, rtol=0.005)


@pytest.mark.parametrize("mixed", (False, True))
def test_joint_farfield_observations_match_directional_fd(mixed):
    temporal, far, common = _problem()
    far = replace(far, component=(mp.Hy, mp.Ez))
    if mixed:
        targets = (far, temporal)
        filter_options = dict(wavelength_bands=(None, (1.1, 2.0)), kernel_length=31)
    else:
        targets = (far, replace(far, far_points=(mp.Vector3(2.75, -0.1),)))
        filter_options = {}

    def coupled(bands, dt):
        first, second = bands
        assert first.shape == (2, 2, 2)
        # Retain phase, so channel order and the complex adjoint both matter.
        amplitude = first[0, 0, 0] + 0.3j * first[1, 1, 1]
        other = dt * npa.sum(second[:, 0]) if mixed else second[0, 1, 1]
        return npa.abs(amplitude + (0.5 + 0.2j) * other) ** 2

    problem = tm.BroadbandTDAObjective(
        targets=targets, objective=coupled, **filter_options, **common
    )
    x = np.linspace(0.3, 0.7, 9)
    direction = np.random.default_rng(284).normal(size=x.size)
    direction /= np.linalg.norm(direction)
    value, gradient = problem.fom_and_grad(x)
    np.testing.assert_allclose(problem.fom(x), value, rtol=1e-11)
    h = 1e-4
    fd = (problem.fom(x + h * direction) - problem.fom(x - h * direction)) / (2 * h)
    assert abs(fd) > 1e-8
    np.testing.assert_allclose(gradient @ direction, fd, rtol=0.005, atol=1e-10)


@pytest.mark.mpi2
@pytest.mark.parametrize("mixed_targets", (False, True))
def test_farfield_source_origin_keeps_precision_without_changing_stop_time(
    monkeypatch, mixed_targets
):
    temporal, far, common = _problem()
    common["t_final"] = 24.01
    if mixed_targets:
        objective = tm.BroadbandTDAObjective(
            targets=[temporal, far],
            wavelength_bands=[(1.1, 2.0), None],
            kernel_length=31,
            **common,
        )
        module = multi_module
    else:
        objective = tm.TDAObjective(target=far, **common)
        module = far_module
    original_sources = far_module.farfield_adjoint_sources
    original_loop = module._run_native_adjoint_loop
    terminal_times = []

    def sources(sim, monitors, targets, fields, covectors, source_time):
        precise, rounded = sim.meep_time(), sim.round_time()
        assert precise != rounded
        assert source_time == precise
        terminal_times.append(rounded)
        return original_sources(sim, monitors, targets, fields, covectors, source_time)

    def adjoint_loop(*args, **kwargs):
        assert kwargs["actual_time"] == terminal_times[-1]
        return original_loop(*args, **kwargs)

    monkeypatch.setattr(far_module, "farfield_adjoint_sources", sources)
    monkeypatch.setattr(module, "_run_native_adjoint_loop", adjoint_loop)
    x = np.random.default_rng(821).uniform(0.25, 0.75, 9)
    value, gradient = objective.fom_and_grad(x)
    assert terminal_times
    assert objective.last_actual_time == terminal_times[-1]
    assert np.isfinite(value) and np.all(np.isfinite(gradient))
    np.testing.assert_allclose(objective.fom(x), value, rtol=1e-12)


def _combined_energy(histories, dt, kind="field"):
    trace, far = histories
    if kind == "flux":
        temporal_value = dt * npa.sum(trace)
    elif kind == "eigenmode":
        temporal_value = dt * npa.sum(npa.abs(trace) ** 2)
    else:
        temporal_value = 0.5 * dt * npa.sum(npa.abs(trace) ** 2)
    return _scalarize((temporal_value, 0.5 * npa.sum(npa.abs(far[..., :3]) ** 2)))


@pytest.mark.mpi2
@pytest.mark.parametrize("kind", ["field", "magnetic", "flux", "eigenmode"])
def test_mixed_targets_match_separate_nonlinear_objectives_and_fd(kind):
    mp.verbosity(0)
    temporal, far, common = _problem(kind)
    mixed = tm.BroadbandTDAObjective(
        targets=[temporal, far],
        wavelength_bands=[(1.1, 2.0), None],
        kernel_length=31,
        objective=lambda histories, dt: _combined_energy(histories, dt, kind),
        **common,
    )
    temporal_only = tm.BroadbandTDAObjective(
        targets=[temporal],
        wavelength_bands=[(1.1, 2.0)],
        kernel_length=31,
        **common,
    )
    far_only = tm.TDAObjective(target=far, **common)
    x = np.random.default_rng(812).uniform(0.25, 0.75, 9)
    temporal_value, temporal_gradient = temporal_only.fom_and_grad(x)
    far_value, far_gradient = far_only.fom_and_grad(x)
    value, gradient = mixed.fom_and_grad(x)
    expected_values = np.array([temporal_value, far_value])
    expected_gradient = (0.4 + 0.2 * far_value) * temporal_gradient + (
        0.6 + 0.2 * temporal_value
    ) * far_gradient
    np.testing.assert_allclose(value, _scalarize(expected_values), rtol=1e-11)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=0.005, atol=1e-8)
    direction = np.random.default_rng(813).normal(size=x.size)
    direction /= np.linalg.norm(direction)
    differences = [
        (mixed.fom(x + h * direction) - mixed.fom(x - h * direction)) / (2 * h)
        for h in (2e-4, 1e-4)
    ]
    assert abs(differences[-1]) > 1e-8
    np.testing.assert_allclose(differences[0], differences[1], rtol=0.001, atol=1e-10)
    np.testing.assert_allclose(
        gradient @ direction, differences[-1], rtol=0.005, atol=1e-9
    )
    print(
        "Mixed target FD:",
        kind,
        "adjoint",
        gradient @ direction,
        "finite_difference",
        differences[-1],
        "relative_error",
        abs((gradient @ direction - differences[-1]) / differences[-1]),
    )


def test_mixed_targets_share_one_native_forward_and_adjoint_loop():
    mp.verbosity(0)
    temporal, far, common = _problem()
    mixed = tm.BroadbandTDAObjective(
        targets=[temporal, far],
        wavelength_bands=[(1.1, 2.0), None],
        kernel_length=31,
        objective=_combined_energy,
        **common,
    )
    with (
        patch.object(
            multi_module,
            "_run_native_forward_loop",
            wraps=multi_module._run_native_forward_loop,
        ) as forward,
        patch.object(
            multi_module,
            "_run_native_adjoint_loop",
            wraps=multi_module._run_native_adjoint_loop,
        ) as adjoint,
        patch.object(
            far_module,
            "_run_native_forward_loop",
            wraps=far_module._run_native_forward_loop,
        ) as far_forward,
        patch.object(
            far_module,
            "_run_native_adjoint_loop",
            wraps=far_module._run_native_adjoint_loop,
        ) as far_adjoint,
    ):
        value, gradient = mixed.fom_and_grad(np.linspace(0.25, 0.75, 9))
    assert np.isfinite(value) and np.all(np.isfinite(gradient))
    assert forward.call_count + far_forward.call_count == 1
    assert adjoint.call_count + far_adjoint.call_count == 1


@pytest.mark.mpi4
def test_mixed_targets_use_the_active_process_group():
    if mp.comm.Get_size() != 4:
        pytest.skip("requires exactly four MPI ranks")
    mp.verbosity(0)
    group = mp.divide_parallel_processes(2)
    try:
        temporal, far, common = _problem("flux")
        far = tm.Near2FarTarget(
            far.near_regions, far.frequencies, (mp.Vector3(3 + group, 0.4),)
        )
        mixed = tm.BroadbandTDAObjective(
            targets=[far, temporal],
            wavelength_bands=[None, (1.1, 2.0)],
            kernel_length=31,
            **common,
        )
        x = np.linspace(0.25, 0.65, 9) + 0.1 * group
        direction = np.ones_like(x) / np.sqrt(x.size)
        _, gradient = mixed.fom_and_grad(x)
        h = 1e-4
        fd = (mixed.fom(x + h * direction) - mixed.fom(x - h * direction)) / (2 * h)
        assert abs(fd) > 1e-8
        np.testing.assert_allclose(gradient @ direction, fd, rtol=0.005, atol=1e-9)
    finally:
        mp.end_divide_parallel()


def test_reversed_mixed_targets_keep_callbacks_and_scalarization_order():
    mp.verbosity(0)
    temporal, far, common = _problem()
    temporal_fn = lambda fields, dt: 1.3 * dt * npa.sum(npa.abs(fields) ** 2)
    far_fn = lambda fields, dt: npa.real((0.7 + 0.3j) * fields[0, 0, 2])
    mixed = tm.BroadbandTDAObjective(
        targets=[far, temporal],
        wavelength_bands=[None, (1.1, 2.0)],
        kernel_length=31,
        objective=lambda band, dt: _scalarize(
            (far_fn(band[0], dt), temporal_fn(band[1], dt))
        ),
        **common,
    )
    temporal_only = tm.BroadbandTDAObjective(
        targets=[temporal],
        wavelength_bands=[(1.1, 2.0)],
        kernel_length=31,
        objective=lambda histories, dt: temporal_fn(histories[0], dt),
        **common,
    )
    far_only = tm.TDAObjective(target=far, objective=far_fn, **common)
    x = np.random.default_rng(812).uniform(0.25, 0.75, 9)
    temporal_value, temporal_gradient = temporal_only.fom_and_grad(x)
    far_value, far_gradient = far_only.fom_and_grad(x)
    value, gradient = mixed.fom_and_grad(x)
    np.testing.assert_allclose(
        value, _scalarize([far_value, temporal_value]), rtol=1e-11
    )
    expected = (0.4 + 0.2 * temporal_value) * far_gradient + (
        0.6 + 0.2 * far_value
    ) * temporal_gradient
    np.testing.assert_allclose(gradient, expected, rtol=0.005, atol=1e-8)


def test_sparse_mixed_targets_keep_value_and_gradient_endpoints_equal():
    mp.verbosity(0)
    temporal, far, common = _problem()
    common.update(t_final=23.98, sampling_interval=3)
    mixed = tm.BroadbandTDAObjective(
        targets=[temporal, far],
        wavelength_bands=[(1.1, 2.0), None],
        kernel_length=31,
        objective=_combined_energy,
        **common,
    )
    x = np.random.default_rng(812).uniform(0.25, 0.75, 9)
    value, gradient = mixed.fom_and_grad(x)
    actual_time = mixed.last_actual_time
    np.testing.assert_allclose(mixed.fom(x), value, rtol=1e-12)
    assert mixed.last_actual_time == actual_time
    assert 23.98 <= actual_time < 23.98 + 3 * 0.25 / 12
    direction = np.ones_like(x) / np.sqrt(x.size)
    h = 1e-4
    difference = (mixed.fom(x + h * direction) - mixed.fom(x - h * direction)) / (2 * h)
    np.testing.assert_allclose(gradient @ direction, difference, rtol=0.005, atol=1e-9)


@pytest.mark.mpi2
@pytest.mark.parametrize("mixed_targets", [True, False])
def test_far_callbacks_fail_collectively(mixed_targets):
    if mp.count_processors() != 2:
        pytest.skip("requires exactly two MPI ranks")
    temporal, far, common = _problem()

    def objective(histories, dt):
        if mp.my_rank() == 0:
            raise ValueError("rank-local objective failure")
        return npa.sum(npa.abs(histories[-1]) ** 2)

    options = (
        dict(
            targets=[temporal, far],
            wavelength_bands=[(1.1, 2.0), None],
            kernel_length=31,
        )
        if mixed_targets
        else dict(targets=[far])
    )
    mixed = tm.BroadbandTDAObjective(objective=objective, **options, **common)
    with pytest.raises((ValueError, RuntimeError)):
        mixed.fom(np.linspace(0.25, 0.75, 9))


@pytest.mark.parametrize(
    "invalid, message",
    [
        ("bands_length", "wavelength_bands"),
        ("far_band", "None"),
        ("adaptive", "adaptive chunk balancing"),
        ("frequency", "near-to-far target frequency"),
        ("factory", "direct simulation"),
    ],
)
def test_mixed_target_configuration_guards(invalid, message):
    temporal, far, options = _problem()
    options.update(
        targets=[temporal, far],
        wavelength_bands=[(1.5, 2.0), None],
        kernel_length=31,
    )
    if invalid == "bands_length":
        options["wavelength_bands"] = [(1.5, 2.0)]
    elif invalid == "far_band":
        options["wavelength_bands"][1] = (1.5, 2.0)
    elif invalid == "adaptive":
        options["chunk_balancer"] = tm.AdaptiveAdjointChunkBalancer()
    elif invalid == "frequency":
        options["max_frequency"] = 0.7
    else:
        simulation = options.pop("simulation")
        options["sim_factory"] = lambda sources=None: simulation.make(sources)
    with pytest.raises(ValueError, match=message):
        tm.BroadbandTDAObjective(**options)


@pytest.mark.mpi2
@pytest.mark.parametrize("include_electric", [False, True])
def test_mixed_distributed_magnetic_and_electric_histories_match_fd(include_electric):
    mp.verbosity(0)
    magnetic, far, common = _problem("magnetic")
    targets, bands = [magnetic, far], [(1.1, 2.0), None]
    if include_electric:
        targets.append(tm.FieldTarget(magnetic.positions, mp.Ey))
        bands.append((1.2, 1.8))
    mixed = tm.BroadbandTDAObjective(
        targets=targets,
        wavelength_bands=bands,
        kernel_length=31,
        target_history_block_size=1,
        **common,
    )
    assert mixed._uses_distributed_builtin_target_history()
    x = np.random.default_rng(812).uniform(0.25, 0.75, 9)
    with patch.object(
        mixed, "_distributed_adjoint_sources", wraps=mixed._distributed_adjoint_sources
    ) as sources:
        _, gradient = mixed.fom_and_grad(x)
    assert sources.call_count == 1
    direction = np.ones_like(x) / np.sqrt(x.size)
    h = 1e-4
    difference = (mixed.fom(x + h * direction) - mixed.fom(x - h * direction)) / (2 * h)
    assert abs(difference) > 1e-8
    np.testing.assert_allclose(gradient @ direction, difference, rtol=0.005, atol=1e-9)
    print(
        "Mixed distributed FD:",
        include_electric,
        "relative_error",
        abs((gradient @ direction - difference) / difference),
    )


@pytest.mark.mpi2
def test_mixed_three_dimensional_averaged_tensor_regions_with_mirror_match_fd():
    mp.verbosity(0)
    low = mp.Medium(epsilon=1)
    high = mp.Medium(
        epsilon_diag=mp.Vector3(2.4, 2.7, 3.0), epsilon_offdiag=mp.Vector3(0, 0.1, 0)
    )
    designs, geometry = [], []
    for center in (mp.Vector3(-0.3), mp.Vector3(0.3)):
        grid = mp.MaterialGrid(
            mp.Vector3(2, 2, 2), low, high, beta=4, do_averaging=True
        )
        design = mp.Block(center=center, size=mp.Vector3(0.35, 0.5, 0.5), material=grid)
        designs.append(design)
        geometry.append(mp.Block(center=center, size=design.size, material=grid))
    simulation = tm.SimulationSpec(
        cell_size=mp.Vector3(3, 2.5, 2.5),
        resolution=8,
        courant=0.15,
        boundary_layers=[mp.PML(0.375)],
        geometry=geometry,
        symmetries=[mp.Mirror(mp.Y)],
        sources=[
            mp.Source(
                mp.GaussianSource(0.7, fwidth=0.4, cutoff=3),
                component=mp.Ez,
                center=mp.Vector3(-0.75, 0, 0.07),
            )
        ],
    )
    temporal = tm.FieldTarget(
        (mp.Vector3(0.7, -0.15, 0.2), mp.Vector3(0.7, 0.15, 0.2)), mp.Ez
    )
    far = tm.Near2FarTarget(
        [mp.Near2FarRegion(center=mp.Vector3(0.8), size=mp.Vector3(0, 1.2, 1.2))],
        (0.65, 0.75),
        (mp.Vector3(3, 0.4, 0.2),),
    )
    mixed = tm.BroadbandTDAObjective(
        designs=designs,
        simulation=simulation,
        targets=[temporal, far],
        wavelength_bands=[(1.1, 2.0), None],
        kernel_length=31,
        objective=_combined_energy,
        t_final=20,
        chunk_balancer=None,
    )
    rng = np.random.default_rng(814)
    x = rng.uniform(0.25, 0.75, (2, 2, 2, 2))
    x = 0.5 * (x + np.flip(x, axis=2))
    direction = rng.normal(size=x.shape)
    direction = 0.5 * (direction + np.flip(direction, axis=2))
    direction /= np.linalg.norm(direction)
    x, direction = x.ravel(), direction.ravel()
    value, gradient = mixed.fom_and_grad(x)
    assert np.isfinite(value) and gradient.shape == (16,)
    np.testing.assert_allclose(
        gradient.reshape(2, 2, 2, 2), np.flip(gradient.reshape(2, 2, 2, 2), axis=2)
    )
    h = 1e-4
    difference = (mixed.fom(x + h * direction) - mixed.fom(x - h * direction)) / (2 * h)
    assert abs(difference) > 1e-8
    np.testing.assert_allclose(gradient @ direction, difference, rtol=0.005, atol=1e-9)
    print(
        "Mixed 3D tensor/regions/Mirror FD: relative_error",
        abs((gradient @ direction - difference) / difference),
    )
