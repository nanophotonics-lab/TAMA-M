from contextlib import contextmanager

import autograd.numpy as npa
import meep as mp
import numpy as np
import pytest
import scipy.interpolate as spi
from scipy.signal import convolve, freqz

import tama_m as tm
import tama_m.eigenmode as eigenmode_module
import tama_m.flux as flux_module
import tama_m.broadband_tda_objective as broadband_module
from tama_m.objectives import _tabulated_cubic_source
from _objective_test_helpers import (
    restartable_spec,
    _FakeFields,
    _fake_indexed_transpose_stencil,
    _run_fake_adjoint_loop,
)


def _make_minimal_broadband(**kwargs):
    params = dict(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: None,
        t_final=1.0,
        targets=tm.FieldTarget(mp.Vector3(), mp.Ez),
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=9,
        dt=0.05,
    )
    params.update(kwargs)
    return tm.BroadbandTDAObjective(**params)


def test_broadband_auto_balancer_is_default_for_direct_unset_simulation_spec():
    spec = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
    )
    objective = _make_minimal_broadband(
        simulation=spec,
        sim_factory=None,
    )

    assert isinstance(objective.chunk_balancer, tm.AdaptiveAdjointChunkBalancer)


def test_broadband_none_disables_automatic_balancing():
    spec = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
    )
    objective = _make_minimal_broadband(
        simulation=spec,
        sim_factory=None,
        chunk_balancer=None,
    )

    assert objective.chunk_balancer is None


def test_broadband_auto_balancer_resolves_fresh_sources_once_per_evaluation():
    resolved = []

    def make_sources():
        sources = (
            mp.Source(
                mp.GaussianSource(frequency=1.0, fwidth=0.2),
                mp.Ez,
                center=mp.Vector3(),
            ),
        )
        resolved.append(sources)
        return sources

    spec = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
        sources=make_sources,
    )
    objective = _make_minimal_broadband(
        simulation=spec,
        sim_factory=None,
    )
    made = []
    spec.make = lambda sources=None: made.append(sources) or object()

    first = objective._forward_sources_for_evaluation()
    objective._make_forward_simulation(first)
    second = objective._forward_sources_for_evaluation()
    objective._make_forward_simulation(second)

    assert len(resolved) == 2
    assert first is resolved[0]
    assert second is resolved[1]
    assert first is not second
    assert made == [first, second]


@pytest.mark.parametrize(
    "t_final",
    (True, np.bool_(False), 0.0, -1.0, np.inf, -np.inf, np.nan),
)
def test_broadband_requires_positive_finite_t_final(t_final):
    with pytest.raises(
        ValueError,
        match="t_final must be a positive finite number",
    ):
        _make_minimal_broadband(t_final=t_final)


def _make_joint_filter_bank(**kwargs):
    params = dict(
        targets=[tm.FieldTarget(mp.Vector3(x), mp.Ez) for x in (0.0, 0.1, 0.2, 0.3)],
        wavelength_bands=[
            (0.4, 0.5),
            (0.5, 0.6),
            (0.6, 0.7),
            (0.7, 0.8),
        ],
        kernel_length=2001,
        dt=0.0125,
        filter_bank="power_complementary",
        transition_width=0.08,
    )
    params.update(kwargs)
    return _make_minimal_broadband(**params)


@pytest.mark.parametrize(
    "bands, options",
    [
        ([(0.4, 0.5)], {}),
        ([(0.4, 0.5), (0.4, 0.5)], {}),
        ([(0.4, 0.5), (0.6, 0.7)], {}),
        ([(0.4, 0.6), (0.5, 0.7)], {}),
        ([(0.4, 0.5), (0.5, 0.6)], {"kernel_length": 1}),
        ([(0.4, 0.5), (0.5, 0.6)], {"kernel_length": 8}),
        ([(0.4, 0.5), (0.5, 0.6)], {"kernel_window": "hann"}),
        ([(0.4, 0.5), (0.5, 0.6)], {"kernel_window": None}),
    ],
)
def test_automatic_independent_bank_matches_explicit_kernels(bands, options):
    default = _make_minimal_broadband(wavelength_bands=bands, **options)
    explicit = _make_minimal_broadband(
        wavelength_bands=bands, filter_bank="independent", **options
    )
    assert default.filter_bank == "independent"
    np.testing.assert_array_equal(default.kernels, explicit.kernels)


@pytest.mark.parametrize("order", [(2, 0, 1), (1, 0, 1, 2)])
def test_automatic_pc_bank_preserves_observation_order(order):
    bands = ((0.4, 0.5), (0.5, 0.6), (0.6, 0.7))
    options = dict(kernel_length=501, dt=0.05)
    explicit = _make_minimal_broadband(
        wavelength_bands=bands, filter_bank="power_complementary", **options
    )
    actual = _make_minimal_broadband(
        wavelength_bands=[bands[i] for i in order], **options
    )
    assert actual.filter_bank == "power_complementary"
    np.testing.assert_array_equal(actual.kernels, [explicit.kernels[i] for i in order])


@pytest.mark.parametrize(
    "bands, expected_bank",
    [
        ([(0.4, 0.5)], "independent"),
        ([(0.4, 0.5), (0.5, 0.6)], "power_complementary"),
    ],
)
def test_temporal_filters_default_to_2001_taps(bands, expected_bank):
    args = dict(
        sim_factory=lambda sources=None: None,
        update_design=lambda _: None,
        t_final=1.0,
        targets=tm.FieldTarget(mp.Vector3(), mp.Ez),
        wavelength_bands=bands,
        dt=0.05,
    )
    default = tm.BroadbandTDAObjective(**args)
    explicit = tm.BroadbandTDAObjective(**args, kernel_length=2001)

    assert default.filter_bank == expected_bank
    assert all(kernel.size == 2001 for kernel in default.kernels)
    np.testing.assert_array_equal(default.kernels, explicit.kernels)


def test_automatic_pc_width_fits_a_short_kernel_and_respects_explicit_width():
    bands = ((0.4, 0.5), (0.5, 0.6))
    automatic = _make_minimal_broadband(wavelength_bands=bands)
    width = (1 / 0.5 - 1 / 0.6) / 2
    assert automatic.resolved_transition_width == pytest.approx(width)
    explicit = _make_minimal_broadband(
        wavelength_bands=bands,
        filter_bank="power_complementary",
        transition_width=width,
    )
    np.testing.assert_array_equal(automatic.kernels, explicit.kernels)
    with pytest.raises(ValueError, match="transition_width"):
        _make_minimal_broadband(wavelength_bands=bands, transition_width=0.8)


def test_broadband_rejects_unknown_filter_bank():
    with pytest.raises(ValueError, match="filter_bank"):
        _make_minimal_broadband(filter_bank="equiripple")


def test_power_complementary_filter_bank_requires_multiple_bands():
    with pytest.raises(ValueError, match="at least two"):
        _make_minimal_broadband(filter_bank="power_complementary")


@pytest.mark.parametrize(
    "wavelength_bands",
    (
        [(0.4, 0.5), (0.55, 0.65)],
        [(0.4, 0.55), (0.5, 0.6)],
        [(0.5, 0.6), (0.4, 0.5)],
    ),
)
def test_power_complementary_filter_bank_requires_ordered_contiguous_bands(
    wavelength_bands,
):
    with pytest.raises(ValueError, match="contiguous"):
        _make_minimal_broadband(
            targets=[tm.FieldTarget(mp.Vector3(x), mp.Ez) for x in (0.0, 0.1)],
            wavelength_bands=wavelength_bands,
            kernel_length=101,
            filter_bank="power_complementary",
            transition_width=0.2,
        )


@pytest.mark.parametrize(
    "transition_width",
    (True, 0.0, -0.1, np.nan, np.inf, -np.inf),
)
def test_power_complementary_filter_bank_requires_positive_transition_width(
    transition_width,
):
    with pytest.raises(
        ValueError,
        match="transition_width.*positive finite",
    ):
        _make_joint_filter_bank(transition_width=transition_width)


def test_power_complementary_filter_bank_rejects_overlapping_transitions():
    with pytest.raises(ValueError, match="smaller than every band width"):
        _make_joint_filter_bank(transition_width=0.2)


def test_power_complementary_filter_bank_initially_requires_odd_kernel_length():
    with pytest.raises(ValueError, match="odd"):
        _make_joint_filter_bank(kernel_length=2000)


@pytest.mark.parametrize("kernel_length", (True, 1.5, 0, -1))
def test_broadband_requires_positive_integer_kernel_length(kernel_length):
    with pytest.raises(
        ValueError,
        match="kernel_length must be a positive integer",
    ):
        _make_minimal_broadband(kernel_length=kernel_length)


@pytest.mark.parametrize(
    "block_size",
    (True, np.bool_(False), 0, -1, 1.5),
)
def test_broadband_requires_positive_integer_target_history_block_size(
    block_size,
):
    with pytest.raises(ValueError, match="target_history_block_size"):
        _make_minimal_broadband(target_history_block_size=block_size)


def test_mixed_builtin_targets_keep_full_target_history_path():
    objective = _make_minimal_broadband(
        simulation=tm.SimulationSpec(
            cell_size=mp.Vector3(2.0, 2.0),
        ),
        sim_factory=None,
        targets=(
            tm.FieldTarget((mp.Vector3(),), mp.Ez),
            tm.FluxTarget((mp.Vector3(0.5),), mp.Vector3(1.0)),
        ),
        wavelength_bands=((0.4, 0.5), (0.5, 0.6)),
        target_history_block_size=1,
        chunk_balancer=None,
    )

    assert not objective._uses_distributed_builtin_target_history()


@pytest.mark.parametrize(
    "wavelength_bands",
    (
        [],
        [(0.4, 0.4)],
        [(0.5, 0.4)],
        [(0.0, 0.5)],
        [(0.4, 0.0)],
        [(-0.4, 0.5)],
        [(0.4, -0.5)],
        [(np.nan, 0.5)],
        [(0.4, np.inf)],
        [(-np.inf, 0.5)],
    ),
)
def test_broadband_requires_nonempty_positive_finite_ordered_wavelength_bands(
    wavelength_bands,
):
    with pytest.raises(ValueError, match=r"wavelength.?band"):
        _make_minimal_broadband(
            wavelength_bands=wavelength_bands,
        )


@pytest.mark.parametrize("name", ("dt", "resolution"))
@pytest.mark.parametrize("value", (0.0, -1.0, np.nan, np.inf, -np.inf))
def test_broadband_requires_positive_finite_time_grid_inputs(name, value):
    kwargs = {name: value}
    if name == "resolution":
        kwargs["dt"] = None

    with pytest.raises(
        ValueError,
        match=rf"{name} must be a positive finite number",
    ):
        _make_minimal_broadband(**kwargs)


@pytest.mark.parametrize("beta", (np.nan, np.inf, -np.inf))
def test_broadband_requires_finite_kernel_kaiser_beta(beta):
    with pytest.raises(ValueError, match=r"(?i)beta.*finite"):
        _make_minimal_broadband(
            kernel_window="kaiser",
            kernel_window_params={"beta": beta},
        )


def test_distributed_target_transform_preserves_serial_exception():
    obj = _make_minimal_broadband(
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        targets=[tm.FieldTarget(mp.Vector3(x), mp.Ez) for x in (0.0, 0.1)],
    )
    assert not obj._uses_deduplicated_monitors
    signals = np.zeros((3, 2))

    def transform(target_index):
        if target_index == 0:
            raise ValueError("intentional target transform failure")
        return obj._raw_target_history(signals, target_index)

    with pytest.raises(ValueError, match="intentional target transform failure"):
        obj._distributed_target_transform(signals, transform)


def test_broadband_rejects_rank_inconsistent_custom_callback_state(
    monkeypatch,
):
    reductions = iter((1,))
    monkeypatch.setattr(broadband_module.mp, "count_processors", lambda: 2)
    monkeypatch.setattr(
        broadband_module.mp,
        "sum_to_all",
        lambda value: next(reductions),
    )
    obj = _make_minimal_broadband()

    with pytest.raises(RuntimeError, match="configured consistently"):
        obj.evaluate(None, need_gradient=False)


def test_broadband_tda_objective_rejects_unsupported_symmetries_before_forward_run():
    class SymmetricSimulation:
        symmetries = [object()]

        def __init__(self):
            self.run_called = False
            self.reset_called = False

        def run(self, callback, until):
            self.run_called = True

        def reset_meep(self):
            self.reset_called = True

    simulation = SymmetricSimulation()
    objective = _make_minimal_broadband(
        sim_factory=lambda sources=None: simulation,
    )

    with pytest.raises(ValueError, match="supports only mp.Mirror"):
        objective.evaluate(np.zeros(1), need_gradient=False)

    assert not simulation.run_called
    assert simulation.reset_called


def test_broadband_tda_objective_rejects_unsupported_symmetries_before_adjoint_run():
    forward = _FakeSimulation(0.05, 8)
    adjoint = _FakeSimulation(0.05, 8)
    adjoint.symmetries = [object()]
    simulations = iter((forward, adjoint))
    objective = _make_native_broadband(
        sim_factory=lambda sources=None: next(simulations),
        dt=0.05,
    )

    with _fake_native_path():
        with pytest.raises(ValueError, match="supports only mp.Mirror"):
            objective.evaluate(np.zeros(1))

    assert forward.events.count("run") == 1
    assert "run" not in adjoint.events
    assert "reset_meep" in adjoint.events


def _make_design(shape=(1, 1)):
    air = mp.Medium(epsilon=1.0)
    dielectric = mp.Medium(epsilon=4.0)
    return mp.Block(
        size=mp.Vector3(*shape),
        material=mp.MaterialGrid(mp.Vector3(*shape), air, dielectric),
    )


def _make_cylindrical_design(shape=(1, 1)):
    air = mp.Medium(epsilon=1.0)
    dielectric = mp.Medium(epsilon=4.0)
    nr, nz = shape
    return mp.Block(
        center=mp.Vector3(0.5 * nr, 0, 0),
        size=mp.Vector3(nr, 0, nz),
        material=mp.MaterialGrid(
            mp.Vector3(nr, 1, nz),
            air,
            dielectric,
        ),
    )


def _make_native_broadband(*, shape=(1, 1), **kwargs):
    design = kwargs.pop("design", None)
    if design is None:
        design = _make_design(shape)
    return _make_minimal_broadband(design=design, **kwargs)


def test_distributed_target_transform_requires_native_reduction(
    monkeypatch,
):
    obj = _make_minimal_broadband(
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6), (0.6, 0.7)],
        targets=[tm.FieldTarget(mp.Vector3(x), mp.Ez) for x in (0.0, 0.1, 0.2)],
    )
    monkeypatch.setattr(broadband_module.mp, "count_processors", lambda: 2)
    monkeypatch.setattr(broadband_module.mp, "my_rank", lambda: 0)
    monkeypatch.setattr(
        broadband_module.FastFieldGrid,
        "reduce",
        lambda status: status,
    )
    monkeypatch.setattr(
        broadband_module.FastFieldGrid,
        "reduce_real_inplace",
        lambda local: local + np.array([[0, 2, 0], [0, 2, 0]], dtype=np.float64),
    )
    signals = np.zeros((2, 3), dtype=np.complex128)
    transformed_bands = []

    def transform(band_index):
        transformed_bands.append(band_index)
        return np.full((2, 1), band_index + 1, dtype=np.complex128)

    result = obj._distributed_target_transform(
        signals,
        transform,
    )

    assert transformed_bands == [0, 2]
    assert np.array_equal(
        result,
        np.array([[1, 2, 3], [1, 2, 3]], dtype=np.float64),
    )


def test_broadband_tda_objective_accepts_numpy_kernel_window_options():
    rectangular = _make_minimal_broadband(kernel_window="rectangular")
    hamming = _make_minimal_broadband(kernel_window="hamming")
    kaiser_4 = _make_minimal_broadband(
        kernel_window="kaiser",
        kernel_window_params={"beta": 4.0},
    )
    kaiser_8 = _make_minimal_broadband(
        kernel_window="kaiser",
        kernel_window_params={"beta": 8.0},
    )

    assert not np.allclose(rectangular.kernels[0], hamming.kernels[0])
    assert not np.allclose(kaiser_4.kernels[0], kaiser_8.kernels[0])


def _filter_bank_power_response(obj, frequencies):
    sample_frequency = 1.0 / obj.dt
    return np.asarray(
        [
            np.abs(
                freqz(
                    kernel * obj.dt,
                    worN=frequencies,
                    fs=sample_frequency,
                )[1]
            )
            ** 2
            for kernel in obj.kernels
        ]
    )


def test_power_complementary_panel_b_response_covers_requested_union():
    obj = _make_joint_filter_bank()
    frequencies = np.linspace(1.0 / 0.8, 1.0 / 0.4, 4097)
    power = _filter_bank_power_response(obj, frequencies)
    total_power = np.sum(power, axis=0)

    assert np.min(total_power) >= 0.96
    assert np.max(total_power) <= 1.04

    for edge_index, wavelength_edge in enumerate((0.5, 0.6, 0.7)):
        edge_power = _filter_bank_power_response(
            obj,
            np.asarray([1.0 / wavelength_edge]),
        )[:, 0]
        adjacent = edge_power[edge_index : edge_index + 2]
        assert np.all(adjacent >= 0.4)
        assert np.all(adjacent <= 0.6)
        assert np.sum(edge_power) == pytest.approx(1.0, abs=0.05)


def test_power_complementary_filter_bank_resolves_automatic_transition_width():
    obj = _make_joint_filter_bank(transition_width=None)
    edge_power = _filter_bank_power_response(
        obj,
        np.asarray([1.0 / 0.6]),
    )[:, 0]

    assert all(np.all(np.isfinite(kernel)) for kernel in obj.kernels)
    assert obj.resolved_transition_width == pytest.approx(
        2.0 / (obj.kernel_length * obj.dt)
    )
    assert np.sum(edge_power) == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("complex_signals", (False, True))
def test_power_complementary_filter_transpose_satisfies_bilinear_identity(
    complex_signals,
):
    rng = np.random.default_rng(20260812 + int(complex_signals))
    obj = _make_joint_filter_bank()
    signals = rng.standard_normal((257, 4))
    filtered_covectors = rng.standard_normal((257 + obj.kernel_length - 1, 4))
    if complex_signals:
        signals = signals + 1j * rng.standard_normal(signals.shape)
        filtered_covectors = filtered_covectors + 1j * rng.standard_normal(
            filtered_covectors.shape
        )

    filtered = obj.filter_monitor_signals(signals)
    pulled_back = obj._filter_transpose_adjoint_signals(
        filtered_covectors,
    )

    assert np.real(np.sum(filtered_covectors * filtered)) == pytest.approx(
        np.real(np.sum(pulled_back * signals)),
        rel=2.0e-12,
        abs=2.0e-12,
    )


@pytest.mark.parametrize("complex_signals", (False, True))
def test_power_complementary_smooth_min_matches_directional_finite_difference(
    complex_signals,
):
    rng = np.random.default_rng(20260814 + int(complex_signals))
    beta = 0.7

    def smooth_min(values):
        return -npa.log(npa.sum(npa.exp(-beta * values))) / beta

    def filtered_power(bands, dt):
        return smooth_min(
            npa.stack([0.5 * dt * npa.sum(npa.abs(band) ** 2) for band in bands])
        )

    obj = _make_joint_filter_bank(objective=filtered_power)
    signals = rng.standard_normal((257, 4))
    direction = rng.standard_normal(signals.shape)
    if complex_signals:
        signals = signals + 1j * rng.standard_normal(signals.shape)
        direction = direction + 1j * rng.standard_normal(direction.shape)

    filtered_signals = obj.filter_monitor_signals(signals)
    parts = [filtered_signals[:, s] for s in obj._target_slices]
    _, covectors, _ = obj._joint_observation_pullbacks(parts, False, (), True)
    monitor_adjoint_signals = obj._filter_transpose_adjoint_signals(covectors)
    adjoint_derivative = obj.dt * np.real(np.sum(monitor_adjoint_signals * direction))

    def objective(values):
        filtered_values = obj.filter_monitor_signals(values)
        return filtered_power(filtered_values.T, obj.dt)

    step = 1.0e-6
    finite_difference = (
        objective(signals + step * direction) - objective(signals - step * direction)
    ) / (2.0 * step)

    assert adjoint_derivative == pytest.approx(
        finite_difference,
        rel=2.0e-8,
        abs=2.0e-9,
    )


def test_broadband_tda_objective_exports_and_filters_signals():
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: None,
        t_final=1.0,
        targets=tm.FieldTarget(mp.Vector3(), mp.Ez),
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=9,
        dt=0.05,
    )

    signal = np.zeros((32, 1), dtype=np.complex128)
    signal[16, 0] = 1.0
    filtered = obj.filter_monitor_signals(signal)

    assert filtered.shape == (signal.shape[0] + obj.kernel_length - 1, 1)
    assert np.iscomplexobj(filtered)
    assert obj.last_total_fom is None


@pytest.mark.parametrize("kernel_length", (4, 5, 2001))
@pytest.mark.parametrize("channel_count", (1, 3))
def test_temporal_fft_convolution_matches_direct_linear_convolution(
    kernel_length,
    channel_count,
):
    rng = np.random.default_rng(20260731 + kernel_length + channel_count)
    sample_count = 10001 if kernel_length == 2001 else 23
    signal = rng.standard_normal((sample_count, channel_count))
    signal = signal + 1j * rng.standard_normal(signal.shape)
    kernel = rng.standard_normal(kernel_length)
    dt = 0.0125

    expected = (
        convolve(
            signal,
            kernel[:, None],
            mode="full",
            method="direct",
        )
        * dt
    )
    actual = broadband_module.temporal_convolve_signal(signal, kernel, dt)

    assert np.allclose(actual, expected, rtol=2.0e-12, atol=2.0e-12)

    cotangent = rng.standard_normal(expected.shape) + 1j * rng.standard_normal(
        expected.shape
    )
    expected_transpose = (
        convolve(
            cotangent,
            kernel[::-1, None].conj(),
            mode="valid",
            method="direct",
        )
        * dt
    )
    actual_transpose = broadband_module.temporal_convolve_signal_transpose(
        cotangent,
        kernel,
        dt,
    )

    assert np.allclose(
        actual_transpose,
        expected_transpose,
        rtol=2.0e-12,
        atol=2.0e-12,
    )


@pytest.mark.parametrize(
    ("signal", "kernel"),
    (
        (np.array([1]), np.array([-1, -1, 4])),
        (
            np.array([True, False, True]),
            np.array([1.0, -1.0, 1.0]),
        ),
    ),
)
def test_temporal_convolution_promotes_nonfloating_signal(signal, kernel):
    expected = np.convolve(signal.astype(float), kernel, "full")
    actual = broadband_module.temporal_convolve_signal(signal, kernel, 1.0)

    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)

    cotangent = np.arange(expected.size).astype(signal.dtype)
    expected_transpose = np.convolve(cotangent.astype(float), kernel[::-1], "valid")
    actual_transpose = broadband_module.temporal_convolve_signal_transpose(
        cotangent,
        kernel,
        1.0,
    )

    assert actual_transpose.dtype == np.float64
    np.testing.assert_allclose(
        actual_transpose, expected_transpose, rtol=2e-12, atol=2e-12
    )


def test_complex_band_adjoint_signal_matches_directional_finite_difference():
    rng = np.random.default_rng(20260723)
    signal = rng.standard_normal(31) + 1j * rng.standard_normal(31)
    direction = rng.standard_normal(31) + 1j * rng.standard_normal(31)
    kernel = rng.standard_normal(8)
    dt = 0.075

    def objective(values):
        filtered = broadband_module.temporal_convolve_signal(values, kernel, dt)
        return 0.5 * np.sum(np.abs(filtered) ** 2) * dt

    filtered = broadband_module.temporal_convolve_signal(signal, kernel, dt)
    adjoint_signal = np.conjugate(
        broadband_module.temporal_convolve_signal_transpose(
            filtered,
            kernel,
            dt,
        )
    )
    adjoint_derivative = dt * np.real(np.sum(adjoint_signal * direction))
    step = 1.0e-6
    finite_difference = (
        objective(signal + step * direction) - objective(signal - step * direction)
    ) / (2.0 * step)

    assert np.allclose(
        adjoint_derivative,
        finite_difference,
        rtol=1.0e-8,
        atol=1.0e-10,
    )


@pytest.mark.parametrize("kernel_length", (4, 5))
def test_custom_band_fom_and_scalarization_match_directional_finite_difference(
    kernel_length,
):
    rng = np.random.default_rng(20260727)
    dt = 0.075
    signals = rng.standard_normal((29, 2)) + 1j * rng.standard_normal((29, 2))
    direction = rng.standard_normal(signals.shape) + 1j * rng.standard_normal(
        signals.shape
    )
    kernels = [
        np.array([0.2, -0.4, 0.7, 0.1, 0.3])[:kernel_length],
        np.array([-0.3, 0.5, 0.8, -0.2, 0.4])[:kernel_length],
    ]

    def fom_fn(history, sample_dt):
        return sample_dt * (
            0.25 * npa.sum(npa.abs(history) ** 4)
            + 0.1 * npa.sum(npa.real(history) ** 2)
        )

    def scalarization_fn(band_objectives):
        return band_objectives[0] + 0.7 * band_objectives[1] ** 2

    obj = _make_minimal_broadband(
        targets=[tm.FieldTarget(mp.Vector3(x), mp.Ez) for x in (0.0, 0.1)],
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        objective=lambda bands, dt: scalarization_fn([fom_fn(b, dt) for b in bands]),
        dt=dt,
        kernel_length=kernel_length,
    )
    obj.kernels = kernels

    def filtered(values):
        return np.column_stack(
            [
                broadband_module.temporal_convolve_signal(
                    values[:, band_index],
                    kernels[band_index],
                    dt,
                )
                for band_index in range(values.shape[1])
            ]
        )

    filtered_signals = filtered(signals)
    parts = [filtered_signals[:, s] for s in obj._target_slices]
    _, covectors, _ = obj._joint_observation_pullbacks(parts, False, (), True)
    monitor_adjoint_signals = obj._filter_transpose_adjoint_signals(covectors)
    adjoint_derivative = dt * np.real(np.sum(monitor_adjoint_signals * direction))

    def objective(values):
        values_by_band = np.array(
            [
                float(fom_fn(filtered(values)[:, band_index], dt))
                for band_index in range(values.shape[1])
            ]
        )
        return scalarization_fn(values_by_band)

    step = 1.0e-6
    finite_difference = (
        objective(signals + step * direction) - objective(signals - step * direction)
    ) / (2.0 * step)

    assert np.allclose(
        adjoint_derivative,
        finite_difference,
        rtol=1.0e-8,
        atol=1.0e-9,
    )


@pytest.mark.parametrize("kernel_length", (4, 5))
def test_mixed_custom_and_default_band_foms_match_directional_finite_difference(
    kernel_length,
):
    rng = np.random.default_rng(20260801)
    dt = 0.075
    signals = rng.standard_normal((31, 2)) + 1j * rng.standard_normal((31, 2))
    direction = rng.standard_normal(signals.shape) + 1j * rng.standard_normal(
        signals.shape
    )
    kernels = (
        np.array([0.2, -0.4, 0.7, 0.1, 0.3])[:kernel_length],
        np.array([-0.3, 0.5, 0.8, -0.2, 0.4])[:kernel_length],
    )

    def first_fom(history, sample_dt):
        return sample_dt * npa.sum(npa.abs(history) ** 4)

    obj = _make_minimal_broadband(
        targets=[tm.FieldTarget(mp.Vector3(x), mp.Ez) for x in (0.0, 0.1)],
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        objective=lambda bands, dt: first_fom(bands[0], dt)
        + 0.2 * dt * npa.sum(npa.abs(bands[1]) ** 2),
        dt=dt,
        kernel_length=kernel_length,
    )
    obj.kernels = list(kernels)

    def filtered(values):
        return np.column_stack(
            [
                broadband_module.temporal_convolve_signal(
                    values[:, band_index],
                    kernels[band_index],
                    dt,
                )
                for band_index in range(values.shape[1])
            ]
        )

    filtered_signals = filtered(signals)
    parts = [filtered_signals[:, s] for s in obj._target_slices]
    _, covectors, _ = obj._joint_observation_pullbacks(parts, False, (), True)
    monitor_adjoint_signals = obj._filter_transpose_adjoint_signals(covectors)
    adjoint_derivative = dt * np.real(np.sum(monitor_adjoint_signals * direction))

    def objective(values):
        filtered_values = filtered(values)
        objectives = np.asarray(
            [
                first_fom(filtered_values[:, 0], dt),
                0.5 * dt * np.sum(np.abs(filtered_values[:, 1]) ** 2),
            ]
        )
        return objectives[0] + 0.4 * objectives[1]

    step = 1.0e-6
    finite_difference = (
        objective(signals + step * direction) - objective(signals - step * direction)
    ) / (2.0 * step)

    assert np.allclose(
        adjoint_derivative,
        finite_difference,
        rtol=1.0e-8,
        atol=1.0e-9,
    )


def test_broadband_flux_filter_pullback_matches_directional_finite_difference():
    rng = np.random.default_rng(20260730)
    dt = 0.075
    target = tm.FluxTarget(
        (mp.Vector3(-0.1), mp.Vector3(0.1)),
        normal=mp.Vector3(-1.0),
        spatial_weights=(0.7, 1.3),
    )
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: None,
        targets=[target],
        t_final=1.0,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=5,
        dt=dt,
    )
    kernel = np.array([0.2, -0.4, 0.7, 0.1])
    obj.kernel_length = kernel.size
    obj.kernels = [kernel]
    signals = rng.standard_normal(
        (23, len(obj._flat_target_positions))
    ) + 1j * rng.standard_normal((23, len(obj._flat_target_positions)))
    direction = rng.standard_normal(signals.shape) + 1j * rng.standard_normal(
        signals.shape
    )

    filtered = obj.filter_monitor_signals(signals)
    band_objectives, filtered_covectors = obj._band_fom_values_and_adjoint_signals(
        filtered,
        need_gradient=True,
    )
    monitor_covectors = obj._filter_transpose_adjoint_signals(
        filtered_covectors,
    )
    adjoint_derivative = dt * np.real(np.sum(monitor_covectors * direction))

    def objective(values):
        return float(
            obj._band_fom_values_and_adjoint_signals(
                obj.filter_monitor_signals(values),
                need_gradient=False,
            )[0][0]
        )

    step = 1.0e-6
    finite_difference = (
        objective(signals + step * direction) - objective(signals - step * direction)
    ) / (2.0 * step)

    assert np.isfinite(band_objectives[0])
    assert np.allclose(
        adjoint_derivative,
        finite_difference,
        rtol=1.0e-8,
        atol=1.0e-9,
    )


def test_joint_objective_requires_a_callable_and_a_scalar():
    with pytest.raises(TypeError, match="callable"):
        _make_minimal_broadband(objective=object())
    obj = _make_minimal_broadband(objective=lambda bands, dt: bands[0][:1])
    for need_gradient in (False, True):
        with pytest.raises(ValueError, match="scalar"):
            obj._joint_observation_pullbacks(
                [np.ones((4, 1))], False, (), need_gradient
            )


def test_native_tabulated_cubic_matches_interp1d():
    times = np.linspace(0.07, 0.37, 9)
    values = np.exp(1j * (0.4 * times + 0.2 * times**2))
    native_source = _tabulated_cubic_source(times, values)
    reference = spi.interp1d(
        times,
        values,
        kind="cubic",
        fill_value=0j,
        bounds_error=False,
    )
    query = np.linspace(times[0], times[-1], 257)
    native_values = np.asarray([native_source(time) for time in query])

    assert np.allclose(native_values, reference(query), rtol=2.0e-14, atol=2.0e-14)
    assert native_source(times[0] - 0.01) == 0j
    assert native_source(times[-1] + 0.01) == 0j

    native_custom_source = mp.CustomSource(src_func=native_source)
    scipy_source = mp.CustomSource(src_func=lambda time: complex(reference(time)))
    native_currents = np.asarray(
        [native_custom_source.swigobj.current(time, 0.01) for time in query]
    )
    scipy_currents = np.asarray(
        [scipy_source.swigobj.current(time, 0.01) for time in query]
    )
    assert np.allclose(native_currents, scipy_currents, rtol=2.0e-14, atol=2.0e-14)


def test_broadband_tda_objective_validates_sampling_interval():
    assert _make_minimal_broadband().sampling_interval == 1
    assert _make_minimal_broadband(sampling_interval=2).sampling_interval == 2

    for invalid_interval in (0, -1, 1.5, True):
        try:
            _make_minimal_broadband(sampling_interval=invalid_interval)
        except ValueError as exc:
            assert "sampling_interval" in str(exc)
        else:
            raise AssertionError("expected ValueError for invalid sampling_interval")

    try:
        _make_minimal_broadband(
            sampling_interval=2,
            max_frequency=1.0,
        )
    except ValueError as exc:
        assert "cannot be combined" in str(exc)
    else:
        raise AssertionError("expected conflicting sampling configuration error")

    configured = _make_minimal_broadband(
        reconstruction_window="kaiser",
        reconstruction_window_params={"beta": 4.0},
        reconstruction_half_width=12,
    )
    assert configured.reconstruction_window == "kaiser"
    assert configured.reconstruction_window_params == {"beta": 4.0}
    assert configured.reconstruction_half_width == 12

    try:
        _make_minimal_broadband(reconstruction_half_width=0)
    except ValueError as exc:
        assert "reconstruction_half_width" in str(exc)
    else:
        raise AssertionError("expected invalid reconstruction half-width error")


@pytest.mark.parametrize(
    ("wavelength_bands", "max_frequency"),
    (
        ([(0.4, 0.5)], 2.49),
        ([(0.5, 0.6), (0.25, 0.3)], 3.99),
    ),
)
def test_broadband_max_frequency_must_cover_band_upper_edges(
    wavelength_bands,
    max_frequency,
):
    monitor_positions = [
        mp.Vector3(0.1 * index) for index in range(len(wavelength_bands))
    ]

    with pytest.raises(ValueError, match="highest wavelength-band frequency"):
        _make_minimal_broadband(
            targets=[tm.FieldTarget(p, mp.Ez) for p in monitor_positions],
            wavelength_bands=wavelength_bands,
            max_frequency=max_frequency,
        )


def test_broadband_max_frequency_allows_exact_band_upper_edge():
    obj = _make_minimal_broadband(max_frequency=2.5)

    assert obj.max_frequency == 2.5


def test_broadband_max_frequency_preserves_iterable_bands():
    wavelength_bands = (band for band in [(0.4, 0.5)])

    obj = _make_minimal_broadband(
        wavelength_bands=wavelength_bands,
        max_frequency=2.5,
    )

    assert obj.wavelength_bands == [(0.4, 0.5)]


@pytest.mark.parametrize(
    "kwargs",
    (
        {"f_low": 0.0},
        {"f_low": 2.0, "f_high": 2.0},
        {"f_high": 5.0},
        {"f_high": 5.1},
        {"dt": np.nan},
        {"length": True},
        {"length": 0},
    ),
)
def test_bandpass_kernel_rejects_invalid_or_aliased_time_grid(kwargs):
    parameters = dict(f_low=1.0, f_high=2.0, dt=0.1, length=9)
    parameters.update(kwargs)

    with pytest.raises(ValueError):
        broadband_module.bandpass_kernel(**parameters)


def test_broadband_time_grid_reconfiguration_is_transactional():
    obj = _make_minimal_broadband(dt=0.05)
    original = (
        obj.dt,
        obj.filter_time,
        obj.run_time,
        tuple(np.array(kernel, copy=True) for kernel in obj.kernels),
    )

    with pytest.raises(ValueError, match="Nyquist"):
        obj._configure_time_grid(0.25)

    assert (obj.dt, obj.filter_time, obj.run_time) == original[:3]
    for actual, expected in zip(obj.kernels, original[3]):
        np.testing.assert_array_equal(actual, expected)


def test_broadband_validates_band_nyquist_against_runtime_time_step():
    simulation = _FakeSimulation(0.25, 8)
    obj = _make_minimal_broadband(
        sim_factory=lambda sources=None: simulation,
        dt=None,
        resolution=10,
    )

    with pytest.raises(ValueError, match="Nyquist"):
        obj.evaluate(np.array([0.0]), need_gradient=False)

    assert "run" not in simulation.events


def test_broadband_tda_objective_requires_design_only_for_gradients(monkeypatch):
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _NativePathPointMonitor,
    )
    update_calls = []
    obj = _make_minimal_broadband(
        update_design=lambda x: update_calls.append(np.array(x, copy=True)),
        sim_factory=lambda sources=None: _FakeSimulation(0.05, 48),
    )
    value, gradient = obj.evaluate(np.array([0.25]), need_gradient=False)
    assert np.isfinite(value)
    assert gradient is None
    assert len(update_calls) == 1

    with np.testing.assert_raises_regex(ValueError, "requires a design region"):
        obj.evaluate(np.array([0.25]))
    assert len(update_calls) == 1


class _FakeSimulation:
    eps_averaging = False

    def __init__(self, dt, samples, actual_time=None):
        self.dt = dt
        self.fields = _FakeFields(dt)
        self.samples = samples
        self.actual_time = actual_time
        self.index = 0
        self.events = []
        self.changed_sources = []

    def run(self, callback, until):
        self.events.append("run")
        for index in range(self.samples):
            self.index = index
            callback(self)

    def get_field_point(self, component, position):
        return np.exp(1j * 0.1 * self.index)

    def round_time(self):
        if self.actual_time is not None:
            return self.actual_time
        return self.dt * (self.samples - 1)

    def restart_fields(self):
        self.events.append("restart_fields")
        self.index = 0

    def clear_dft_monitors(self):
        self.events.append("clear_dft_monitors")

    def change_sources(self, sources):
        self.events.append("change_sources")
        self.changed_sources.append(sources)

    def change_m(self, m):
        self.events.append(("change_m", m))
        self.m = m

    def reset_meep(self):
        self.events.append("reset_meep")


class _FluxFakeSimulation(_FakeSimulation):
    _component_scales = {
        mp.Ey: 2.0,
        mp.Hz: 3.0,
        mp.Ez: 5.0,
        mp.Hy: 7.0,
    }

    def get_field_point(self, component, position):
        return self._component_scales[component] * np.exp(1j * 0.1 * self.index)


class _CylindricalFluxFakeSimulation(_FakeSimulation):
    _component_scales = {
        mp.Er: 2.0,
        mp.Hp: 3.0,
        mp.Ep: 5.0,
        mp.Hr: 7.0,
        mp.Hz: 11.0,
        mp.Ez: 13.0,
    }

    def __init__(self, dt, samples, actual_time=None):
        super().__init__(dt, samples, actual_time=actual_time)
        self.dimensions = mp.CYLINDRICAL
        self.is_cylindrical = True
        self.m = 0

    def get_field_point(self, component, position):
        return self._component_scales[component] * np.exp(1j * 0.1 * self.index)


class _FakeSimulationSpec:
    eps_averaging = False

    def __init__(self, factory, *, dimensions=2, m=0):
        self.factory = factory
        self.resolution = 10
        self.chunk_layout = "initial-layout"
        self.dimensions = dimensions
        self.cell_size = (
            mp.Vector3(2, 0, 2) if dimensions == mp.CYLINDRICAL else mp.Vector3(2, 2)
        )
        self.m = m
        self.make_calls = []

    @property
    def is_cylindrical(self):
        return self.dimensions == mp.CYLINDRICAL

    def make(self, sources=None, *, m=None):
        selected_m = self.m if m is None else m
        self.make_calls.append(sources if m is None else (sources, selected_m))
        simulation = self.factory(sources)
        simulation.dimensions = self.dimensions
        simulation.is_cylindrical = self.is_cylindrical
        simulation.m = selected_m
        return simulation

    def resolve_sources(self, sources=None):
        return () if sources is None else sources


def test_broadband_custom_factory_creates_two_distinct_simulations():
    instances = []

    def make(sources=None):
        sim = _FakeSimulation(0.05, 8)
        instances.append(sim)
        return sim

    objective = _make_native_broadband(sim_factory=make)
    with _fake_native_path():
        objective.evaluate(np.array([0.0]))

    assert len(instances) == 2
    assert instances[0] is not instances[1]
    assert all(sim.events == ["run", "reset_meep"] for sim in instances)


class _FakeAdaptiveBalancer:
    def __init__(self):
        self.prepared = []
        self.prepared_sources = []
        self.prepared_indexed_masks = []
        self.captured = []
        self.rebalanced = []
        self.last_report = {"applied": True}

    def prepare_initial_layout(
        self,
        simulation_spec,
        *,
        adjoint_source_positions,
        indexed_source_mask=None,
        forward_sources=(),
    ):
        self.prepared.append(simulation_spec)
        self.prepared_indexed_masks.append(indexed_source_mask)
        self.prepared_sources.append(tuple(adjoint_source_positions))
        return None

    def capture_timing(self, sim):
        timing = ("timing", len(self.captured))
        self.captured.append((sim, timing))
        return timing

    def rebalance(
        self,
        sim,
        *,
        local_extra_work_seconds,
        local_wall_seconds,
        previous_measurements,
    ):
        self.rebalanced.append(
            (sim, local_extra_work_seconds, local_wall_seconds, previous_measurements)
        )
        return "next-layout"


class _OffsetSampleSimulation(_FakeSimulation):
    def __init__(self, dt, samples, sample_start, actual_time):
        super().__init__(dt, samples, actual_time=actual_time)
        self.sample_start = sample_start
        self.run_finished = False

    def run(self, callback, until):
        self.run_finished = False
        self.run_until = until
        super().run(callback, until)
        self.run_finished = True

    def meep_time(self):
        if self.run_finished:
            return self.actual_time
        return self.sample_start + self.index * self.dt


class _FakeNativeHistorySet:
    instances = []

    def __init__(self, design, components, history_dtype, make_history_memmap):
        self.design = design
        self.components = tuple(components)
        self.history_dtype = history_dtype
        self.make_history_memmap = make_history_memmap
        self.states = {}
        self.sample_calls = 0
        self.cleaned_histories = {}
        self.__class__.instances.append(self)

    def sample_forward(self, sim, row_index, row_capacity):
        self.sample_calls += 1
        width = int(np.prod(self.design.shape))
        sample_values = getattr(sim, "forward_history_values", None)
        sample_value = (
            sim.index + 1.0 if sample_values is None else sample_values[sim.index]
        )
        for component in self.components:
            if component not in self.states:
                history, file = self.make_history_memmap((row_capacity, max(width, 1)))
                self.states[component] = {
                    "array": history,
                    "file": file,
                    "width": width,
                    "signature": np.array([component, width], dtype=np.int64),
                }
            self.states[component]["array"][row_index, :width] = sample_value

    def finish_forward(self, row_count):
        histories = {}
        for component, state in self.states.items():
            state["array"].flush()
            histories[component] = state["array"][:row_count, : state["width"]]
        return histories

    def width(self, component):
        return self.states[component]["width"]

    @property
    def signatures(self):
        return {
            component: state["signature"] for component, state in self.states.items()
        }

    def release_forward(self, *, keep_material_plans=False):
        pass

    def take_material_plans(self, sim):
        return {}

    def cleanup_memmaps(self):
        for component, state in self.states.items():
            history = state["array"]
            if history is not None:
                self.cleaned_histories[component] = np.array(
                    history[: self.sample_calls, : state["width"]],
                    copy=True,
                )
                history.flush()
                state["array"] = None
            state["file"].close()


class _FakeNativeAccumulator:
    instances = []

    def __init__(self, design, components, signatures, midpoint):
        self.design = design
        self.components = tuple(components)
        self.signatures = signatures
        self.midpoint = midpoint
        self.fields = {}
        self.local = np.zeros(design.shape, dtype=np.complex128)
        self.accumulated = []
        self.sample_steps = []
        self.__class__.instances.append(self)

    def accumulate(self, sim, component, forward_derivative):
        values = np.asarray(forward_derivative).reshape(self.design.shape)
        self.local += values
        self.accumulated.append((component, np.array(values, copy=True)))
        self.sample_steps.append(sim.index)

    def reduce(self):
        return self.local.copy()

    def release(self):
        pass


class _NativePathPointMonitor:
    def __init__(self, sim, component, positions):
        self.sim = sim
        self.component = component
        self.positions = positions

    def sample_history_into(self, destination):
        destination[:] = [
            self.sim.get_field_point(self.component, position)
            for position in self.positions
        ]

    @staticmethod
    def reduce_history(history):
        return history

    def indexed_transpose_stencil(self):
        return _fake_indexed_transpose_stencil(self)


@contextmanager
def _fake_native_path():
    original_history = broadband_module._NativeDesignHistorySet
    original_accumulator = broadband_module._NativeDesignAccumulator
    original_point_monitor = broadband_module.FastPointMonitor
    original_adjoint_loop = broadband_module._run_native_adjoint_loop
    _FakeNativeHistorySet.instances = []
    _FakeNativeAccumulator.instances = []
    try:
        broadband_module._NativeDesignHistorySet = _FakeNativeHistorySet
        broadband_module._NativeDesignAccumulator = _FakeNativeAccumulator
        broadband_module.FastPointMonitor = _NativePathPointMonitor
        broadband_module._run_native_adjoint_loop = _run_fake_adjoint_loop
        yield
    finally:
        broadband_module._NativeDesignHistorySet = original_history
        broadband_module._NativeDesignAccumulator = original_accumulator
        broadband_module.FastPointMonitor = original_point_monitor
        broadband_module._run_native_adjoint_loop = original_adjoint_loop


class _RaisingSimulation:
    eps_averaging = False

    def __init__(self):
        self.index = 0

    def run(self, callback, until):
        callback(self)
        raise RuntimeError("simulation failed")

    def get_field_point(self, component, position):
        return 1.0

    def reset_meep(self):
        pass


def test_broadband_value_only_scalarization_skips_autograd(monkeypatch):
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _NativePathPointMonitor,
    )
    dt = 0.05

    def joint(bands, dt):
        return float(dt * sum(np.sum(np.abs(band) ** 2) for band in bands))

    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: _FakeSimulation(dt, 48),
        t_final=1.0,
        targets=tm.FieldTarget(mp.Vector3(), mp.Ez),
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=9,
        dt=dt,
        objective=joint,
    )

    value, gradient = obj.evaluate(np.array([0.0]), need_gradient=False)

    assert gradient is None
    assert np.isfinite(value)
    assert obj.last_total_fom == value


def test_broadband_value_only_uses_custom_band_fom_without_adjoint_callback(
    monkeypatch,
):
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _NativePathPointMonitor,
    )
    dt = 0.05
    filtered = np.array(
        [
            [1.0 + 0.5j, 2.0 - 0.25j],
            [0.5 - 0.2j, -1.0 + 0.75j],
        ],
        dtype=np.complex128,
    )
    calls = []

    def fom_fn(history, sample_dt):
        return 0.25 * np.sum(np.abs(history) ** 4) * sample_dt

    def objective(bands, sample_dt):
        calls.append(len(bands))
        return sum(fom_fn(history, sample_dt) for history in bands)

    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: _FakeSimulation(dt, 48),
        t_final=1.0,
        targets=[tm.FieldTarget(mp.Vector3(x), mp.Ez) for x in (0.0, 0.1)],
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=9,
        dt=dt,
        objective=objective,
    )
    obj._distributed_filter_monitor_signals = lambda _: filtered

    value, gradient = obj.evaluate(np.array([0.0]), need_gradient=False)

    expected = np.array(
        [fom_fn(filtered[:, band_index], dt) for band_index in range(filtered.shape[1])]
    )
    assert gradient is None
    assert value == np.sum(expected)
    assert calls == [2]


def test_broadband_tda_objective_reduces_point_monitor_history_once_after_forward():
    class _DeferredPointMonitor:
        instances = []

        def __init__(self, sim, component, positions):
            self.sim = sim
            self.component = component
            self.positions = positions
            self.sample_calls = 0
            self.reduce_calls = 0
            self.reduced_shape = None
            self.__class__.instances.append(self)

        def sample_history_into(self, destination):
            self.sample_calls += 1
            destination[:] = [
                self.sim.get_field_point(self.component, position)
                for position in self.positions
            ]

        def reduce_history(self, history):
            self.reduce_calls += 1
            self.reduced_shape = history.shape
            return history

        def indexed_transpose_stencil(self):
            return _fake_indexed_transpose_stencil(self)

    dt = 0.05
    obj = _make_minimal_broadband(
        sim_factory=lambda sources=None: _FakeSimulation(dt, 8),
        t_final=0.2,
        kernel_length=3,
        dt=dt,
    )

    original_point_monitor = broadband_module.FastPointMonitor
    try:
        broadband_module.FastPointMonitor = _DeferredPointMonitor
        value, gradient = obj.evaluate(np.array([0.0]), need_gradient=False)
    finally:
        broadband_module.FastPointMonitor = original_point_monitor

    monitor = _DeferredPointMonitor.instances[-1]
    assert np.isfinite(value)
    assert gradient is None
    assert monitor.sample_calls == 8
    assert monitor.reduce_calls == 1
    assert monitor.reduced_shape == (8, 1)


def test_broadband_tda_objective_reuses_simulation_spec_for_adjoint_run(monkeypatch):
    dt = 0.05
    simulation_instance = _FakeSimulation(dt, 8)
    simulation = restartable_spec(monkeypatch, lambda sources=None: simulation_instance)
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        simulation=simulation,
        t_final=0.2,
        targets=tm.FieldTarget(mp.Vector3(), mp.Ez),
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    assert simulation.make_calls == [None]
    assert simulation_instance.events == [
        "run",
        "restart_fields",
        "clear_dft_monitors",
        "change_sources",
        "run",
        "reset_meep",
    ]
    assert len(simulation_instance.changed_sources) == 1
    assert isinstance(
        simulation_instance.changed_sources[0][0],
        mp.IndexedSource,
    )


def test_broadband_uses_indexed_sources_for_both_point_targets(monkeypatch):
    dt = 0.05
    simulation_instance = _FakeSimulation(dt, 8)
    simulation = restartable_spec(monkeypatch, lambda sources=None: simulation_instance)
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        simulation=simulation,
        targets=[
            tm.FieldTarget(mp.Vector3(-0.1), mp.Ez),
            tm.FieldTarget(mp.Vector3(0.1), mp.Ez),
        ],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=3,
        dt=dt,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    sources = simulation_instance.changed_sources[0]
    assert len(sources) == 2
    assert all(isinstance(source, mp.IndexedSource) for source in sources)


def test_broadband_cylindrical_separate_adjoint_uses_negative_forward_mode():
    dt = 0.05
    simulation_instances = []

    def make_simulation(sources=None):
        simulation = _FakeSimulation(dt, 8)
        simulation_instances.append(simulation)
        return simulation

    simulation = _FakeSimulationSpec(
        make_simulation,
        dimensions=mp.CYLINDRICAL,
        m=-1,
    )
    obj = _make_native_broadband(
        design=_make_cylindrical_design(),
        sim_factory=None,
        simulation=simulation,
        targets=tm.FieldTarget(mp.Vector3(), mp.Hp),
        t_final=0.2,
        kernel_length=3,
        dt=dt,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    assert obj.gradient_components == (mp.Er, mp.Ep, mp.Ez)
    assert simulation.make_calls[0] is None
    assert simulation.make_calls[1][1] == 1
    assert simulation_instances[0].m == -1
    assert simulation_instances[1].m == 1
    assert _FakeNativeAccumulator.instances[-1].midpoint is False


def test_broadband_cylindrical_builds_indexed_source_for_each_target():
    dt = 0.05
    amplitude = 1.0
    simulation = _FakeSimulationSpec(
        lambda sources=None: _FakeSimulation(dt, 8),
        dimensions=mp.CYLINDRICAL,
        m=1,
    )
    obj = _make_native_broadband(
        design=_make_cylindrical_design(),
        sim_factory=None,
        simulation=simulation,
        targets=[tm.FieldTarget(mp.Vector3(x), mp.Er) for x in (0.7, 0.9)],
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        t_final=0.2,
        kernel_length=3,
        dt=dt,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    adjoint_sources, adjoint_mode = simulation.make_calls[1]
    assert adjoint_mode == -1
    assert len(adjoint_sources) == 2
    assert all(isinstance(source, mp.IndexedSource) for source in adjoint_sources)
    assert all(
        np.array_equal(source.amp_arr, np.array([amplitude]))
        for source in adjoint_sources
    )
    assert adjoint_sources[0].srcdata is not adjoint_sources[1].srcdata


def test_broadband_cylindrical_maps_grouped_stencils_to_target_order(
    monkeypatch,
):
    class _TaggedPointMonitor:
        def __init__(self, sim, component, positions):
            self.component = component
            self.positions = tuple(positions)

        def sample_history_into(self, destination):
            destination[:] = 1.0

        @staticmethod
        def reduce_history(history):
            return history

        def indexed_transpose_stencil(self):
            return (
                np.arange(len(self.positions) + 1, dtype=np.intp),
                tuple(
                    (self.component, local_index)
                    for local_index in range(len(self.positions))
                ),
                np.arange(1, len(self.positions) + 1, dtype=float),
            )

    targets = [
        tm.FieldTarget(mp.Vector3(0.7), mp.Er),
        tm.FieldTarget(mp.Vector3(0.8), mp.Ep),
        tm.FieldTarget(mp.Vector3(0.9), mp.Er),
    ]
    simulation = _FakeSimulationSpec(
        lambda sources=None: _FakeSimulation(0.05, 8),
        dimensions=mp.CYLINDRICAL,
        m=1,
    )
    obj = tm.BroadbandTDAObjective(
        design=_make_cylindrical_design(),
        simulation=simulation,
        targets=targets,
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6), (0.6, 0.7)],
        kernel_length=3,
        dt=0.05,
    )
    source_calls = []

    def capture_source(
        time_source,
        component,
        center,
        indexed_stencil,
    ):
        source_calls.append((component, indexed_stencil))
        return [object()]

    monkeypatch.setattr(
        broadband_module,
        "_adjoint_point_sources",
        capture_source,
    )
    monkeypatch.setattr(
        broadband_module,
        "_NativeDesignHistorySet",
        _FakeNativeHistorySet,
    )
    monkeypatch.setattr(
        broadband_module,
        "_NativeDesignAccumulator",
        _FakeNativeAccumulator,
    )
    monkeypatch.setattr(
        broadband_module,
        "_run_native_adjoint_loop",
        _run_fake_adjoint_loop,
    )
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _TaggedPointMonitor,
    )

    obj.evaluate(np.array([0.0]))

    assert [
        (component, stencil[0], stencil[1].tolist())
        for component, stencil in source_calls
    ] == [
        (mp.Er, ((mp.Er, 0),), [1.0]),
        (mp.Ep, ((mp.Ep, 0),), [1.0]),
        (mp.Er, ((mp.Er, 1),), [2.0]),
    ]


@pytest.mark.parametrize("forward_mode", [-1, 0, 1])
@pytest.mark.parametrize(
    ("component", "m0_components"),
    [
        (mp.Ep, (mp.Ep,)),
        (mp.Hr, (mp.Ep,)),
        (mp.Hz, (mp.Ep,)),
        (mp.Er, (mp.Er, mp.Ez)),
        (mp.Ez, (mp.Er, mp.Ez)),
        (mp.Hp, (mp.Er, mp.Ez)),
    ],
)
def test_broadband_cylindrical_gradient_components_follow_mode_polarization(
    forward_mode,
    component,
    m0_components,
):
    simulation = _FakeSimulationSpec(
        lambda sources=None: _FakeSimulation(0.05, 8),
        dimensions=mp.CYLINDRICAL,
        m=forward_mode,
    )

    obj = _make_native_broadband(
        design=_make_cylindrical_design(),
        sim_factory=None,
        simulation=simulation,
        targets=tm.FieldTarget(mp.Vector3(), component),
        t_final=0.2,
        kernel_length=3,
        dt=0.05,
    )

    expected = m0_components if forward_mode == 0 else (mp.Er, mp.Ep, mp.Ez)
    assert obj.gradient_components == expected


def test_broadband_cylindrical_reuse_flips_mode(monkeypatch):
    dt = 0.05
    simulation_instance = _FakeSimulation(dt, 8)
    simulation = restartable_spec(
        monkeypatch,
        lambda sources=None: simulation_instance,
        dimensions=mp.CYLINDRICAL,
        m=1,
    )
    obj = _make_native_broadband(
        design=_make_cylindrical_design(),
        sim_factory=None,
        simulation=simulation,
        targets=tm.FieldTarget(mp.Vector3(), mp.Hr),
        t_final=0.2,
        kernel_length=3,
        dt=dt,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    assert simulation.make_calls == [None]
    assert simulation_instance.events == [
        "run",
        ("change_m", -1),
        "restart_fields",
        "clear_dft_monitors",
        "change_sources",
        "run",
        "reset_meep",
    ]
    assert simulation_instance.m == -1


def test_broadband_rejects_custom_cylindrical_gradient_factory():
    dt = 0.05

    def make_simulation(sources=None):
        simulation = _FakeSimulation(dt, 8)
        simulation.dimensions = mp.CYLINDRICAL
        simulation.is_cylindrical = True
        simulation.m = 1
        return simulation

    obj = _make_native_broadband(
        sim_factory=make_simulation,
        t_final=0.2,
        kernel_length=3,
        dt=dt,
    )

    with np.testing.assert_raises_regex(
        ValueError,
        "requires simulation=SimulationSpec",
    ):
        obj.evaluate(np.array([0.0]))


def test_broadband_rejects_cylindrical_spec_with_cartesian_design():
    simulation = _FakeSimulationSpec(
        lambda sources=None: _FakeSimulation(0.05, 8),
        dimensions=mp.CYLINDRICAL,
        m=0,
    )

    with np.testing.assert_raises_regex(
        ValueError,
        "must not extend below r=0",
    ):
        _make_native_broadband(
            sim_factory=None,
            simulation=simulation,
        )


def test_broadband_accepts_cylindrical_adaptive_chunk_balancing():
    simulation = _FakeSimulationSpec(
        lambda sources=None: _FakeSimulation(0.05, 8),
        dimensions=mp.CYLINDRICAL,
        m=0,
    )
    balancer = _FakeAdaptiveBalancer()

    objective = _make_native_broadband(
        design=_make_cylindrical_design(),
        sim_factory=None,
        simulation=simulation,
        chunk_balancer=balancer,
    )

    assert objective.chunk_balancer is balancer


def test_broadband_tda_objective_updates_time_grid_from_meep_fields_dt(monkeypatch):
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _NativePathPointMonitor,
    )
    dt = 0.03125
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: _FakeSimulation(dt, 16),
        t_final=0.25,
        targets=tm.FieldTarget(mp.Vector3(), mp.Ez),
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=5,
    )

    obj.evaluate(np.array([0.0]), need_gradient=False)

    assert obj.dt == dt
    assert obj.filter_time == 5 * dt
    assert obj.run_time == obj.t_final


def test_broadband_tda_objective_falls_back_to_simulation_resolution():
    obj = _make_minimal_broadband(dt=None)
    sim = type("ResolutionOnlySimulation", (), {"resolution": 8})()

    assert obj.time_step(sim) == 0.0625


def test_broadband_tda_objective_uses_courant_for_resolution_fallback():
    obj = _make_minimal_broadband(dt=None)
    sim = type(
        "ResolutionOnlySimulation",
        (),
        {"resolution": 8, "Courant": 0.25},
    )()

    assert obj.time_step(sim) == 0.03125


def test_broadband_tda_objective_validates_explicit_dt_against_meep_fields_dt():
    obj = _make_minimal_broadband(dt=0.03125)

    assert obj.time_step(_FakeSimulation(0.03125, 1)) == 0.03125
    with pytest.raises(ValueError, match="does not match Meep fields.dt"):
        obj.time_step(_FakeSimulation(0.04, 1))


def test_broadband_tda_objective_initializes_time_grid_from_simulation_courant():
    simulation = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
        courant=0.3,
    )
    obj = _make_minimal_broadband(
        dt=None,
        resolution=None,
        simulation=simulation,
    )

    assert obj.dt == pytest.approx(0.03)


def test_filter_monitor_signals_requires_resolved_time_grid():
    obj = _make_minimal_broadband(dt=None)

    with np.testing.assert_raises_regex(
        RuntimeError,
        "requires dt, resolution, or a prior evaluation",
    ):
        obj.filter_monitor_signals(np.zeros((4, 1), dtype=np.complex128))


@pytest.mark.parametrize("shape", ((4,), (2, 4, 1)))
def test_filter_monitor_signals_requires_two_dimensional_input(shape):
    obj = _make_minimal_broadband()

    with pytest.raises(ValueError, match=r"signals must have shape"):
        obj.filter_monitor_signals(np.zeros(shape, dtype=np.complex128))


@pytest.mark.parametrize("channel_count", (0, 2))
def test_filter_monitor_signals_requires_expected_channel_width(channel_count):
    obj = _make_minimal_broadband()

    with pytest.raises(ValueError, match=r"signals.*channel"):
        obj.filter_monitor_signals(np.zeros((4, channel_count), dtype=np.complex128))


@pytest.mark.parametrize("component", (mp.Ez, mp.Hy))
@pytest.mark.parametrize("rounded_time", (False, True))
def test_broadband_tda_objective_adjoint_source_uses_reversed_forward_sample_times(
    component,
    rounded_time,
):
    dt = 0.05
    actual_time = 8 * dt
    sample_start = 2 * dt
    sources = []
    simulations = []
    raw_covector = np.array([2 + 1j, -3 + 0.5j, 5 - 2j, -7 - 0.8j])

    def make_simulation(adjoint_sources=None):
        if adjoint_sources is not None:
            sources.extend(adjoint_sources)
        sim = _OffsetSampleSimulation(dt, 4, sample_start, actual_time)
        if rounded_time:
            sim.round_time = lambda: float(np.float32(actual_time))
        simulations.append(sim)
        return sim

    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        sim_factory=make_simulation,
        t_final=sample_start + 3 * dt,
        targets=tm.FieldTarget(mp.Vector3(), component),
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )

    obj._filter_transpose_adjoint_signals = lambda *_: raw_covector[:, None]
    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    assert len(sources) == 1
    expected_forward_times = sample_start + dt * np.arange(4)
    magnetic = component == mp.Hy
    source_times = (
        actual_time + (dt if magnetic else 0.5 * dt) - expected_forward_times[::-1]
    )
    # Meep samples J at (m + 1/2) dt and M at m dt.
    current_steps = source_times / dt - (0.0 if magnetic else 0.5)
    assert np.allclose(current_steps, np.round(current_steps))
    actual = sources[0].amplitude * np.array(
        [sources[0].src.src_func(time) for time in source_times]
    )
    expected = (-1.0 if magnetic else 1.0) * raw_covector[::-1]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert _FakeNativeAccumulator.instances[-1].midpoint is False
    assert simulations[-1].run_until == (
        float(np.float32(actual_time)) if rounded_time else actual_time
    )


def test_broadband_tda_objective_stores_real_meep_histories_as_float64():
    class _RealSampleSimulation(_FakeSimulation):
        def __init__(self):
            super().__init__(0.05, 8)
            self.fields.is_real = True

        def get_field_point(self, component, position):
            return float(self.index + 1)

    obj = _make_native_broadband(
        sim_factory=lambda sources=None: _RealSampleSimulation(),
        dt=0.05,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    assert _FakeNativeHistorySet.instances[0].history_dtype == np.dtype(np.float64)


def test_broadband_rejects_simulation_mode_mutation_before_gradient_run():
    simulation = _FakeSimulationSpec(
        lambda sources=None: pytest.fail("simulation must not be constructed"),
        dimensions=mp.CYLINDRICAL,
        m=1,
    )
    obj = _make_native_broadband(
        design=_make_cylindrical_design(),
        sim_factory=None,
        simulation=simulation,
        targets=tm.FieldTarget(mp.Vector3(0.5), mp.Er),
        wavelength_bands=[(0.4, 0.5)],
        dt=0.05,
    )
    simulation.m = 0

    with pytest.raises(ValueError, match="must not change"):
        obj.evaluate(np.array([0.0]))


@pytest.mark.parametrize(
    "position",
    (mp.Vector3(-0.1, 0.0, 0.0), mp.Vector3(0.1, 0.2, 0.0)),
)
def test_broadband_rejects_invalid_cylindrical_point_coordinates(position):
    simulation = _FakeSimulationSpec(
        lambda sources=None: _FakeSimulation(0.05, 8),
        dimensions=mp.CYLINDRICAL,
        m=0,
    )
    obj = _make_native_broadband(
        design=_make_cylindrical_design(),
        sim_factory=None,
        simulation=simulation,
        targets=tm.FieldTarget(position, mp.Ez),
        wavelength_bands=[(0.4, 0.5)],
        dt=0.05,
    )

    with pytest.raises(ValueError, match="cylindrical target positions"):
        obj.evaluate(np.array([0.0]), need_gradient=False)


def _track_history_files(obj):
    history_files = []
    allocate = obj._make_history_memmap

    def track_file(shape, *, dtype=None):
        history, file = allocate(shape, dtype=dtype)
        history_files.append(file)
        return history, file

    obj._make_history_memmap = track_file
    return history_files


def test_broadband_tda_objective_cleans_history_memmaps_when_forward_run_raises():
    obj = _make_native_broadband(
        sim_factory=lambda sources=None: _RaisingSimulation(),
    )
    history_files = _track_history_files(obj)
    with _fake_native_path(), pytest.raises(RuntimeError, match="simulation failed"):
        obj.evaluate(np.array([0.0]))

    assert history_files
    assert all(file.closed for file in history_files)


def test_broadband_tda_objective_cleans_reused_simulation_when_adjoint_run_raises(
    monkeypatch,
):
    class _FailingAdjointSimulation(_FakeSimulation):
        def run(self, callback, until):
            if self.events.count("run") == 1:
                self.events.append("run")
                self.index = 0
                callback(self)
                raise RuntimeError("adjoint simulation failed")
            super().run(callback, until)

    dt = 0.05
    simulation_instance = _FailingAdjointSimulation(dt, 8)
    simulation = restartable_spec(monkeypatch, lambda sources=None: simulation_instance)
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        simulation=simulation,
        t_final=0.2,
        targets=tm.FieldTarget(mp.Vector3(), mp.Ez),
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )
    history_files = _track_history_files(obj)
    with (
        _fake_native_path(),
        pytest.raises(RuntimeError, match="adjoint simulation failed"),
    ):
        obj.evaluate(np.array([0.0]))

    assert history_files
    assert all(file.closed for file in history_files)

    assert simulation_instance.events == [
        "run",
        "restart_fields",
        "clear_dft_monitors",
        "change_sources",
        "run",
        "reset_meep",
    ]


def test_broadband_tda_objective_sampling_interval_subsamples_design_grid_only():
    dt = 0.05

    def evaluate(
        *,
        sampling_interval=1,
        max_frequency=None,
        samples=9,
        reconstruction_window="kaiser",
        reconstruction_half_width=64,
    ):
        obj = _make_native_broadband(
            sim_factory=lambda sources=None: _FakeSimulation(dt, samples),
            dt=dt,
            sampling_interval=sampling_interval,
            max_frequency=max_frequency,
            reconstruction_window=reconstruction_window,
            reconstruction_half_width=reconstruction_half_width,
        )
        assert obj.reconstruction_window == reconstruction_window
        assert obj.reconstruction_half_width == reconstruction_half_width
        monitor_sample_counts = []
        original_filter = obj.filter_monitor_signals

        def capture_monitor_samples(signals):
            monitor_sample_counts.append(signals.shape[0])
            return original_filter(signals)

        obj._distributed_filter_monitor_signals = capture_monitor_samples
        value, gradient = obj.evaluate(np.array([0.0]))
        history = _FakeNativeHistorySet.instances[-1]
        accumulator = _FakeNativeAccumulator.instances[-1]
        return (
            value,
            gradient,
            history.sample_calls,
            len(accumulator.accumulated),
            monitor_sample_counts[0],
            accumulator.sample_steps,
            obj.last_sampling_interval,
        )

    with _fake_native_path():
        full_rate = evaluate()
        half_rate = evaluate(
            sampling_interval=2,
            reconstruction_window="blackman",
            reconstruction_half_width=8,
        )
        nyquist_rate = evaluate(max_frequency=4.0)
        aligned_terminal = evaluate(sampling_interval=2, samples=7)

    assert full_rate[2:] == (9, 9, 9, list(range(9)), 1)
    assert half_rate[2:] == (5, 9, 9, list(range(9)), 2)
    assert nyquist_rate[2:] == half_rate[2:]
    assert aligned_terminal[2:] == (4, 7, 7, list(range(7)), 2)
    assert np.allclose(half_rate[0], full_rate[0])
    assert np.allclose(nyquist_rate[0], full_rate[0])


def test_broadband_tda_objective_uses_automatic_scalarization_coefficients():
    dt = 0.05
    seen = {"adjoint_values": []}

    class _FakeInterp:
        def __call__(self, _):
            return 0.0

    def fake_tabulated_sources(times, values):
        seen["adjoint_values"].append(np.array(values, copy=True))
        return tuple(_FakeInterp() for _ in range(np.asarray(values).shape[1]))

    def scalarization_fn(band_objectives):
        return 2.0 * band_objectives[0] + 1.5 * band_objectives[1] ** 2

    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        sim_factory=lambda sources=None: _FakeSimulation(dt, 8),
        t_final=7 * dt,
        targets=[tm.FieldTarget(mp.Vector3(x), mp.Ez) for x in (0.0, 0.1)],
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=3,
        dt=dt,
        objective=lambda bands, dt: scalarization_fn(
            [0.5 * dt * npa.sum(npa.abs(b) ** 2) for b in bands]
        ),
    )
    obj.kernels = [
        np.array([1.0, 2.0, 3.0]),
        np.array([4.0, 5.0, 6.0]),
    ]
    filtered = np.column_stack(
        [
            np.linspace(1.0, 2.0, 10) + 1j * np.linspace(0.2, 0.9, 10),
            np.linspace(3.0, 4.0, 10) - 1j * np.linspace(0.4, 1.1, 10),
        ]
    ).astype(np.complex128)
    obj._distributed_filter_monitor_signals = lambda _: filtered

    original_tabulated_sources = broadband_module._tabulated_cubic_sources
    try:
        broadband_module._tabulated_cubic_sources = fake_tabulated_sources
        with _fake_native_path():
            obj.evaluate(np.array([0.0]))
    finally:
        broadband_module._tabulated_cubic_sources = original_tabulated_sources

    assert len(seen["adjoint_values"]) == 1
    expected_coefficients = (
        2.0,
        1.5 * dt * np.sum(np.abs(filtered[:, 1]) ** 2),
    )
    for band_index, coefficient in enumerate(expected_coefficients):
        expected = np.conjugate(
            broadband_module.temporal_convolve_signal_transpose(
                filtered[:, band_index] * coefficient,
                obj.kernels[band_index],
                dt,
            )
        )[::-1]
        assert np.allclose(seen["adjoint_values"][0][:, band_index], expected)


def test_broadband_tda_objective_dense_derivative_preserves_forward_history():
    dt = 0.05
    samples = 8
    steps = np.arange(1, samples + 1, dtype=float)
    history_values = (steps**2 + 1j * steps**3).astype(np.complex128)

    def make_simulation(sources=None):
        simulation = _FakeSimulation(dt, samples)
        simulation.forward_history_values = history_values
        return simulation

    obj = _make_native_broadband(
        sim_factory=make_simulation,
        dt=dt,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    history = _FakeNativeHistorySet.instances[-1]
    accumulator = _FakeNativeAccumulator.instances[-1]
    expected_history = history_values[:, None]
    expected_derivative = np.empty_like(history_values)
    expected_derivative[:-1] = np.diff(history_values) / dt
    expected_derivative[-1] = 0
    expected_derivative = expected_derivative.reshape(
        samples,
        *obj._design.shape,
    )[::-1]
    accumulated = np.stack([values for _, values in accumulator.accumulated])

    assert np.array_equal(history.cleaned_histories[mp.Ez], expected_history)
    assert np.array_equal(accumulated, expected_derivative)


def test_broadband_tda_objective_rejects_dense_history_with_one_sample():
    obj = _make_native_broadband(
        sim_factory=lambda sources=None: _FakeSimulation(0.05, 1),
        dt=0.05,
    )

    with _fake_native_path():
        with pytest.raises(RuntimeError, match="at least two field samples"):
            obj.evaluate(np.array([0.0]))


def test_broadband_tda_objective_accepts_bundled_design_simulation_and_targets():
    air = mp.Medium(epsilon=1.0)
    dielectric = mp.Medium(epsilon=4.0)
    design = mp.Block(
        size=mp.Vector3(2.0, 2.0),
        material=mp.MaterialGrid(mp.Vector3(2, 2), air, dielectric),
    )
    simulation = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
    )
    targets = [
        tm.FieldTarget(
            positions=mp.Vector3(0.0, 0.1),
            component=mp.Ez,
        ),
        tm.FieldTarget(
            positions=mp.Vector3(0.0, 0.2),
            component=mp.Ez,
        ),
    ]

    obj = tm.BroadbandTDAObjective(
        design=design,
        simulation=simulation,
        targets=targets,
        t_final=1.0,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=9,
        dt=0.05,
    )

    assert obj.design is design
    assert obj.monitor_positions == [target.positions for target in targets]
    assert obj.component == mp.Ez
    assert obj.gradient_components == (mp.Ez,)


def test_broadband_tda_objective_accepts_heterogeneous_target_settings():
    targets = [
        tm.FieldTarget(
            positions=mp.Vector3(-0.2, 0.1),
            component=mp.Ex,
        ),
        tm.FieldTarget(
            positions=mp.Vector3(0.3, -0.1),
            component=mp.Ey,
        ),
    ]

    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        sim_factory=lambda sources=None: None,
        targets=targets,
        t_final=1.0,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=9,
        dt=0.05,
    )

    assert obj.monitor_positions == [target.positions for target in targets]
    assert obj.target_components == (mp.Ex, mp.Ey)
    assert obj.component is None
    assert obj.gradient_components == (mp.Ex, mp.Ey)


def test_broadband_field_regions_preserve_each_band_history_shape_and_sources():
    dt = 0.05
    targets = [
        tm.FieldTarget(
            mp.Vector3(-0.3, 0.1),
            mp.Ez,
        ),
        tm.FieldTarget(
            (
                mp.Vector3(-0.1, 0.2),
                mp.Vector3(0.1, 0.2),
            ),
            mp.Ez,
            sample_shape=(1, 2),
        ),
        tm.FieldTarget(
            (
                mp.Vector3(-0.2, -0.2),
                mp.Vector3(0.0, -0.2),
                mp.Vector3(0.2, -0.2),
            ),
            mp.Ez,
            sample_shape=(3,),
        ),
    ]
    simulation = _FakeSimulationSpec(lambda sources=None: _FakeSimulation(dt, 8))
    fom_shapes = []

    def objective(bands, sample_dt):
        fom_shapes.extend(history.shape for history in bands)
        return sample_dt * sum(npa.sum(npa.abs(history) ** 2) for history in bands)

    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        simulation=simulation,
        targets=targets,
        t_final=7 * dt,
        wavelength_bands=[
            (0.4, 0.5),
            (0.5, 0.6),
            (0.6, 0.7),
        ],
        kernel_length=3,
        dt=dt,
        objective=objective,
    )

    with _fake_native_path():
        value, gradient = obj.evaluate(np.array([0.0]))

    expected_shapes = [(10,), (10, 1, 2), (10, 3)]
    assert fom_shapes == expected_shapes
    assert np.isfinite(value)
    assert gradient.shape == (1,)

    sources = simulation.make_calls[1]
    assert len(sources) == 6
    assert all(isinstance(source, mp.IndexedSource) for source in sources)
    assert [
        complex(np.asarray(source.amp_arr).reshape(-1)[0]) for source in sources
    ] == [1.0] * 6


def test_broadband_field_regions_deduplicate_matching_monitor_channels():
    positions = (
        mp.Vector3(-0.1),
        mp.Vector3(),
        mp.Vector3(0.1),
    )
    targets = (
        tm.FieldTarget(
            positions[:2],
            mp.Ez,
            sample_shape=(1, 2),
        ),
        tm.FieldTarget(
            positions[1:],
            mp.Ez,
            sample_shape=(2,),
        ),
    )
    obj = _make_minimal_broadband(
        targets=targets,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
    )

    assert len(obj._flat_target_positions) == 4
    assert len(obj._monitor_target_positions) == 3
    assert obj._uses_deduplicated_monitors
    assert np.array_equal(obj._target_monitor_indices[0], (0, 1))
    assert np.array_equal(obj._target_monitor_indices[1], (1, 2))


def test_broadband_field_regions_preserve_distinct_source_operators():
    position = mp.Vector3(0.1, -0.2)
    targets = (tm.FieldTarget((position,), mp.Ez), tm.FieldTarget((position,), mp.Ey))
    obj = _make_minimal_broadband(
        targets=targets,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
    )

    assert len(obj._flat_target_positions) == 2
    assert len(obj._monitor_target_positions) == 2
    assert not obj._uses_deduplicated_monitors


def test_broadband_field_regions_sample_only_unique_monitor_channels(
    monkeypatch,
):
    class RecordingPointMonitor(_NativePathPointMonitor):
        instances = []

        def __init__(self, sim, component, positions):
            super().__init__(sim, component, positions)
            self.__class__.instances.append(self)

    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        RecordingPointMonitor,
    )
    positions = (
        mp.Vector3(-0.1),
        mp.Vector3(),
        mp.Vector3(0.1),
    )
    targets = (
        tm.FieldTarget(positions[:2], mp.Ez),
        tm.FieldTarget(positions[1:], mp.Ez),
    )
    obj = _make_minimal_broadband(
        sim_factory=lambda sources=None: _FakeSimulation(0.05, 8),
        targets=targets,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
    )
    history_shapes = []
    evaluate_bands = obj._distributed_deduplicated_band_objectives

    def record_history_shape(history):
        history_shapes.append(history.shape)
        return evaluate_bands(history)

    monkeypatch.setattr(
        obj,
        "_distributed_deduplicated_band_objectives",
        record_history_shape,
    )

    value, gradient = obj.evaluate(np.array([0.0]), need_gradient=False)

    assert np.isfinite(value)
    assert gradient is None
    assert len(RecordingPointMonitor.instances) == 1
    assert len(RecordingPointMonitor.instances[0].positions) == 3
    assert history_shapes == [(8, 3)]


def test_broadband_deduplicated_regional_pullback_matches_logical_channels():
    rng = np.random.default_rng(20260803)
    spec = tm.SimulationSpec(cell_size=mp.Vector3(1, 1), resolution=4)
    targets = (
        tm.FieldTarget((mp.Vector3(-0.25), mp.Vector3()), mp.Ez, sample_shape=(1, 2)),
        tm.FieldTarget(
            mp.Volume(center=mp.Vector3(0.125), size=mp.Vector3(0.25)), mp.Ez
        ),
    )

    obj = _make_minimal_broadband(
        targets=targets,
        simulation=spec,
        sim_factory=None,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
    )
    assert len(obj._monitor_target_positions) == 3
    np.testing.assert_array_equal(obj.target_spatial_weights[1], [0.125, 0.125])
    unique_history = rng.standard_normal(
        (23, len(obj._monitor_target_positions))
    ) + 1j * rng.standard_normal((23, len(obj._monitor_target_positions)))
    logical_history = unique_history[:, obj._flat_to_monitor_indices]
    filtered = obj.filter_monitor_signals(logical_history)
    expected_objectives, filtered_adjoint = obj._band_fom_values_and_adjoint_signals(
        filtered,
        need_gradient=True,
    )
    logical_adjoint = obj._filter_transpose_adjoint_signals(
        filtered_adjoint,
    )
    expected_unique_adjoint = np.zeros_like(unique_history)
    for logical_index, monitor_index in enumerate(obj._flat_to_monitor_indices):
        expected_unique_adjoint[:, monitor_index] += logical_adjoint[
            :,
            logical_index,
        ]

    actual_objectives = obj._distributed_deduplicated_band_objectives(unique_history)
    actual_unique_adjoint = obj._distributed_deduplicated_adjoint_signals(
        unique_history,
    )

    assert np.allclose(actual_objectives, expected_objectives)
    assert np.allclose(actual_unique_adjoint, expected_unique_adjoint)


def test_broadband_field_region_gradient_requires_simulation_spec():
    target = tm.FieldTarget(
        (mp.Vector3(-0.1), mp.Vector3(0.1)),
        mp.Ez,
    )
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        sim_factory=lambda sources=None: _FakeSimulation(0.05, 8),
        targets=[target],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=0.05,
    )

    with pytest.raises(ValueError, match="requires simulation=SimulationSpec"):
        obj.evaluate(np.array([0.0]))


def test_broadband_flux_target_filters_fields_before_power(monkeypatch):
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _NativePathPointMonitor,
    )
    dt = 0.05
    target = tm.FluxTarget(
        (mp.Vector3(),),
        normal=mp.Vector3(1.0),
        spatial_weights=(1.5,),
    )
    callback_shapes = []

    def fom_fn(power, sample_dt):
        callback_shapes.append(power.shape)
        return np.sum(power) * sample_dt

    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: _FluxFakeSimulation(dt, 8),
        targets=[target],
        t_final=7 * dt,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
        objective=lambda bands, dt: fom_fn(bands[0], dt),
    )

    value, gradient = obj.evaluate(np.array([0.0]), need_gradient=False)

    phase = np.exp(1j * 0.1 * np.arange(8))
    raw = np.column_stack(
        [
            _FluxFakeSimulation._component_scales[component] * phase
            for component in obj._flat_target_components
        ]
    )
    filtered = obj.filter_monitor_signals(raw)
    expected_power = flux_module.power_history(
        obj._target_component_histories(filtered, 0),
        target.normal,
        target.spatial_weights,
    )
    assert callback_shapes == [(9,)]
    assert value == pytest.approx(np.sum(expected_power) * dt)
    assert gradient is None


def test_broadband_flux_targets_deduplicate_exact_monitor_channels():
    positions = (mp.Vector3(-0.1), mp.Vector3(0.1))
    target = tm.FluxTarget(
        positions,
        normal=mp.Vector3(1.0),
        spatial_weights=(0.4, 0.6),
    )
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: _FluxFakeSimulation(0.05, 8),
        targets=[target, target],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=3,
        dt=0.05,
    )

    assert len(obj._flat_target_positions) == 16
    assert len(obj._monitor_target_positions) == 8
    assert np.array_equal(
        obj._target_monitor_indices[0],
        obj._target_monitor_indices[1],
    )


def test_broadband_flux_targets_sample_only_unique_overlapping_channels(
    monkeypatch,
):
    class RecordingPointMonitor(_NativePathPointMonitor):
        instances = []

        def __init__(self, sim, component, positions):
            super().__init__(sim, component, positions)
            self.__class__.instances.append(self)

    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        RecordingPointMonitor,
    )
    positions = (
        mp.Vector3(-0.1),
        mp.Vector3(),
        mp.Vector3(0.1),
    )
    targets = [
        tm.FluxTarget(
            positions[:2],
            normal=mp.Vector3(1.0),
        ),
        tm.FluxTarget(
            positions[1:],
            normal=mp.Vector3(1.0),
        ),
    ]
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: _FluxFakeSimulation(0.05, 8),
        targets=targets,
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=3,
        dt=0.05,
    )
    history_shapes = []
    evaluate_bands = obj._distributed_deduplicated_band_objectives

    def record_history_shape(history):
        history_shapes.append(history.shape)
        return evaluate_bands(history)

    monkeypatch.setattr(
        obj,
        "_distributed_deduplicated_band_objectives",
        record_history_shape,
    )

    obj.evaluate(np.array([0.0]), need_gradient=False)

    assert len(obj._flat_target_positions) == 16
    assert len(obj._monitor_target_positions) == 12
    assert len(RecordingPointMonitor.instances) == 4
    assert {len(monitor.positions) for monitor in RecordingPointMonitor.instances} == {
        3
    }
    assert len(history_shapes) == 1
    assert history_shapes[0][1] == 12


def test_broadband_deduplicated_flux_pullback_matches_logical_channels():
    rng = np.random.default_rng(17)
    positions = (mp.Vector3(-0.1), mp.Vector3(0.1))
    target = tm.FluxTarget(
        positions,
        normal=mp.Vector3(1.0),
        spatial_weights=(0.4, 0.6),
    )
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: _FluxFakeSimulation(0.05, 8),
        targets=[target, target],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=3,
        dt=0.05,
    )
    unique_history = rng.standard_normal(
        (23, len(obj._monitor_target_positions))
    ) + 1j * rng.standard_normal((23, len(obj._monitor_target_positions)))
    logical_history = unique_history[:, obj._flat_to_monitor_indices]
    filtered = obj.filter_monitor_signals(logical_history)
    expected_objectives, filtered_adjoint = obj._band_fom_values_and_adjoint_signals(
        filtered,
        need_gradient=True,
    )
    logical_adjoint = obj._filter_transpose_adjoint_signals(
        filtered_adjoint,
    )
    expected_unique_adjoint = np.zeros_like(unique_history)
    for logical_index, monitor_index in enumerate(obj._flat_to_monitor_indices):
        expected_unique_adjoint[:, monitor_index] += logical_adjoint[
            :,
            logical_index,
        ]

    actual_objectives = obj._distributed_deduplicated_band_objectives(unique_history)
    actual_unique_adjoint = obj._distributed_deduplicated_adjoint_signals(
        unique_history,
    )

    assert np.allclose(actual_objectives, expected_objectives)
    assert np.allclose(actual_unique_adjoint, expected_unique_adjoint)


def test_joint_deduplicated_flux_objective_is_evaluated_once():
    calls = []
    target = tm.FluxTarget(
        (mp.Vector3(),),
        normal=mp.Vector3(1.0),
    )

    def objective(bands, dt):
        calls.append(len(bands))
        return dt * sum(npa.sum(power) for power in bands)

    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: _FluxFakeSimulation(0.05, 8),
        targets=[target, target],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=3,
        dt=0.05,
        objective=objective,
    )
    history = np.ones(
        (8, len(obj._monitor_target_positions)),
        dtype=np.complex128,
    )

    filtered = obj._joint_filtered_histories(history, False)
    _, covectors, _ = obj._joint_observation_pullbacks(filtered, False, (), True)
    assert covectors.shape[1] == len(obj._flat_target_positions)
    assert calls == [2]


def test_broadband_overlapping_flux_targets_sum_shared_adjoint_sources():
    class KeyedPointMonitor(_NativePathPointMonitor):
        def indexed_transpose_stencil(self):
            return (
                np.arange(len(self.positions) + 1, dtype=np.intp),
                tuple(
                    (
                        int(self.component),
                        float(position.x),
                        float(position.y),
                        float(position.z),
                    )
                    for position in self.positions
                ),
                np.ones(len(self.positions), dtype=float),
            )

    dt = 0.05
    positions = (
        mp.Vector3(-0.1),
        mp.Vector3(),
        mp.Vector3(0.1),
    )
    targets = (
        tm.FluxTarget(
            positions[:2],
            normal=mp.Vector3(1.0),
            spatial_weights=(0.4, 0.6),
        ),
        tm.FluxTarget(
            positions[1:],
            normal=mp.Vector3(1.0),
            spatial_weights=(0.3, 0.7),
        ),
    )
    bands = ((0.4, 0.5), (0.5, 0.6))
    weights = (1.0, 0.8)

    def make_objective(simulation, selected_targets, selected_bands, selected_weights):
        return tm.BroadbandTDAObjective(
            design=_make_design(),
            simulation=simulation,
            targets=selected_targets,
            t_final=0.2,
            wavelength_bands=selected_bands,
            filter_bank="independent",
            objective=lambda bands, dt: dt
            * sum(w**2 * npa.sum(b) for w, b in zip(selected_weights, bands)),
            kernel_length=3,
            dt=dt,
        )

    combined_simulation = _FakeSimulationSpec(
        lambda sources=None: _FluxFakeSimulation(dt, 8)
    )
    separate_simulations = [
        _FakeSimulationSpec(lambda sources=None: _FluxFakeSimulation(dt, 8))
        for _ in targets
    ]
    combined = make_objective(
        combined_simulation,
        targets,
        bands,
        weights,
    )
    separate = [
        make_objective(
            simulation,
            (target,),
            (band,),
            (weight,),
        )
        for simulation, target, band, weight in zip(
            separate_simulations,
            targets,
            bands,
            weights,
        )
    ]

    with _fake_native_path():
        broadband_module.FastPointMonitor = KeyedPointMonitor
        combined.evaluate(np.array([0.0]))
        for objective in separate:
            objective.evaluate(np.array([0.0]))

    assert [len(sources) for sources in combined_simulation.make_calls[1:]] == [12]
    times = np.array([0.15, 0.2, 0.25])

    def source_signals(simulation):
        signals = {}
        for sources in simulation.make_calls[1:]:
            for source in sources:
                key = tuple(source.srcdata)
                values = source.amp_arr[0] * np.asarray(
                    [source.src.src_func(time) for time in times]
                )
                signals[key] = signals.get(key, 0.0) + values
        return signals

    actual = source_signals(combined_simulation)
    expected = {}
    for simulation in separate_simulations:
        for key, values in source_signals(simulation).items():
            expected[key] = expected.get(key, 0.0) + values

    assert actual.keys() == expected.keys()
    for key in actual:
        assert np.allclose(
            actual[key],
            expected[key],
            rtol=1.0e-12,
            atol=1.0e-12,
        )


def test_broadband_flux_target_combines_electric_and_magnetic_adjoint_sources():
    dt = 0.05
    simulation = _FakeSimulationSpec(lambda sources=None: _FluxFakeSimulation(dt, 8))
    callback_shapes = []

    def fom_fn(power, sample_dt):
        callback_shapes.append(power.shape)
        return npa.sum(power) * sample_dt

    obj = tm.BroadbandTDAObjective(
        design=_make_design(),
        simulation=simulation,
        targets=[
            tm.FluxTarget(
                (mp.Vector3(),),
                normal=mp.Vector3(1.0),
            )
        ],
        t_final=7 * dt,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
        objective=lambda bands, dt: fom_fn(bands[0], dt),
    )

    with _fake_native_path():
        _, gradient = obj.evaluate(np.array([0.0]))

    assert callback_shapes == [(9,)]
    assert obj.gradient_components == (mp.Ex, mp.Ey, mp.Ez)
    assert len(simulation.make_calls) == 2
    assert [len(sources) for sources in simulation.make_calls[1:]] == [4]
    assert all(
        isinstance(source, mp.IndexedSource)
        for sources in simulation.make_calls[1:]
        for source in sources
    )
    assert [
        accumulator.midpoint for accumulator in _FakeNativeAccumulator.instances
    ] == [False]
    assert gradient.shape == (1,)


def test_broadband_flux_target_reuses_simulation_for_combined_adjoint(monkeypatch):
    dt = 0.05
    simulation_instance = _FluxFakeSimulation(dt, 8)
    simulation = restartable_spec(monkeypatch, lambda sources=None: simulation_instance)
    obj = tm.BroadbandTDAObjective(
        design=_make_design(),
        simulation=simulation,
        targets=[
            tm.FluxTarget(
                (mp.Vector3(),),
                normal=mp.Vector3(1.0),
            )
        ],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    assert simulation.make_calls == [None]
    assert simulation_instance.events == [
        "run",
        "restart_fields",
        "clear_dft_monitors",
        "change_sources",
        "run",
        "reset_meep",
    ]


def test_broadband_flux_reuse_cleans_failed_adjoint_setup(monkeypatch):
    class _FailingRestartSimulation(_FluxFakeSimulation):
        def restart_fields(self):
            self.events.append("restart_fields")
            raise RuntimeError("restart failed")

    dt = 0.05
    simulation_instance = _FailingRestartSimulation(dt, 8)
    simulation = restartable_spec(monkeypatch, lambda sources=None: simulation_instance)
    obj = tm.BroadbandTDAObjective(
        design=_make_design(),
        simulation=simulation,
        targets=[
            tm.FluxTarget(
                (mp.Vector3(),),
                normal=mp.Vector3(1.0),
            )
        ],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )

    with _fake_native_path():
        with pytest.raises(RuntimeError, match="restart failed"):
            obj.evaluate(np.array([0.0]))

    assert simulation_instance.events == [
        "run",
        "restart_fields",
        "reset_meep",
    ]


def test_broadband_flux_target_rejects_unsupported_gradient_paths():
    target = tm.FluxTarget(
        (mp.Vector3(),),
        normal=mp.Vector3(1.0),
    )
    arbitrary_factory = tm.BroadbandTDAObjective(
        design=_make_design(),
        sim_factory=lambda sources=None: _FluxFakeSimulation(0.05, 8),
        targets=[target],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=0.05,
    )
    with pytest.raises(
        ValueError,
        match="FluxTarget gradient evaluation requires",
    ):
        arbitrary_factory.evaluate(np.array([0.0]))

    simulation = _FakeSimulationSpec(lambda sources=None: _FluxFakeSimulation(0.05, 8))
    with pytest.raises(ValueError, match="x-y plane"):
        tm.BroadbandTDAObjective(
            design=_make_design(),
            simulation=simulation,
            targets=[
                tm.FluxTarget(
                    (mp.Vector3(),),
                    normal=mp.Vector3(0.0, 0.0, 1.0),
                )
            ],
            t_final=0.2,
            wavelength_bands=[(0.4, 0.5)],
            kernel_length=3,
            dt=0.05,
        )


def test_broadband_flux_value_rejects_out_of_plane_2d_normal_at_runtime():
    dt = 0.05
    simulation = _FluxFakeSimulation(dt, 8)
    simulation.cell_size = mp.Vector3(2.0, 2.0)
    simulation.resolution = 10
    obj = tm.BroadbandTDAObjective(
        update_design=lambda values: None,
        sim_factory=lambda sources=None: simulation,
        targets=[
            tm.FluxTarget(
                (mp.Vector3(),),
                normal=mp.Vector3(0.0, 0.0, 1.0),
            )
        ],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )

    with pytest.raises(ValueError, match="x-y plane"):
        obj.evaluate(np.array([0.0]), need_gradient=False)


def test_broadband_cylindrical_flux_value_plain_factory_uses_runtime_channels(
    monkeypatch,
):
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _NativePathPointMonitor,
    )
    dt = 0.05
    simulation = _CylindricalFluxFakeSimulation(dt, 8)
    target = tm.FluxTarget(
        (mp.Vector3(0.5),),
        normal=mp.Vector3(0.0, 0.0, 1.0),
        spatial_weights=(1.25,),
    )
    obj = tm.BroadbandTDAObjective(
        update_design=lambda values: None,
        sim_factory=lambda sources=None: simulation,
        targets=[target],
        t_final=7 * dt,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )

    value, gradient = obj.evaluate(
        np.array([0.0]),
        need_gradient=False,
    )

    assert obj._flat_target_components == (
        mp.Er,
        mp.Hp,
        mp.Ep,
        mp.Hr,
    )
    phase = np.exp(1j * 0.1 * np.arange(8))
    raw = np.column_stack(
        [
            simulation._component_scales[component] * phase
            for component in obj._flat_target_components
        ]
    )
    filtered = obj.filter_monitor_signals(raw)
    expected_power = flux_module.power_history(
        obj._target_component_histories(filtered, 0),
        target.normal,
        target.spatial_weights,
        cylindrical=True,
    )
    assert value == pytest.approx(np.sum(expected_power) * dt)
    assert gradient is None


def test_broadband_cylindrical_eigenmode_value_plain_factory_uses_runtime_channels(
    monkeypatch,
):
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _NativePathPointMonitor,
    )
    dt = 0.05
    simulation = _CylindricalFluxFakeSimulation(dt, 8)
    target = tm.EigenmodeCoefficientTarget(
        positions=(mp.Vector3(0.5),),
        normal=mp.Vector3(1.0),
        spatial_weights=(1.5,),
        reference_mode_fields={
            mp.Ep: (1.0,),
            mp.Hz: (1.0,),
            mp.Ez: (0.0,),
            mp.Hp: (0.0,),
        },
        reference_m=0,
    )
    obj = tm.BroadbandTDAObjective(
        update_design=lambda values: None,
        sim_factory=lambda sources=None: simulation,
        targets=[target],
        t_final=7 * dt,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )

    value, gradient = obj.evaluate(
        np.array([0.0]),
        need_gradient=False,
    )

    assert obj._flat_target_components == (
        mp.Ep,
        mp.Hz,
        mp.Ez,
        mp.Hp,
    )
    phase = np.exp(1j * 0.1 * np.arange(8))
    raw = np.column_stack(
        [
            simulation._component_scales[component] * phase
            for component in obj._flat_target_components
        ]
    )
    filtered = obj.filter_monitor_signals(raw)
    expected_coefficients = eigenmode_module.coefficient_history(
        obj._target_component_histories(filtered, 0),
        obj._reference_mode_fields[0],
        target.normal,
        target.spatial_weights,
        cylindrical=True,
    )
    assert value == pytest.approx(np.sum(np.abs(expected_coefficients) ** 2) * dt)
    assert gradient is None


def test_broadband_plain_factory_rejects_surface_coordinate_change(
    monkeypatch,
):
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _NativePathPointMonitor,
    )
    dt = 0.05
    cylindrical_simulation = _CylindricalFluxFakeSimulation(dt, 8)
    cartesian_simulation = _FluxFakeSimulation(dt, 8)
    simulations = iter((cylindrical_simulation, cartesian_simulation))
    obj = tm.BroadbandTDAObjective(
        update_design=lambda values: None,
        sim_factory=lambda sources=None: next(simulations),
        targets=[
            tm.FluxTarget(
                (mp.Vector3(0.5),),
                normal=mp.Vector3(1.0),
            )
        ],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )

    value, gradient = obj.evaluate(
        np.array([0.0]),
        need_gradient=False,
    )
    with pytest.raises(
        ValueError,
        match="target coordinate system does not match",
    ):
        obj.evaluate(np.array([0.0]), need_gradient=False)

    assert np.isfinite(value)
    assert gradient is None
    assert cylindrical_simulation.events == ["run", "reset_meep"]
    assert cartesian_simulation.events == ["reset_meep"]


def test_broadband_explicit_cartesian_metadata_rejects_cylindrical_factory():
    dt = 0.05
    simulation = _CylindricalFluxFakeSimulation(dt, 8)
    simulation_metadata = _FakeSimulationSpec(
        lambda sources=None: _FluxFakeSimulation(dt, 8),
        dimensions=2,
    )
    obj = tm.BroadbandTDAObjective(
        update_design=lambda values: None,
        sim_factory=lambda sources=None: simulation,
        simulation=simulation_metadata,
        targets=[
            tm.FluxTarget(
                (mp.Vector3(0.5),),
                normal=mp.Vector3(1.0),
            )
        ],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
    )

    with pytest.raises(
        ValueError,
        match="target coordinate system does not match",
    ):
        obj.evaluate(np.array([0.0]), need_gradient=False)

    assert simulation.events == ["reset_meep"]
    assert simulation_metadata.make_calls == []


def test_broadband_tda_objective_requires_one_target_per_band():
    with pytest.raises(ValueError, match="targets must match"):
        tm.BroadbandTDAObjective(
            update_design=lambda _: None,
            sim_factory=lambda sources=None: None,
            targets=[tm.FieldTarget(mp.Vector3(), mp.Ez)],
            t_final=1.0,
            wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
            kernel_length=9,
            dt=0.05,
        )


def test_broadband_tda_objective_groups_forward_monitors_by_component(monkeypatch):
    class _GroupedPointMonitor:
        instances = []

        def __init__(self, sim, component, positions):
            self.component = component
            self.positions = tuple(positions)
            self.sample_calls = 0
            self.reduce_calls = 0
            self.reduced_shape = None
            self.__class__.instances.append(self)

        def sample_history_into(self, destination):
            self.sample_calls += 1
            destination[:] = 10 * self.component + np.arange(len(self.positions))

        def reduce_history(self, history):
            self.reduce_calls += 1
            self.reduced_shape = history.shape
            return history

        def indexed_transpose_stencil(self):
            return _fake_indexed_transpose_stencil(self)

    targets = [
        tm.FieldTarget(mp.Vector3(-0.2), mp.Ex),
        tm.FieldTarget(mp.Vector3(0.0), mp.Ey),
        tm.FieldTarget(mp.Vector3(0.2), mp.Ex),
    ]
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        sim_factory=lambda sources=None: _FakeSimulation(0.05, 8),
        targets=targets,
        t_final=7 * 0.05,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6), (0.6, 0.7)],
        kernel_length=3,
        dt=0.05,
    )
    monkeypatch.setattr(
        broadband_module,
        "FastPointMonitor",
        _GroupedPointMonitor,
    )
    monitor_histories = []

    def capture_monitor_history(history):
        monitor_histories.append(np.array(history, copy=True))
        return np.zeros(
            (history.shape[0] + obj.kernel_length - 1, history.shape[1]),
            dtype=history.dtype,
        )

    obj._distributed_filter_monitor_signals = capture_monitor_history

    value, gradient = obj.evaluate(np.array([0.0]), need_gradient=False)

    assert np.isfinite(value)
    assert gradient is None
    assert [
        (monitor.component, monitor.positions)
        for monitor in _GroupedPointMonitor.instances
    ] == [
        (mp.Ex, (targets[0].positions, targets[2].positions)),
        (mp.Ey, (targets[1].positions,)),
    ]
    assert all(monitor.sample_calls == 8 for monitor in _GroupedPointMonitor.instances)
    assert [monitor.reduce_calls for monitor in _GroupedPointMonitor.instances] == [
        1,
        0,
    ]
    assert _GroupedPointMonitor.instances[0].reduced_shape == (8, 3)
    assert np.array_equal(
        monitor_histories[0],
        np.tile(np.array([0.0, 10.0, 1.0]), (8, 1)),
    )


def test_broadband_tda_objective_uses_each_target_for_adjoint_source(monkeypatch):
    targets = [
        tm.FieldTarget(
            mp.Vector3(-0.2, 0.1),
            mp.Ex,
        ),
        tm.FieldTarget(
            mp.Vector3(0.3, -0.1),
            mp.Ey,
        ),
    ]
    simulation_instance = _FakeSimulation(0.05, 8)
    simulation = restartable_spec(monkeypatch, lambda sources=None: simulation_instance)
    balancer = _FakeAdaptiveBalancer()
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        simulation=simulation,
        targets=targets,
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5), (0.5, 0.6)],
        kernel_length=3,
        dt=0.05,
        chunk_balancer=balancer,
    )
    source_calls = []

    def capture_source(
        time_source,
        component,
        center,
        indexed_stencil,
    ):
        source_calls.append((component, center))
        return [object()]

    monkeypatch.setattr(
        broadband_module,
        "_adjoint_point_sources",
        capture_source,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    assert source_calls == [(target.component, target.positions) for target in targets]
    assert balancer.prepared_sources == [tuple(target.positions for target in targets)]
    assert balancer.prepared_indexed_masks == [(True, True)]


def test_broadband_tda_objective_rebalances_without_mutating_input_spec(
    monkeypatch,
):
    dt = 0.05
    simulation_instance = _FakeSimulation(dt, 8)
    simulation = restartable_spec(monkeypatch, lambda sources=None: simulation_instance)
    balancer = _FakeAdaptiveBalancer()
    obj = tm.BroadbandTDAObjective(
        update_design=lambda _: None,
        design=_make_design(),
        simulation=simulation,
        t_final=0.2,
        targets=tm.FieldTarget(mp.Vector3(), mp.Ez),
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
        chunk_balancer=balancer,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    assert simulation.chunk_layout == "initial-layout"
    (prepared,) = balancer.prepared
    assert prepared is not simulation
    assert prepared.chunk_layout == "next-layout"
    assert len(balancer.captured) == 1
    assert len(balancer.rebalanced) == 1
    assert balancer.captured[0][0] is balancer.rebalanced[0][0]
    assert balancer.rebalanced[0][1] > 0.0
    assert balancer.rebalanced[0][2] > 0.0
    assert balancer.rebalanced[0][3] == (balancer.captured[0][1],)
    assert simulation_instance.fields.reset_timer_calls == 1
    assert obj.last_chunk_balance == balancer.last_report


def test_broadband_flux_target_updates_adaptive_layout_after_combined_adjoint(
    monkeypatch,
):
    dt = 0.05
    simulation_instance = _FluxFakeSimulation(dt, 8)
    simulation = restartable_spec(monkeypatch, lambda sources=None: simulation_instance)
    balancer = _FakeAdaptiveBalancer()
    obj = tm.BroadbandTDAObjective(
        design=_make_design(),
        simulation=simulation,
        targets=[
            tm.FluxTarget(
                (mp.Vector3(),),
                normal=mp.Vector3(1.0),
            )
        ],
        t_final=0.2,
        wavelength_bands=[(0.4, 0.5)],
        kernel_length=3,
        dt=dt,
        chunk_balancer=balancer,
    )

    with _fake_native_path():
        obj.evaluate(np.array([0.0]))

    assert simulation.chunk_layout == "initial-layout"
    (prepared,) = balancer.prepared
    assert prepared is not simulation
    assert prepared.chunk_layout == "next-layout"
    assert balancer.prepared_indexed_masks == [(True, True, True, True)]
    assert len(balancer.captured) == 1
    assert len(balancer.rebalanced) == 1
    assert balancer.rebalanced[0][3] == (balancer.captured[0][1],)
    assert simulation_instance.fields.reset_timer_calls == 1
    assert obj.last_chunk_balance == balancer.last_report
