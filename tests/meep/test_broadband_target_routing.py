import autograd.numpy as npa
import meep as mp
import numpy as np
import pytest

import tama_m as tm
from tama_m import broadband_tda_objective as broadband
from test_mixed_near2far import _problem


@pytest.mark.parametrize("value", [True, np.bool_(True), (mp.Ex, True)])
def test_field_target_rejects_boolean_components(value):
    with pytest.raises(ValueError, match="component"):
        tm.FieldTarget(mp.Vector3(), value)


@pytest.mark.parametrize("broadband", (False, True), ids=("tda", "broadband"))
def test_target_objects_are_the_only_observation_input(broadband):
    region, far, common = _problem()
    point = tm.FieldTarget(mp.Vector3(0.7), mp.Ez)
    flux = tm.FluxTarget(
        mp.FluxRegion(center=mp.Vector3(0.7), size=mp.Vector3(0, 0.25))
    )
    mode = tm.EigenmodeCoefficientTarget(
        mp.ModeRegion(center=mp.Vector3(0.7), size=mp.Vector3(0, 0.25)), frequency=0.7
    )
    constructor = tm.BroadbandTDAObjective if broadband else tm.TDAObjective
    target_key = "targets" if broadband else "target"
    position_key = "monitor_positions" if broadband else "monitor_position"
    selections = (point, region, flux, mode, far)
    if broadband:
        selections += ((far, region), ((point, flux),))
    for target in selections:
        for keyword in (
            position_key,
            "component",
            "adjoint_source_size",
            "adjoint_source_amplitude",
        ):
            with pytest.raises(TypeError, match=keyword):
                constructor(**{target_key: target, keyword: None}, **common)


@pytest.mark.mpi2
@pytest.mark.parametrize("filter_bank", ("power_complementary", "independent"))
def test_shared_detector_group_matches_separate_ports_and_fd(filter_bank):
    _, _, common = _problem()
    ports = tuple(
        tm.FluxTarget(
            mp.FluxRegion(center=mp.Vector3(0.7, y), size=mp.Vector3(0, 0.25))
        )
        for y in (-0.2, 0.2)
    )
    bands = ((1.1, 1.5), (1.5, 2.0))
    options = dict(kernel_length=201, filter_bank=filter_bank, **common)
    if filter_bank == "power_complementary":
        options["transition_width"] = 0.08
    rho = np.linspace(0.3, 0.7, 9)

    def objective(coefficients):
        return lambda histories, dt: dt * sum(
            c * npa.sum(h) for c, h in zip(coefficients, histories)
        )

    coefficients = np.array([[0.2, -0.3], [0.7, 1.1]])
    grouped = tm.BroadbandTDAObjective(
        targets=(ports,),
        wavelength_bands=np.asarray(bands),
        objective=objective(coefficients.ravel()),
        **options,
    )
    value, gradient = grouped.fom_and_grad(rho)
    explicit = tm.BroadbandTDAObjective(
        targets=ports * 2,
        wavelength_bands=(bands[0],) * 2 + (bands[1],) * 2,
        objective=objective(coefficients.ravel()),
        **options,
    )
    for actual, old in zip(grouped.kernels, explicit.kernels):
        np.testing.assert_array_equal(actual, old)
    assert not np.shares_memory(grouped.kernels[0], grouped.kernels[1])
    np.testing.assert_allclose(explicit.fom(rho), value, rtol=1e-12)

    separate = [
        tm.BroadbandTDAObjective(
            targets=p, wavelength_bands=bands, objective=objective(column), **options
        ).fom_and_grad(rho)
        for p, column in zip(ports, coefficients.T)
    ]
    np.testing.assert_allclose(value, sum(v for v, _ in separate), rtol=1e-11)
    np.testing.assert_allclose(
        gradient, sum(g for _, g in separate), rtol=1e-9, atol=1e-12
    )
    direction = np.linspace(-1, 1, rho.size)
    direction /= np.linalg.norm(direction)
    h = 1e-4
    fd = (grouped.fom(rho + h * direction) - grouped.fom(rho - h * direction)) / (2 * h)
    assert abs(fd) > 1e-8
    assert gradient @ direction == pytest.approx(fd, rel=2e-5)


@pytest.mark.mpi2
def test_mixed_weights_follow_observations_in_custom_objective():
    _, far, common = _problem()
    fields = tuple(
        tm.FieldTarget(
            mp.Volume(center=mp.Vector3(0.7), size=mp.Vector3(0, width)), mp.Ez
        )
        for width in (0.2, 0.24)
    )
    bands = (None, (1.1, 1.5), (1.5, 2.0))

    def weighted(histories, dt):
        _, a, b = histories
        _, wa, wb = mixed.target_spatial_weights
        return dt * npa.sum(wa * npa.abs(a) ** 2 + wb * npa.abs(b) ** 2)

    mixed = tm.BroadbandTDAObjective(
        targets=(far, *fields),
        wavelength_bands=bands,
        kernel_length=31,
        objective=weighted,
        **common,
    )
    assert mixed.target_spatial_weights[0] is None
    wa, wb = mixed.target_spatial_weights[1:]
    assert wa.shape == wb.shape == (4,)
    assert wa.sum() == pytest.approx(0.2)
    assert wb.sum() == pytest.approx(0.24)
    temporal = tm.BroadbandTDAObjective(
        targets=fields, wavelength_bands=bands[1:], kernel_length=31, **common
    )
    rho = np.linspace(0.3, 0.7, 9)
    value, gradient = mixed.fom_and_grad(rho)
    expected, expected_gradient = temporal.fom_and_grad(rho)
    np.testing.assert_allclose(value, 2 * expected, rtol=1e-11)
    np.testing.assert_allclose(gradient, 2 * expected_gradient, rtol=1e-9, atol=1e-12)
    far_only = tm.BroadbandTDAObjective(targets=far, **common)
    assert far_only.target_spatial_weights == (None,)


def test_rgb_reference_and_device_use_three_pc_filter_designs_each(monkeypatch):
    import _rgb_router as example

    fit = broadband.firwin2
    fits = []

    def fit_filter(*args, **kwargs):
        fits.append(args[0])
        return fit(*args, **kwargs)

    monkeypatch.setattr(broadband, "firwin2", fit_filter)
    reference, _ = example.make_reference_objective()
    assert fits == [example.KERNEL_LENGTH] * 3
    device, _, _ = example.make_device_objective(np.ones(3))
    assert fits == [example.KERNEL_LENGTH] * 6
    assert len(device.kernels) == 9
    for i, kernel in enumerate(device.kernels):
        np.testing.assert_array_equal(kernel, reference.kernels[i // 3])


def test_distinct_target_groups_keep_band_and_port_order():
    _, _, common = _problem()
    a = tm.FieldTarget(mp.Vector3(0.5), mp.Ez)
    b = tm.FieldTarget(mp.Vector3(0.7), mp.Ez)
    first, second = (1.1, 1.5), (1.5, 2.0)
    problem = tm.BroadbandTDAObjective(
        targets=((a, b), (b,)),
        wavelength_bands=(first, second),
        kernel_length=31,
        **common,
    )
    assert problem.wavelength_bands == [first, first, second]
    assert list(problem.monitor_positions) == [a.positions, b.positions, b.positions]
