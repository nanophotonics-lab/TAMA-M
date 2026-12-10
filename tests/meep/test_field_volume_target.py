import autograd.numpy as npa
import meep as mp
import numpy as np
import pytest

import tama_m as tm
from test_mixed_near2far import _problem


@pytest.mark.parametrize("broadband", (False, True), ids=("tda", "broadband"))
@pytest.mark.parametrize("factory", (False, True), ids=("spec", "factory"))
@pytest.mark.parametrize("cylindrical", (False, True), ids=("cartesian", "cylindrical"))
def test_fixed_geometry_field_components_match_simulation(
    broadband, factory, cylindrical
):
    position = mp.Vector3(0.5)
    driven, invalid = (mp.Er, mp.Ex) if cylindrical else (mp.Ex, mp.Er)
    unexcited = mp.Ep if cylindrical else mp.Ez
    spec = tm.SimulationSpec(
        cell_size=mp.Vector3(2, 0, 2) if cylindrical else mp.Vector3(2, 2),
        dimensions=mp.CYLINDRICAL if cylindrical else 2,
        resolution=8,
        sources=[
            mp.Source(mp.ContinuousSource(0.7), component=driven, center=position)
        ],
    )
    scene = {"sim_factory": lambda: spec.make()} if factory else {"simulation": spec}

    def measure(component):
        target = tm.FieldTarget(position, component)
        if broadband:
            return tm.BroadbandTDAObjective(
                targets=target,
                wavelength_bands=((1, 2),),
                kernel_length=7,
                t_final=2,
                **scene,
            ).fom()
        return tm.TDAObjective(target=target, t_final=2, **scene).fom()

    assert measure(driven) > 0
    assert measure(unexcited) == 0
    for selection in (invalid, (driven, invalid)):
        with pytest.raises(ValueError, match="coordinate system"):
            measure(selection)


def test_volume_field_coordinates_and_cylindrical_measure():
    simulation = tm.SimulationSpec(
        cell_size=mp.Vector3(2, 0, 2), dimensions=mp.CYLINDRICAL, resolution=4
    )
    volume = mp.Volume(center=mp.Vector3(0.5), size=mp.Vector3(0.5, 0, 1))
    target = tm.FieldTarget(volume, mp.Ez)._resolve_region(simulation)
    assert target.sample_shape == (3, 5)
    points = np.array([tuple(p) for p in target.positions])
    np.testing.assert_allclose(points[:, 0], np.repeat([0.25, 0.5, 0.75], 5))
    np.testing.assert_allclose(points[:, 2], np.tile(np.linspace(-0.5, 0.5, 5), 3))
    assert sum(target.spatial_weights) == pytest.approx(np.pi * (0.75**2 - 0.25**2))


@pytest.mark.mpi2
@pytest.mark.parametrize("path", ("single", "custom-single", "custom-broadband"))
@pytest.mark.parametrize("x_radius", (0, 1), ids=("line", "plane"))
def test_volume_field_objective_and_gradient_match_explicit_points(path, x_radius):
    _, _, common = _problem()
    center = mp.Vector3(0.7, 0.0)
    size = mp.Vector3(2 * x_radius / 12, 4 / 12)
    points = [
        center + mp.Vector3(i / 12, j / 12)
        for i in range(-x_radius, x_radius + 1)
        for j in range(-2, 3)
    ]
    weights = np.array([0.5, 1, 1, 1, 0.5]) / 12
    if x_radius:
        weights = np.outer([0.5, 1, 0.5], weights) / 12
    component = mp.Ez if path == "single" else (mp.Ez, mp.Hy)
    reference = tm.FieldTarget(points, sample_shape=weights.shape, component=component)
    volume = tm.FieldTarget(mp.Volume(center=center, size=size), component=component)
    rho = np.linspace(0.3, 0.7, 9)

    def coupled(ez, hy, dt):
        assert ez.shape[1:] == hy.shape[1:] == weights.shape
        return dt * npa.sum(npa.abs(ez + 0.3 * hy) ** 2)

    def problem(target):
        if path == "custom-broadband":
            return tm.BroadbandTDAObjective(
                targets=(target, target),
                wavelength_bands=((1.1, 1.6), (1.6, 2)),
                kernel_length=31,
                objective=lambda bands, dt: coupled(bands[0][0], bands[1][1], dt),
                **common,
            )
        if path == "custom-single":
            return tm.TDAObjective(target=target, objective=coupled, **common)
        if target is reference:
            return tm.TDAObjective(
                target=target,
                objective=lambda ez, dt: 0.5 * dt * npa.sum(weights * npa.abs(ez) ** 2),
                **common,
            )
        return tm.TDAObjective(target=target, **common)

    expected, expected_gradient = problem(reference).fom_and_grad(rho)
    obj = problem(volume)
    value, gradient = obj.fom_and_grad(rho)
    assert abs(expected) > 1e-8 and np.linalg.norm(expected_gradient) > 1e-8
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-12, atol=1e-13)
    if path == "custom-broadband":
        direction = np.linspace(-1, 1, rho.size)
        direction /= np.linalg.norm(direction)
        h = 3e-4
        fd = (obj.fom(rho + h * direction) - obj.fom(rho - h * direction)) / (2 * h)
        np.testing.assert_allclose(gradient @ direction, fd, rtol=0.005, atol=1e-10)


@pytest.mark.mpi2
@pytest.mark.parametrize("broadband", (False, True), ids=("tda", "broadband"))
def test_singleton_region_retains_its_spatial_axis_and_matches_point_gradient(
    broadband,
):
    _, _, common = _problem()
    position = mp.Vector3(0.7, 0.125)
    rho = np.linspace(0.3, 0.7, 9)

    def evaluate(geometry, spatial_shape):
        target = tm.FieldTarget(geometry, component=(mp.Ez, mp.Hy))

        def intensity(ez, hy, dt):
            assert ez.shape[1:] == hy.shape[1:] == spatial_shape
            return dt * npa.sum(npa.abs(ez + 0.3 * hy) ** 2)

        if broadband:
            obj = tm.BroadbandTDAObjective(
                targets=target,
                wavelength_bands=[(1.1, 2.0)],
                kernel_length=31,
                objective=lambda bands, dt: intensity(*bands[0], dt),
                **common,
            )
        else:
            obj = tm.TDAObjective(target=target, objective=intensity, **common)
        return obj.fom_and_grad(rho)

    point_value, point_gradient = evaluate(mp.Volume(center=position), ())
    value, gradient = evaluate([position], (1,))
    assert point_value > 1e-8 and np.linalg.norm(point_gradient) > 1e-8
    np.testing.assert_allclose(value, point_value, rtol=1e-12)
    np.testing.assert_allclose(gradient, point_gradient, rtol=1e-12, atol=1e-13)
