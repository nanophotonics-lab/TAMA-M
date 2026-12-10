from dataclasses import replace

import autograd.numpy as npa
import meep as mp
import numpy as np
import pytest

import tama_m as tm
from test_mixed_near2far import _problem


@pytest.mark.mpi2
@pytest.mark.parametrize("form", ("shared", "repeated", "distinct"))
def test_broadband_solves_once_per_fixed_mode(monkeypatch, form):
    _, _, common = _problem()
    port = tm.EigenmodeCoefficientTarget(
        mp.ModeRegion(center=mp.Vector3(0.7), size=mp.Vector3(0, 0.5)),
        frequency=0.7,
        eig_parity=mp.ODD_Z,
    )
    targets = {
        "shared": port,
        "repeated": (port, port),
        "distinct": (port, replace(port, frequency=0.75)),
    }[form]
    problem = tm.BroadbandTDAObjective(
        targets=targets,
        wavelength_bands=((1.1, 1.5), (1.5, 2.0)),
        kernel_length=31,
        **common,
    )
    frequencies = []
    solve = mp.Simulation.get_eigenmode

    def counted_solve(sim, frequency, *args, **kwargs):
        frequencies.append(frequency)
        return solve(sim, frequency, *args, **kwargs)

    monkeypatch.setattr(mp.Simulation, "get_eigenmode", counted_solve)
    rho = np.linspace(0.3, 0.7, 9)
    value, gradient = problem.fom_and_grad(rho)
    assert value > 0 and np.linalg.norm(gradient) > 0
    assert problem.fom(rho) == pytest.approx(value)
    assert frequencies == ([0.7, 0.75] if form == "distinct" else [0.7])


@pytest.mark.mpi2
@pytest.mark.parametrize("broadband", (False, True))
def test_mode_region_matches_explicit_port_with_custom_objective(broadband):
    _, _, common = _problem()
    center, size = mp.Vector3(0.7), mp.Vector3(0, 0.5)
    volume = mp.Volume(center=center, size=size)
    points = [center + mp.Vector3(0, j / 12) for j in range(-3, 4)]
    weights = np.array([0.5, 1, 1, 1, 1, 1, 0.5]) / 12
    if broadband:
        profile = np.linspace(1, 2, 7)
        options = dict(
            reference_mode_fields={
                mp.Ez: profile,
                mp.Hy: -profile,
                mp.Ey: np.zeros(7),
                mp.Hz: np.zeros(7),
            }
        )
        surface = tm.EigenmodeCoefficientTarget(positions=volume, **options)
    else:
        options = dict(frequency=0.7, eig_parity=mp.ODD_Z)
        surface = tm.EigenmodeCoefficientTarget(mp.ModeRegion(volume=volume), **options)

    explicit = tm.EigenmodeCoefficientTarget(
        points, mp.Vector3(1), volume, spatial_weights=weights, **options
    )
    rho = np.linspace(0.3, 0.7, 9)

    def make(target):
        if broadband:
            return tm.BroadbandTDAObjective(
                **common,
                targets=(target, target),
                wavelength_bands=((1.1, 1.5), (1.5, 2.0)),
                kernel_length=31,
                objective=lambda bands, dt: dt
                * npa.sum(npa.abs(bands[0] + 0.4 * bands[1]) ** 2),
            )
        return tm.TDAObjective(
            **common,
            target=target,
            objective=lambda a, dt: dt * npa.sum(npa.abs(a) ** 2),
        )

    value, gradient = make(explicit).fom_and_grad(rho)
    problem = make(surface)
    new_value, new_gradient = problem.fom_and_grad(rho)
    assert abs(value) > 1e-8 and np.linalg.norm(gradient) > 1e-8
    np.testing.assert_allclose(new_value, value, rtol=1e-9)
    np.testing.assert_allclose(new_gradient, gradient, rtol=1e-8, atol=1e-12)
    direction = np.linspace(0.01, 1, rho.size)
    direction /= np.linalg.norm(direction)
    h = 1e-4
    fd = (problem.fom(rho + h * direction) - problem.fom(rho - h * direction)) / (2 * h)
    assert fd == pytest.approx(new_gradient @ direction, rel=2e-5)


def test_mode_region_orientation_and_weight():
    sim = tm.SimulationSpec(cell_size=mp.Vector3(3, 3), resolution=12)
    port = mp.ModeRegion(
        center=mp.Vector3(0.7), size=mp.Vector3(0, 0.5), direction=mp.X
    )
    target = tm.EigenmodeCoefficientTarget(port, normal=mp.Vector3(-1), frequency=0.7)
    resolved = target._resolve_region(sim)
    assert resolved.normal == mp.Vector3(-1)
    assert resolved.mode_region.center == port.center
    assert resolved.mode_region.size == port.size
    aperture = mp.Volume(center=port.center, size=2 * port.size)
    target = tm.EigenmodeCoefficientTarget(
        port,
        mode_region=aperture,
        frequency=0.7,
    )
    resolved = target._resolve_region(sim)
    assert resolved.mode_region is aperture
    np.testing.assert_allclose(
        resolved.spatial_weights, np.array([0.5, 1, 1, 1, 1, 1, 0.5]) / 12
    )
    for region in (port, mp.Volume(center=port.center, size=port.size)):
        with pytest.raises(ValueError, match="quadrature weights"):
            tm.EigenmodeCoefficientTarget(region, spatial_weights=(1.0,), frequency=0.7)
    with pytest.raises(ValueError, match="weight must be 1"):
        tm.EigenmodeCoefficientTarget(
            mp.ModeRegion(center=port.center, size=port.size, weight=-1),
            frequency=0.7,
        )
