import meep as mp
import meep.adjoint as mpa
import numpy as np
import pytest

import tama_m as tm
from tama_m.design_collection import _resolve_designs
from test_cylindrical_finite_difference import _make_cylindrical_problem
from test_multiple_designs import _problem
from test_native_design_3d import _make_3d_problem


@pytest.mark.mpi2
@pytest.mark.parametrize("case", ("two_blocks", "one_z_layer", "cylindrical"))
def test_design_regions_match_geometry_blocks(case):
    if case == "two_blocks":
        reference, _ = _problem("multi")
        sim = reference._simulation_spec
        problem = tm.BroadbandTDAObjective(
            designs=[
                mpa.DesignRegion(b.material, center=b.center, size=b.size)
                for b in sim.geometry
            ],
            simulation=sim,
            t_final=24,
            chunk_balancer=None,
            targets=[tm.FieldTarget(mp.Vector3(0.82, 0.23), mp.Ez)],
            wavelength_bands=[(1.1, 2.0)],
            kernel_length=31,
        )
    else:
        if case == "cylindrical":
            reference = _make_cylindrical_problem(m=1, objective_kind="tda")
        else:
            reference, _ = _make_3d_problem(component=mp.Ex, shape=(2, 2, 1))
        sim = reference._simulation_spec
        reference.chunk_balancer = None
        target = tm.FieldTarget(
            reference._target_monitor.monitor_position,
            reference._target_monitor.component,
        )
        problem = tm.TDAObjective(
            design=mpa.DesignRegion(
                reference.design.material,
                center=reference.design.center,
                size=reference.design.size,
            ),
            simulation=sim,
            target=target,
            t_final=12,
            chunk_balancer=None,
        )
    assert problem._design.shape == reference._design.shape
    rho = np.linspace(0.25, 0.75, int(np.prod(problem._design.shape)))
    f_ref, g_ref = reference.fom_and_grad(rho)
    f, g = problem.fom_and_grad(rho)
    assert np.linalg.norm(g_ref) > 1e-8
    np.testing.assert_allclose(f, f_ref, rtol=1e-12, atol=0)
    np.testing.assert_allclose(g, g_ref, rtol=1e-12, atol=1e-14)


def test_only_finite_aligned_material_grid_blocks_can_be_designs():
    sim = tm.SimulationSpec(cell_size=mp.Vector3(2, 2))
    grid = mp.MaterialGrid(mp.Vector3(2, 2), mp.air, mp.Medium(index=2))
    size = mp.Vector3(1, 1)
    for options in (
        {"e1": mp.Vector3(-1)},
        {"e1": mp.Vector3(0, 1), "e2": mp.Vector3(1)},
        {"e1": mp.Vector3(1, 1)},
    ):
        with pytest.raises(ValueError, match="axis-aligned"):
            _resolve_designs(mp.Block(size=size, material=grid, **options), None, sim)
    with pytest.raises(ValueError, match="finite size"):
        _resolve_designs(mp.Block(size=mp.Vector3(mp.inf, 1), material=grid), None, sim)
    for block in (
        mp.Block(size=size, material=mp.air),
        mp.Ellipsoid(size=size, material=grid),
    ):
        with pytest.raises(TypeError, match="mp.MaterialGrid"):
            _resolve_designs(block, None, sim)


def test_resolving_designs_does_not_call_a_user_factory():
    def factory(*args):
        pytest.fail("design setup called the user's simulation factory")

    grid = mp.MaterialGrid(mp.Vector3(2, 3), mp.air, mp.Medium(index=2))
    flat = mp.Block(size=mp.Vector3(1, 1), material=grid)
    slab = mp.Block(size=mp.Vector3(1, 1, 0.5), material=grid)
    assert _resolve_designs(flat, None, None, factory)[0].shape == (2, 3)
    with pytest.raises(ValueError, match="one-layer design"):
        _resolve_designs(slab, None, None, factory)

    spec = tm.SimulationSpec(cell_size=mp.Vector3(2, 2, 2))
    assert _resolve_designs(slab, None, None, spec.make)[0].shape == (2, 3, 1)
