from dataclasses import replace

import numpy as np
import meep as mp
import pytest

from tama_m.design_collection import _as_design_grid

import tama_m as tm


@pytest.mark.parametrize(
    "grid_size, size, coordinate_system, shape",
    [
        ((2, 3, 0), (2, 3, 0), "cartesian", (2, 3)),
        ((2, 3, 4), (2, 3, 4), "cartesian", (2, 3, 4)),
        ((2, 1, 3), (2, 0, 3), "cylindrical", (2, 3)),
    ],
)
def test_design_grid_infers_material_grid_shape(
    grid_size, size, coordinate_system, shape
):
    material = mp.MaterialGrid(mp.Vector3(*grid_size), mp.Medium(index=2), mp.air)
    block = mp.Block(center=mp.Vector3(1), size=mp.Vector3(*size), material=material)
    dimensions = mp.CYLINDRICAL if coordinate_system == "cylindrical" else len(shape)
    spec = tm.SimulationSpec(cell_size=block.size, dimensions=dimensions)
    design = _as_design_grid(block, spec)
    assert design.shape == shape
    assert design.material_grid is material


def test_meep_block_with_single_z_weight_uses_simulation_dimensions():
    grid = mp.MaterialGrid(mp.Vector3(2, 3, 1), mp.air, mp.Medium(index=2))
    block = mp.Block(size=mp.Vector3(2, 3, 0.5), material=grid)
    for dims, shape in ((2, (2, 3)), (3, (2, 3, 1))):
        spec = tm.SimulationSpec(cell_size=mp.Vector3(3, 4, 1), dimensions=dims)
        assert _as_design_grid(block, spec).shape == shape


@pytest.mark.parametrize("n_y, center_r", [(3, 1), (1, 0.25)])
def test_invalid_cylindrical_design_blocks(n_y, center_r):
    grid = mp.MaterialGrid(mp.Vector3(2, n_y, 3), mp.air, mp.Medium(index=2))
    block = mp.Block(
        center=mp.Vector3(center_r), size=mp.Vector3(1, 0, 1.5), material=grid
    )
    sim = tm.SimulationSpec(cell_size=mp.Vector3(2, 0, 3), dimensions=mp.CYLINDRICAL)
    with pytest.raises(ValueError):
        _as_design_grid(block, sim)


def test_simulation_spec_uses_default_or_override_sources():
    default_sources = [
        mp.Source(
            mp.GaussianSource(frequency=1.0, fwidth=0.1),
            component=mp.Ez,
            center=mp.Vector3(),
        )
    ]
    override_sources = [
        mp.Source(
            mp.GaussianSource(frequency=1.2, fwidth=0.1),
            component=mp.Ez,
            center=mp.Vector3(),
        )
    ]
    spec = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
        sources=lambda: default_sources,
    )

    default_sim = spec.make()
    override_sim = spec.make(override_sources)

    assert default_sim.sources is default_sources
    assert override_sim.sources is override_sources


def test_simulation_spec_resolves_callable_sources_once_for_explicit_reuse():
    calls = []

    def make_sources():
        calls.append(None)
        return [
            mp.Source(
                mp.GaussianSource(frequency=1.0, fwidth=0.1),
                component=mp.Ez,
                center=mp.Vector3(0.25, 0.0),
            )
        ]

    spec = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
        sources=make_sources,
    )

    resolved = spec.resolve_sources()
    simulation = spec.make(resolved)

    assert len(calls) == 1
    assert simulation.sources is resolved


def test_simulation_spec_forwards_default_and_custom_courant():
    default_spec = tm.SimulationSpec(cell_size=mp.Vector3(1.0, 1.0))
    custom_spec = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
        courant=0.3,
    )

    assert default_spec.courant == 0.5
    assert default_spec.make().Courant == 0.5
    custom_sim = custom_spec.make()
    assert custom_sim.Courant == 0.3
    custom_sim.init_sim()
    np.testing.assert_allclose(custom_sim.fields.dt, 0.03)
    custom_sim.reset_meep()


def test_simulation_spec_distinguishes_metal_and_gamma_periodic_boundaries():
    metal_spec = tm.SimulationSpec(cell_size=mp.Vector3(1.0, 1.0))
    periodic_spec = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
        k_point=mp.Vector3(),
    )

    metal_sim = metal_spec.make()
    periodic_forward = periodic_spec.make()
    periodic_adjoint = periodic_spec.make([])

    assert metal_spec.k_point is False
    assert metal_sim.k_point is False
    assert periodic_spec.k_point is not False
    assert periodic_forward.k_point is not False
    assert periodic_adjoint.k_point is not False
    assert tuple(periodic_forward.k_point) == (0.0, 0.0, 0.0)
    assert tuple(periodic_adjoint.k_point) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "k_point",
    (True, (0.0, 0.0, 0.0), mp.Vector3(0.1), mp.Vector3(np.nan)),
)
def test_simulation_spec_rejects_unsupported_k_point(k_point):
    with pytest.raises(
        (TypeError, ValueError),
        match="k_point",
    ):
        tm.SimulationSpec(
            cell_size=mp.Vector3(1.0, 1.0),
            k_point=k_point,
        )


def test_simulation_spec_rejects_invalid_courant():
    for courant in (True, 0.0, -0.1, np.nan, np.inf):
        with np.testing.assert_raises_regex(
            ValueError,
            "courant must be a positive finite number",
        ):
            tm.SimulationSpec(
                cell_size=mp.Vector3(1.0, 1.0),
                courant=courant,
            )


@pytest.mark.parametrize("resolution", (True, 0.0, -1.0, np.nan, np.inf))
def test_simulation_spec_rejects_invalid_resolution(resolution):
    with pytest.raises(ValueError, match="resolution must be a positive finite"):
        tm.SimulationSpec(
            cell_size=mp.Vector3(1.0, 1.0),
            resolution=resolution,
        )


@pytest.mark.parametrize("dimensions", (True, 0, 4, -3, "2"))
def test_simulation_spec_rejects_invalid_dimensions(dimensions):
    with pytest.raises(ValueError, match="dimensions must be"):
        tm.SimulationSpec(
            cell_size=mp.Vector3(1.0, 1.0),
            dimensions=dimensions,
        )


def test_cylindrical_simulation_spec_uses_stored_or_overridden_integer_m():
    spec = tm.SimulationSpec(
        cell_size=mp.Vector3(2.0, 0.0, 3.0),
        dimensions=mp.CYLINDRICAL,
        m=1,
    )

    forward_sim = spec.make()
    adjoint_sim = spec.make([], m=-1)

    assert spec.is_cylindrical
    assert spec.m == 1
    assert forward_sim.m == 1
    assert adjoint_sim.m == -1


def test_simulation_spec_rejects_noninteger_or_cartesian_nonzero_m():
    with np.testing.assert_raises_regex(ValueError, "m must be an integer"):
        tm.SimulationSpec(cell_size=mp.Vector3(1.0, 1.0), m=1.5)

    with np.testing.assert_raises_regex(
        ValueError,
        "nonzero m requires dimensions=mp.CYLINDRICAL",
    ):
        tm.SimulationSpec(cell_size=mp.Vector3(1.0, 1.0), m=1)


def test_tda_objective_accepts_bundled_design_simulation_and_target():
    air = mp.Medium(epsilon=1.0)
    dielectric = mp.Medium(epsilon=4.0)
    design = mp.Block(
        size=mp.Vector3(2.0, 2.0),
        material=mp.MaterialGrid(mp.Vector3(2, 2), air, dielectric),
    )
    simulation = tm.SimulationSpec(
        cell_size=mp.Vector3(1.0, 1.0),
    )
    target = tm.FieldTarget(
        positions=mp.Vector3(0.0, 0.25),
        component=mp.Ez,
    )

    obj = tm.TDAObjective(
        design=design,
        simulation=simulation,
        target=target,
        t_final=1.0,
        dt=0.05,
    )

    assert obj.design is design
    obj.update_design([0.4] * design.material.num_params)
    np.testing.assert_array_equal(design.material.weights, 0.4)
    assert obj._target_monitor.monitor_position == target.positions
    assert obj._target_monitor.component == mp.Ez


@pytest.mark.parametrize(
    "position",
    (
        mp.Vector3(np.nan, 0.0, 0.0),
        mp.Vector3(np.inf, 0.0, 0.0),
        mp.Vector3(1.0j, 0.0, 0.0),
    ),
)
def test_point_target_rejects_invalid_position(position):
    with pytest.raises((TypeError, ValueError), match="position.*must"):
        tm.FieldTarget(position, mp.Ez)


@pytest.mark.parametrize("components", [(mp.Hy, mp.Hx), (mp.Hy, mp.Ex)])
def test_field_targets_preserve_requested_component_order(components):
    point = tm.FieldTarget(positions=mp.Vector3(), component=components)
    region = tm.FieldTarget([mp.Vector3()], component=components)
    assert point.component == region.component == components


def test_field_target_preserves_point_and_region_shapes():
    center = mp.Vector3(0.3, 0.2)
    size = mp.Vector3(0, 0.25)
    for geometry in (center, mp.Volume(center=center)):
        point = tm.FieldTarget(geometry, mp.Ez)
        assert point.is_point
        assert point.positions == center
        with pytest.raises(ValueError, match="regional"):
            tm.FieldTarget(geometry, mp.Ez, sample_shape=(1,))

    line = mp.Volume(center=center, size=size)
    for geometry in (
        (center,),
        line,
        mp.Volume(center=center, size=mp.Vector3(z=1e-14)),
    ):
        assert not tm.FieldTarget(geometry, mp.Ez).is_point
    assert tm.FieldTarget([center], mp.Ez).sample_shape == (1,)


def test_point_field_target_allows_dataclass_replace():
    old = tm.FieldTarget(mp.Vector3(), mp.Ez)
    new = replace(old, positions=mp.Vector3(x=0.25))
    assert new.positions == mp.Vector3(x=0.25)
    assert new.component == mp.Ez


def test_surface_component_selection_respects_normal():
    positions, normal = (mp.Vector3(),), mp.Vector3(z=1)
    valid = tm.FluxTarget(positions, normal, component=(mp.Hy, mp.Ex))
    assert valid._component_pairs() == ((mp.Ex, mp.Hy, 1.0),)
    assert (
        tm.FluxTarget(positions, normal, component=mp.Hy)._component_pairs()
        == valid._component_pairs()
    )
    with pytest.raises(ValueError, match="tangential"):
        tm.FluxTarget(positions, normal, component=(mp.Ex, mp.Ey))._component_pairs()
    with pytest.raises(ValueError, match="tangential"):
        tm.FluxTarget(positions, normal, component=mp.Ez)._component_pairs()
    with pytest.raises(ValueError, match="tangential"):
        tm.EigenmodeCoefficientTarget(
            positions,
            normal,
            component=(mp.Ez,),
            reference_mode_fields={
                mp.Ex: [1.0],
                mp.Hy: [1.0],
                mp.Ey: [0.0],
                mp.Hx: [0.0],
            },
        )._field_components()


@pytest.mark.parametrize("kind", ("point", "region", "flux", "mode", "far"))
def test_target_component_input_and_order(kind):
    pos = mp.Vector3(0.5)
    size = mp.Vector3(0, 0.5)
    if kind in ("point", "region"):
        target = tm.FieldTarget(pos if kind == "point" else [pos], mp.Ez)
    elif kind == "flux":
        target = tm.FluxTarget(mp.FluxRegion(center=pos, size=size))
    elif kind == "mode":
        target = tm.EigenmodeCoefficientTarget(
            mp.ModeRegion(center=pos, size=size), frequency=0.7
        )
    else:
        target = tm.Near2FarTarget(
            mp.Near2FarRegion(center=pos, size=size), (0.7,), mp.Vector3(3)
        )

    if kind in ("point", "region"):
        with pytest.raises((ValueError, TypeError), match="component"):
            replace(target, component=None)
    else:
        assert target.component is None
    for value, expected in [
        (mp.Ez, mp.Ez),
        ((mp.Ez,), mp.Ez),
        ((mp.Hy, mp.Ez), (mp.Hy, mp.Ez)),
    ]:
        assert replace(target, component=value).component == expected
    for invalid in (True, -999, [], (mp.Ez, mp.Ez), (mp.Ez, True), {mp.Ez, mp.Hy}):
        with pytest.raises((TypeError, ValueError), match="component"):
            replace(target, component=invalid)
    with pytest.raises(TypeError, match="components"):
        replace(target, components=(mp.Ez,))


@pytest.mark.parametrize("positions", (mp.Vector3(), (mp.Vector3(),)))
@pytest.mark.parametrize(
    "keyword, value",
    [("adjoint_source_size", mp.Vector3(0.1)), ("adjoint_source_amplitude", 1.0)],
)
def test_field_target_rejects_adjoint_source_options(positions, keyword, value):
    with pytest.raises(TypeError, match=keyword):
        tm.FieldTarget(positions, mp.Ez, **{keyword: value})


def test_field_region_target_normalizes_shape_and_spatial_weights():
    positions = [
        mp.Vector3(-0.2, 0.1),
        mp.Vector3(0.0, 0.1),
        mp.Vector3(0.2, 0.1),
        mp.Vector3(0.4, 0.1),
    ]

    target = tm.FieldTarget(
        positions=positions,
        component=mp.Ez,
        sample_shape=(2, 2),
    )

    assert target.positions == tuple(positions)
    assert target.sample_shape == (2, 2)
    assert target.spatial_weights == (1.0,) * len(positions)


def test_field_region_target_validates_positions_shape_and_weights():
    with np.testing.assert_raises_regex(ValueError, "must not be empty"):
        tm.FieldTarget([], mp.Ez)

    positions = [mp.Vector3(), mp.Vector3(0.1)]
    with np.testing.assert_raises_regex(ValueError, "sample_shape must match"):
        tm.FieldTarget(positions, mp.Ez, sample_shape=(3,))

    for geometry in (positions[0], positions, mp.Volume(size=mp.Vector3(0, 1))):
        with pytest.raises(TypeError, match="spatial_weights"):
            tm.FieldTarget(geometry, mp.Ez, spatial_weights=[1.0])

    with np.testing.assert_raises_regex(
        ValueError,
        "positions must have finite coordinates",
    ):
        tm.FieldTarget(
            [mp.Vector3(float("nan"), 0.0, 0.0)],
            mp.Ez,
        )


def test_flux_region_uses_seven_intervals_for_seven_grid_cells():
    simulation = tm.SimulationSpec(cell_size=mp.Vector3(1, 1), resolution=100)
    region = mp.FluxRegion(center=mp.Vector3(), size=mp.Vector3(0, 0.07))
    with pytest.raises(ValueError, match="quadrature"):
        tm.FluxTarget(region, spatial_weights=[1.0])
    target = tm.FluxTarget(region)
    surface = target._resolve_region(simulation)
    assert len(surface.positions) == 8
    assert sum(surface.spatial_weights) == pytest.approx(0.07)


def test_flux_target_normalizes_positions_normal_and_spatial_weights():
    positions = [mp.Vector3(0.1, -0.2), mp.Vector3(0.1, 0.2)]

    target = tm.FluxTarget(
        positions=positions,
        normal=mp.Vector3(-1.0, 0.0, 0.0),
        spatial_weights=[0.25, 0.75],
    )

    assert target.positions == tuple(positions)
    assert (target.normal.x, target.normal.y, target.normal.z) == (
        -1.0,
        0.0,
        0.0,
    )
    assert target.spatial_weights == (0.25, 0.75)
    assert tm.FluxTarget(
        positions,
        mp.Vector3(0.0, 1.0),
    ).spatial_weights == (1.0, 1.0)


def test_flux_target_validates_positions_normal_and_spatial_weights():
    with np.testing.assert_raises_regex(ValueError, "must not be empty"):
        tm.FluxTarget([], mp.Vector3(1.0))

    positions = [mp.Vector3(), mp.Vector3(0.1)]
    for invalid_normal in (
        mp.Vector3(),
        mp.Vector3(0.5),
        mp.Vector3(1.0, 1.0),
    ):
        with np.testing.assert_raises_regex(
            ValueError,
            "signed coordinate-axis unit vector",
        ):
            tm.FluxTarget(positions, invalid_normal)

    with np.testing.assert_raises_regex(
        ValueError,
        "spatial_weights must match",
    ):
        tm.FluxTarget(
            positions,
            mp.Vector3(0.0, 0.0, 1.0),
            spatial_weights=[1.0],
        )

    with np.testing.assert_raises_regex(
        ValueError,
        "finite, nonnegative",
    ):
        tm.FluxTarget(
            positions,
            mp.Vector3(0.0, 1.0),
            spatial_weights=[0.0, 0.0],
        )

    with np.testing.assert_raises_regex(
        TypeError,
        "spatial_weights must be real",
    ):
        tm.FluxTarget(
            positions,
            mp.Vector3(0.0, -1.0),
            spatial_weights=[1.0, 2.0j],
        )


def test_eigenmode_coefficient_target_normalizes_public_settings():
    positions = [mp.Vector3(0.2, -0.5), mp.Vector3(0.2, 0.5)]
    mode_region = mp.Volume(
        center=mp.Vector3(0.2, 0.0),
        size=mp.Vector3(0.0, 1.0),
    )

    target = tm.EigenmodeCoefficientTarget(
        positions=positions,
        normal=mp.Vector3(-1.0),
        mode_region=mode_region,
        frequency=np.float64(0.75),
        mode=np.int64(2),
        spatial_weights=[0.25, 0.75],
        eig_parity=np.int64(mp.ODD_Z),
        eig_resolution=np.float64(24.0),
        eig_tolerance=np.float64(1.0e-10),
    )

    assert target.positions == tuple(positions)
    assert (target.normal.x, target.normal.y, target.normal.z) == (
        -1.0,
        0.0,
        0.0,
    )
    assert target.mode_region is mode_region
    assert target.frequency == 0.75
    assert target.mode == 2
    assert target.spatial_weights == (0.25, 0.75)
    assert target.eig_parity == mp.ODD_Z
    assert target.eig_resolution == 24.0
    assert target.eig_tolerance == 1.0e-10
    assert "EigenmodeCoefficientTarget" in tm.__all__

    default_target = tm.EigenmodeCoefficientTarget(
        positions,
        mp.Vector3(1.0),
        mode_region,
        0.75,
    )
    assert default_target.mode == 1
    assert default_target.spatial_weights == (1.0, 1.0)
    assert default_target.eig_parity == mp.NO_PARITY
    assert default_target.eig_resolution == 0.0
    assert default_target.eig_tolerance == 1.0e-12


def test_eigenmode_coefficient_target_accepts_fixed_reference_fields():
    positions = [mp.Vector3(0.4, 0.0, -0.2), mp.Vector3(0.8, 0.0, -0.2)]
    reference_mode_fields = {
        mp.Er: [1.0 + 0.5j, 2.0 - 0.25j],
        mp.Hp: [0.75 - 0.1j, 1.5 + 0.2j],
    }

    target = tm.EigenmodeCoefficientTarget(
        positions=positions,
        normal=mp.Vector3(0.0, 0.0, 1.0),
        spatial_weights=[0.3, 0.7],
        reference_mode_fields=reference_mode_fields,
        reference_m=np.int64(1),
    )

    assert target.mode_region is None
    assert target.frequency is None
    assert target.reference_m == 1
    assert set(target.reference_mode_fields) == {mp.Er, mp.Hp}
    np.testing.assert_array_equal(
        target.reference_mode_fields[mp.Er],
        np.asarray(reference_mode_fields[mp.Er]),
    )


def test_eigenmode_coefficient_target_validates_fixed_reference_fields():
    positions = [mp.Vector3(0.4), mp.Vector3(0.8)]

    with pytest.raises(ValueError, match="mode_region and frequency or"):
        tm.EigenmodeCoefficientTarget(
            positions=positions,
            normal=mp.Vector3(0.0, 0.0, 1.0),
        )

    with pytest.raises(ValueError, match="match positions"):
        tm.EigenmodeCoefficientTarget(
            positions=positions,
            normal=mp.Vector3(0.0, 0.0, 1.0),
            reference_mode_fields={mp.Er: [1.0]},
            reference_m=0,
        )

    with pytest.raises(ValueError, match="finite"):
        tm.EigenmodeCoefficientTarget(
            positions=positions,
            normal=mp.Vector3(0.0, 0.0, 1.0),
            reference_mode_fields={mp.Er: [1.0, np.nan]},
            reference_m=0,
        )

    with pytest.raises(ValueError, match="reference_m must be an integer"):
        tm.EigenmodeCoefficientTarget(
            positions=positions,
            normal=mp.Vector3(0.0, 0.0, 1.0),
            reference_mode_fields={mp.Er: [1.0, 2.0]},
            reference_m=0.5,
        )


def test_eigenmode_coefficient_target_validates_surface_geometry():
    mode_region = mp.Volume(
        size=mp.Vector3(0.0, 1.0),
    )

    with np.testing.assert_raises_regex(ValueError, "must not be empty"):
        tm.EigenmodeCoefficientTarget(
            [],
            mp.Vector3(1.0),
            mode_region,
            1.0,
        )

    with np.testing.assert_raises_regex(
        ValueError,
        "signed coordinate-axis unit vector",
    ):
        tm.EigenmodeCoefficientTarget(
            [mp.Vector3()],
            mp.Vector3(1.0, 1.0),
            mode_region,
            1.0,
        )

    with np.testing.assert_raises_regex(TypeError, "must be a Meep Volume"):
        tm.EigenmodeCoefficientTarget(
            [mp.Vector3()],
            mp.Vector3(1.0),
            object(),
            1.0,
        )

    with np.testing.assert_raises_regex(
        ValueError,
        "zero size along normal",
    ):
        tm.EigenmodeCoefficientTarget(
            [mp.Vector3()],
            mp.Vector3(1.0),
            mp.Volume(size=mp.Vector3(0.2, 1.0)),
            1.0,
        )

    with np.testing.assert_raises_regex(
        ValueError,
        "positive tangential extent",
    ):
        tm.EigenmodeCoefficientTarget(
            [mp.Vector3()],
            mp.Vector3(1.0),
            mp.Volume(),
            1.0,
        )

    with np.testing.assert_raises_regex(
        ValueError,
        "positions must lie in mode_region",
    ):
        tm.EigenmodeCoefficientTarget(
            [mp.Vector3(0.0, 0.6)],
            mp.Vector3(1.0),
            mode_region,
            1.0,
        )


def test_eigenmode_coefficient_target_validates_mode_and_solver_settings():
    positions = [mp.Vector3(0.0, -0.5), mp.Vector3(0.0, 0.5)]
    mode_region = mp.Volume(size=mp.Vector3(0.0, 1.0))

    for invalid_frequency in (0.0, -1.0, float("nan")):
        with np.testing.assert_raises_regex(
            ValueError,
            "frequency must be finite and positive",
        ):
            tm.EigenmodeCoefficientTarget(
                positions,
                mp.Vector3(1.0),
                mode_region,
                invalid_frequency,
            )

    for invalid_mode in (True, 0, -1, 1.5):
        with np.testing.assert_raises_regex(
            ValueError,
            "mode must be a positive integer",
        ):
            tm.EigenmodeCoefficientTarget(
                positions,
                mp.Vector3(1.0),
                mode_region,
                1.0,
                mode=invalid_mode,
            )

    for name, value, message in (
        ("eig_parity", -1, "nonnegative integer"),
        ("eig_resolution", -1.0, "finite and nonnegative"),
        ("eig_tolerance", 0.0, "finite and positive"),
    ):
        with np.testing.assert_raises_regex(ValueError, message):
            tm.EigenmodeCoefficientTarget(
                positions,
                mp.Vector3(1.0),
                mode_region,
                1.0,
                **{name: value},
            )

    with np.testing.assert_raises_regex(
        ValueError,
        "spatial_weights must match",
    ):
        tm.EigenmodeCoefficientTarget(
            positions,
            mp.Vector3(1.0),
            mode_region,
            1.0,
            spatial_weights=[1.0],
        )

    with np.testing.assert_raises_regex(
        ValueError,
        "finite, nonnegative",
    ):
        tm.EigenmodeCoefficientTarget(
            positions,
            mp.Vector3(1.0),
            mode_region,
            1.0,
            spatial_weights=[0.0, 0.0],
        )


if __name__ == "__main__":
    test_simulation_spec_uses_default_or_override_sources()
    test_cylindrical_simulation_spec_uses_stored_or_overridden_integer_m()
    test_simulation_spec_rejects_noninteger_or_cartesian_nonzero_m()
    test_tda_objective_accepts_bundled_design_simulation_and_target()
    test_field_region_target_normalizes_shape_and_spatial_weights()
    test_field_region_target_validates_positions_shape_and_weights()
    test_flux_target_normalizes_positions_normal_and_spatial_weights()
    test_flux_target_validates_positions_normal_and_spatial_weights()
    test_eigenmode_coefficient_target_normalizes_public_settings()
    test_eigenmode_coefficient_target_validates_surface_geometry()
    test_eigenmode_coefficient_target_validates_mode_and_solver_settings()
