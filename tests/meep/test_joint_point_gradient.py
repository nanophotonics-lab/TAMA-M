import warnings

import autograd.numpy as npa
import meep as mp
import numpy as np
import pytest

import tama_m as tm


@pytest.mark.mpi2
def test_single_point_evaluates_custom_objective_once_per_call():
    from test_mixed_near2far import _problem

    _, _, common = _problem()
    target = tm.FieldTarget(mp.Vector3(0.7, 0.05), mp.Ez)
    calls = []

    def intensity(field, dt):
        calls.append(dt)
        return dt * npa.sum(npa.abs(field) ** 2)

    problem = tm.TDAObjective(target=target, objective=intensity, **common)
    rho = np.linspace(0.3, 0.7, 9)
    value, gradient = problem.fom_and_grad(rho)
    assert len(calls) == 1
    assert problem.fom(rho) == pytest.approx(value)
    assert len(calls) == 2
    manual = tm.TDAObjective(
        target=target,
        objective=intensity,
        adjoint_signal_fn=lambda field, dt: 2 * np.conj(field),
        **common,
    )
    manual_value, manual_gradient = manual.fom_and_grad(rho)
    assert len(calls) == 3
    assert manual_value == pytest.approx(value)
    np.testing.assert_allclose(gradient, manual_gradient, rtol=1e-12, atol=1e-13)


@pytest.mark.mpi2
@pytest.mark.parametrize("broadband", [False, True], ids=["tda", "broadband"])
def test_custom_complex_scalar_uses_real_part_for_value_and_gradient(broadband):
    from test_mixed_near2far import _problem

    _, _, common = _problem()
    target = tm.FieldTarget(mp.Vector3(0.7, 0.05), mp.Ez)
    imaginary_gain = None

    def quadrature(field, dt):
        phase = npa.exp(-2j * npa.pi * 0.7 * dt * npa.arange(field.size))
        amplitude = dt * npa.sum(phase * npa.ravel(field))
        value = npa.imag(amplitude)
        if imaginary_gain is None:
            return value
        return value + 1j * imaginary_gain * npa.abs(amplitude) ** 2

    if broadband:
        problem = tm.BroadbandTDAObjective(
            targets=target,
            wavelength_bands=[(1.1, 2.0)],
            kernel_length=7,
            objective=lambda bands, dt: quadrature(bands[0], dt),
            **common,
        )
    else:
        problem = tm.TDAObjective(target=target, objective=quadrature, **common)
    rho = np.linspace(0.3, 0.7, 9)
    direction = np.ones_like(rho) / np.sqrt(rho.size)
    step = 1e-4

    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings("always", message=".*imaginary.*")
        expected = problem.fom(rho)
        hi = problem.fom(rho + step * direction)
        lo = problem.fom(rho - step * direction)
        imaginary_gain = 0
        assert problem.fom(rho) == pytest.approx(expected)
        assert not any("imaginary" in str(w.message).lower() for w in caught)

        imaginary_gain = 3
        assert problem.fom(rho) == pytest.approx(expected)
        value, gradient = problem.fom_and_grad(rho)
        notices = [w for w in caught if "imaginary" in str(w.message).lower()]
        assert len(notices) == int(mp.am_master()), [str(w.message) for w in notices]
        if notices:
            assert "real" in str(notices[0].message).lower()

    fd = (hi - lo) / (2 * step)
    assert abs(fd) > 1e-8
    assert value == pytest.approx(expected)
    assert gradient @ direction == pytest.approx(fd, rel=1e-5)


@pytest.fixture
def point_problem():
    shape = (4, 4, 3)
    rng = np.random.RandomState(384)
    rho = 0.35 + 0.30 * rng.rand(np.prod(shape))
    direction = rng.uniform(-1.0, 1.0, size=rho.size)
    direction /= np.linalg.norm(direction)

    dielectric = mp.Medium(epsilon=3.24)
    center, size = mp.Vector3(0.03, 0.06, 0), mp.Vector3(0.8, 0.8, 0.5)
    grid = mp.MaterialGrid(
        mp.Vector3(*shape), mp.air, dielectric, weights=rho.reshape(shape)
    )
    design = mp.Block(center=center, size=size, material=grid)
    simulation = tm.SimulationSpec(
        resolution=8,
        cell_size=mp.Vector3(3, 3, 3),
        boundary_layers=[mp.PML(0.5)],
        geometry=[design],
        sources=[
            mp.Source(
                mp.GaussianSource(0.72, fwidth=0.46, cutoff=4),
                component=mp.Ex,
                center=mp.Vector3(-0.1, 0.05, -0.7),
            )
        ],
    )

    detector = mp.Vector3(0.31, 0.19, 0.62)

    def make_problem(objective_class=tm.TDAObjective, *, plain_factory=False, **kwargs):
        if plain_factory:
            kwargs["sim_factory"] = lambda sources=None: simulation.make(sources)
            kwargs["resolution"] = simulation.resolution
        else:
            kwargs["simulation"] = simulation
        return objective_class(
            design=design,
            t_final=20,
            chunk_balancer=None,
            **kwargs,
        )

    return make_problem, detector, rho, direction


def test_joint_broadband_objective_matches_direct_fd(point_problem):
    make, pos, rho, direction = point_problem
    targets = [
        tm.FieldTarget(pos, component=(mp.Ex, mp.Ey)),
        tm.FieldTarget(pos, mp.Ex),
    ]

    def coherent_power(bands, dt):
        (ex, ey), other_band = bands
        return dt * npa.sum(npa.abs(ex + ey - 0.25 * other_band) ** 2)

    problem = make(
        tm.BroadbandTDAObjective,
        targets=targets,
        objective=coherent_power,
        wavelength_bands=[(1.1, 1.5), (1.55, 2.0)],
        kernel_length=7,
    )
    value, gradient = problem.fom_and_grad(rho)
    h = 3e-4
    fd = (problem.fom(rho + h * direction) - problem.fom(rho - h * direction)) / (2 * h)
    assert value == pytest.approx(problem.fom(rho), rel=1e-12)
    assert abs(fd) > 1e-6
    assert gradient @ direction == pytest.approx(fd, rel=1e-6)


def test_joint_smoothmin_preserves_filter_gains_and_design_gradient(point_problem):
    make, pos, rho, _ = point_problem
    params = dict(
        targets=[tm.FieldTarget(pos, mp.Ex), tm.FieldTarget(pos, mp.Ey)],
        wavelength_bands=[(1.1, 1.5), (1.55, 2.0)],
        kernel_length=7,
    )

    def smoothmin(scores):
        return -0.2 * npa.log(npa.mean(npa.exp(-scores / 0.2)))

    def objective(bands, dt):
        scores = npa.stack(
            [
                0.5 * dt * npa.sum(npa.abs(gain * band) ** 2)
                for gain, band in zip((0.7, 1.2), bands)
            ]
        )
        return smoothmin(scores)

    separate = [
        make(
            tm.BroadbandTDAObjective,
            targets=t,
            wavelength_bands=[band],
            kernel_length=7,
        ).fom_and_grad(rho)
        for t, band in zip(params["targets"], params["wavelength_bands"])
    ]
    gains_squared = np.array([0.7, 1.2]) ** 2
    scores = gains_squared * [v for v, _ in separate]
    adjoint_weights = np.exp(-scores / 0.2)
    adjoint_weights /= adjoint_weights.sum()
    expected = smoothmin(scores)
    expected_gradient = (adjoint_weights * gains_squared) @ np.stack(
        [g for _, g in separate]
    )
    joint = make(tm.BroadbandTDAObjective, **params, objective=objective)
    value, gradient = joint.fom_and_grad(rho)
    assert value == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("layout", ["point", "point_factory", "region_and_flux"])
def test_3d_separate_e_h_bands_match_fd(point_problem, layout):
    make, detector, rho, direction = point_problem
    second = detector + mp.Vector3(0.015, -0.015)
    targets = [tm.FieldTarget(detector, mp.Ex)]
    bands = [(1.10, 1.39), (1.39, 2.0)]
    if layout == "region_and_flux":
        targets.extend(
            [
                tm.FieldTarget([second, detector], mp.Hy),
                tm.FluxTarget([detector], normal=mp.Vector3(0, 0, 1)),
            ]
        )
        bands.append((1.2, 1.8))
    else:
        targets.append(tm.FieldTarget(second, mp.Hy))

    problem = make(
        tm.BroadbandTDAObjective,
        plain_factory=(layout == "point_factory"),
        targets=targets,
        wavelength_bands=bands,
        kernel_length=7,
    )
    _, gradient = problem.fom_and_grad(rho)
    h = 3e-4
    fd = (problem.fom(rho + h * direction) - problem.fom(rho - h * direction)) / (2 * h)
    assert abs(fd) > 1e-6
    assert gradient @ direction == pytest.approx(fd, rel=1e-6, abs=0)


@pytest.mark.parametrize("components", [(mp.Ex, mp.Ey), (mp.Hx, mp.Hy)])
def test_3d_polarization_contrast_matches_directional_fd(point_problem, components):
    make_problem, detector, rho, direction = point_problem

    def polarization_contrast(ex, ey, dt):
        return 0.5 * dt * npa.sum(npa.abs(ex + ey) ** 2 - npa.abs(ex - ey) ** 2)

    target = tm.FieldTarget(positions=detector, component=components)
    problem = make_problem(target=target, objective=polarization_contrast)
    value, gradient = problem.fom_and_grad(rho)
    h = 3e-4
    fd = (problem.fom(rho + h * direction) - problem.fom(rho - h * direction)) / (2 * h)

    # This detector favors -45 degrees. Independent squared-field sums are positive.
    assert value < 0
    assert abs(fd) > 1e-6
    assert gradient @ direction == pytest.approx(fd, rel=1e-6, abs=0)

    def polarization_covectors(ex, ey, dt):
        return 2 * np.conj(ey), 2 * np.conj(ex)

    manual = make_problem(
        target=target,
        objective=polarization_contrast,
        adjoint_signal_fn=polarization_covectors,
    )
    manual_value, manual_gradient = manual.fom_and_grad(rho)
    assert manual_value == pytest.approx(value)
    np.testing.assert_allclose(manual_gradient, gradient, rtol=1e-10, atol=1e-12)


def test_3d_component_order_and_default_objective(point_problem):
    make_problem, detector, rho, _ = point_problem
    single_values = []
    single_gradients = []
    for component in (mp.Ey, mp.Ex):
        objective = make_problem(target=tm.FieldTarget(detector, component))
        value, gradient = objective.fom_and_grad(rho)
        single_values.append(value)
        single_gradients.append(gradient)

    target = tm.FieldTarget(positions=detector, component=(mp.Ey, mp.Ex))
    value, gradient = make_problem(target=target).fom_and_grad(rho)
    assert value == pytest.approx(sum(single_values), rel=1e-10)
    np.testing.assert_allclose(
        gradient, np.sum(single_gradients, axis=0), rtol=1e-9, atol=1e-12
    )

    def first_only(ey, ex, dt):
        return 0.5 * dt * npa.sum(npa.abs(ey) ** 2)

    first = make_problem(target=target, objective=first_only)
    first_value, first_gradient = first.fom_and_grad(rho)
    assert single_values[0] != pytest.approx(single_values[1])
    assert first_value == pytest.approx(single_values[0], rel=1e-10)
    np.testing.assert_allclose(
        first_gradient, single_gradients[0], rtol=1e-9, atol=1e-12
    )


def test_3d_mixed_point_fd_and_time_alignment(point_problem):
    make_problem, detector, rho, direction = point_problem
    raw = []

    def record_single(field, dt):
        raw.append(np.array(field, copy=True))
        return dt

    for comp in (mp.Ex, mp.Hy):
        scalar = make_problem(
            target=tm.FieldTarget(detector, comp), objective=record_single
        )
        dt = scalar.fom(rho)
    expected_ex = raw[0][:-1]
    expected_hy = 0.5 * (raw[1][:-1] + raw[1][1:])

    def cross_term(ex, hy, dt):
        return dt * npa.sum(npa.real(npa.conj(ex) * hy))

    def manual_covectors(ex, hy, dt):
        np.testing.assert_allclose(ex, expected_ex)
        np.testing.assert_allclose(hy, expected_hy)
        return np.conj(hy), np.conj(ex)

    target = tm.FieldTarget(detector, component=(mp.Ex, mp.Hy))
    objective = make_problem(target=target, objective=cross_term)
    value, gradient = objective.fom_and_grad(rho)
    assert value == pytest.approx(cross_term(expected_ex, expected_hy, dt))
    h = 3e-4
    fd = (objective.fom(rho + h * direction) - objective.fom(rho - h * direction)) / (
        2 * h
    )
    assert abs(fd) > 1e-6
    assert gradient @ direction == pytest.approx(fd, rel=1e-6, abs=0)

    manual = make_problem(
        target=target, objective=cross_term, adjoint_signal_fn=manual_covectors
    )
    manual_value, manual_gradient = manual.fom_and_grad(rho)
    assert manual_value == pytest.approx(value)
    np.testing.assert_allclose(manual_gradient, gradient, rtol=1e-9, atol=1e-12)

    expected_energy = (
        0.5 * dt * np.sum(np.abs(expected_ex) ** 2 + np.abs(expected_hy) ** 2)
    )
    assert make_problem(target=target).fom(rho) == pytest.approx(expected_energy)


def test_complex_point_histories_preserve_bilinear_covector(point_problem):
    make_problem, detector, _, _ = point_problem
    rng = np.random.default_rng(273)
    data = rng.normal(size=(11, 2)) + 1j * rng.normal(size=(11, 2))
    dt = 0.08

    def phase_sensitive(ex, ey, dt):
        return 0.5 * dt * npa.sum(npa.abs(ex + 1j * ey) ** 2)

    obj = make_problem(
        target=tm.FieldTarget(detector, component=(mp.Ex, mp.Ey)),
        objective=phase_sensitive,
    )
    value, q = obj._fom_value_and_adjoint_signal(data, dt)
    assert value == pytest.approx(phase_sensitive(*data.T, dt))
    for i in range(2):
        delta = np.zeros_like(data)
        delta[:, i] = rng.normal(size=11) + 1j * rng.normal(size=11)
        h = 1e-6
        plus = phase_sensitive(*(data + h * delta).T, dt)
        minus = phase_sensitive(*(data - h * delta).T, dt)
        assert dt * np.real(np.sum(q * delta)) == pytest.approx(
            (plus - minus) / (2 * h), rel=1e-7, abs=1e-9
        )


def test_3d_broadband_mixed_components_match_one_tap_tda(point_problem):
    make_problem, detector, rho, _ = point_problem
    target = tm.FieldTarget(detector, component=(mp.Hy, mp.Ex))

    def cross_term(hy, ex, dt):
        return dt * npa.sum(npa.real(npa.conj(ex) * hy))

    value, gradient = make_problem(target=target, objective=cross_term).fom_and_grad(
        rho
    )
    broadband = make_problem(
        tm.BroadbandTDAObjective,
        targets=[target],
        wavelength_bands=[(1.15, 1.64)],
        kernel_length=1,
        objective=lambda bands, dt: cross_term(*bands[0], dt),
    )
    band_value, band_gradient = broadband.fom_and_grad(rho)
    assert band_value == pytest.approx(value, rel=1e-10)
    np.testing.assert_allclose(band_gradient, gradient, rtol=1e-9, atol=1e-12)


def test_3d_broadband_vector_and_scalar_fd(point_problem):
    make_problem, detector, rho, direction = point_problem
    raw = []

    def record(field, dt):
        raw.append(np.array(field, copy=True))
        return dt

    for component in (mp.Ey, mp.Ex):
        single = make_problem(
            target=tm.FieldTarget(detector, component), objective=record
        )
        dt = single.fom(rho)

    def plus45(ey, ex, dt):
        return 0.5 * dt * npa.sum(npa.abs(ex + ey) ** 2)

    def x_energy(ex, dt):
        return 0.5 * dt * npa.sum(npa.abs(ex) ** 2)

    # The same Ex samples enter both bands, each through a different FIR.
    targets = [
        tm.FieldTarget(detector, component=(mp.Ey, mp.Ex)),
        tm.FieldTarget(detector, mp.Ex),
    ]
    objective = make_problem(
        tm.BroadbandTDAObjective,
        targets=targets,
        wavelength_bands=[(1.10, 1.50), (1.55, 2.00)],
        kernel_length=7,
        objective=lambda bands, dt: 0.7**2 * plus45(*bands[0], dt)
        - 0.1 * 1.2**2 * x_energy(bands[1], dt),
    )
    value, gradient = objective.fom_and_grad(rho)
    k1, k2 = (gain * kernel for gain, kernel in zip((0.7, 1.2), objective.kernels))
    filtered_y, filtered_x = (dt * np.convolve(field, k1) for field in raw)
    x_second_band = dt * np.convolve(raw[1], k2)
    plus = plus45(filtered_y, filtered_x, dt)
    minus = plus45(filtered_y, -filtered_x, dt)
    x_only = x_energy(x_second_band, dt)
    assert plus != pytest.approx(minus)
    assert value == pytest.approx(plus - 0.1 * x_only)
    h = 3e-4
    fd = (objective.fom(rho + h * direction) - objective.fom(rho - h * direction)) / (
        2 * h
    )
    assert abs(fd) > 1e-6
    assert gradient @ direction == pytest.approx(fd, rel=1e-6, abs=0)


@pytest.mark.parametrize("broadband", [False, True], ids=["raw", "filtered"])
def test_3d_mixed_field_region_matches_weighted_reference_and_fd(
    point_problem, broadband
):
    make_problem, detector, rho, direction = point_problem
    positions = [detector, mp.Vector3(-0.22, 0.14, 0.64)]
    weights = np.array([0.4, 2.3])
    raw, dt = _record_region_components(make_problem, positions, (mp.Hy, mp.Ex), rho)
    target = tm.FieldTarget(
        positions=positions,
        component=(mp.Hy, mp.Ex),
    )

    def cross_positions(hy, ex, dt):
        assert hy.shape == ex.shape and hy.shape[1:] == (2,)
        return dt * npa.sum(npa.real(npa.conj(ex[:, 1]) * hy[:, 0]))

    def cross_covectors(hy, ex, dt):
        d_hy, d_ex = np.zeros_like(hy), np.zeros_like(ex)
        d_hy[:, 0] = np.conj(ex[:, 1])
        d_ex[:, 1] = np.conj(hy[:, 0])
        return d_hy, d_ex

    if broadband:
        cls = tm.BroadbandTDAObjective
        kwargs = dict(
            targets=[target],
            wavelength_bands=[(1.15, 1.64)],
            kernel_length=7,
        )
    else:
        cls = tm.TDAObjective
        kwargs = dict(target=target)
    callback = (
        {"objective": lambda bands, dt: cross_positions(*bands[0], dt)}
        if broadband
        else {"objective": cross_positions}
    )
    custom = make_problem(cls, **callback, **kwargs)
    value, gradient = custom.fom_and_grad(rho)
    if not broadband:
        manual = make_problem(
            cls, objective=cross_positions, adjoint_signal_fn=cross_covectors, **kwargs
        )
        manual_value, manual_gradient = manual.fom_and_grad(rho)
        assert manual_value == pytest.approx(value)
        np.testing.assert_allclose(manual_gradient, gradient, rtol=1e-9, atol=1e-12)
    if broadband:
        kernel = custom.kernels[0]
        raw = {
            component: dt
            * np.column_stack([np.convolve(trace, kernel) for trace in history.T])
            for component, history in raw.items()
        }
    hy = 0.5 * (raw[mp.Hy][:-1] + raw[mp.Hy][1:])
    ex = raw[mp.Ex][:-1]
    assert value == pytest.approx(cross_positions(hy, ex, dt), rel=1e-10)
    expected = 0.5 * dt * np.sum(weights * (np.abs(hy) ** 2 + np.abs(ex) ** 2))

    def weighted_energy(hy, ex, dt):
        return 0.5 * dt * npa.sum(weights * (npa.abs(hy) ** 2 + npa.abs(ex) ** 2))

    objective = (
        (lambda bands, dt: weighted_energy(*bands[0], dt))
        if broadband
        else weighted_energy
    )
    assert make_problem(cls, objective=objective, **kwargs).fom(rho) == pytest.approx(
        expected, rel=1e-10
    )

    h = 3e-4
    fd = (custom.fom(rho + h * direction) - custom.fom(rho - h * direction)) / (2 * h)
    assert abs(fd) > 1e-6
    assert gradient @ direction == pytest.approx(fd, rel=1e-6, abs=0)


def _record_region_components(make_problem, positions, components, rho):
    histories = {}
    for component in components:

        def record(field, dt):
            histories[component] = np.array(field, copy=True)
            return dt

        target = tm.FieldTarget(positions, component)
        dt = make_problem(target=target, objective=record).fom(rho)
    return histories, dt


@pytest.mark.parametrize("kind", ["flux", "electric-mode", "magnetic-mode"])
@pytest.mark.parametrize("broadband", [False, True], ids=["tda", "broadband"])
def test_selected_surface_observable_matches_native_fields_and_fd(
    point_problem, broadband, kind
):
    make_problem, detector, rho, direction = point_problem
    positions = [detector, mp.Vector3(-0.22, 0.14, detector.z)]
    weights = np.array([0.4, 2.3])
    history, dt = _record_region_components(
        make_problem, positions, (mp.Ex, mp.Hy), rho
    )
    if kind == "flux":
        # Outward normal -z gives the Ex*Hy contribution a negative sign.
        target = tm.FluxTarget(
            positions,
            mp.Vector3(z=-1),
            weights,
            component=(mp.Hy, mp.Ex),
        )
    else:
        # Both tangential pairs contribute to the fixed reference-mode power.
        mode = {
            mp.Ex: np.array([1.0, 0.6]),
            mp.Hy: np.array([1.4, 0.7]),
            mp.Ey: np.array([0.8, 0.5]),
            mp.Hx: np.array([-1.1, -0.8]),
        }
        component = mp.Ex if kind == "electric-mode" else mp.Hy
        target = tm.EigenmodeCoefficientTarget(
            positions,
            mp.Vector3(z=1),
            spatial_weights=weights,
            reference_mode_fields=mode,
            component=(component,),
        )
    if broadband:
        problem = make_problem(
            tm.BroadbandTDAObjective,
            targets=[target],
            wavelength_bands=[(1.15, 1.64)],
            kernel_length=7,
            target_history_block_size=(
                1 if kind == "flux" and mp.count_processors() > 1 else None
            ),
        )
    else:
        problem = make_problem(target=target)
    value, gradient = problem.fom_and_grad(rho)
    if broadband and kind == "flux" and mp.count_processors() > 1:
        assert problem.last_target_history_mode == "distributed"
    if broadband:
        kernel = problem.kernels[0]
        history = {
            component: dt
            * np.column_stack([np.convolve(trace, kernel) for trace in field.T])
            for component, field in history.items()
        }
    ex = history[mp.Ex][:-1]
    hy = 0.5 * (history[mp.Hy][:-1] + history[mp.Hy][1:])
    if kind == "flux":
        expected = -dt * np.sum(weights * np.real(np.conj(ex) * hy))
    else:
        power = np.sum(
            weights * (mode[mp.Ex] * mode[mp.Hy] - mode[mp.Ey] * mode[mp.Hx])
        )
        field, profile = (
            (ex, mode[mp.Hy]) if kind == "electric-mode" else (hy, mode[mp.Ex])
        )
        amplitude = (field @ (weights * profile)) / (2 * np.sqrt(power))
        expected = dt * np.sum(np.abs(amplitude) ** 2)
    assert value == pytest.approx(expected, rel=1e-9)
    h = 3e-4
    fd = (problem.fom(rho + h * direction) - problem.fom(rho - h * direction)) / (2 * h)
    assert abs(fd) > 1e-7
    assert gradient @ direction == pytest.approx(fd, rel=1e-6, abs=0)


@pytest.mark.parametrize("broadband", (False, True), ids=("tda", "broadband"))
def test_one_flux_component_selects_its_complete_signed_term(point_problem, broadband):
    make_problem, detector, rho, _ = point_problem

    def evaluate(component):
        target = tm.FluxTarget([detector], mp.Vector3(z=-1), component=component)
        if broadband:
            problem = make_problem(
                tm.BroadbandTDAObjective,
                targets=target,
                wavelength_bands=[(1.15, 1.64)],
                kernel_length=7,
            )
        else:
            problem = make_problem(target=target)
        return problem.fom_and_grad(rho)

    value, gradient = evaluate((mp.Ex, mp.Hy))
    assert abs(value) > 1e-8 and np.linalg.norm(gradient) > 1e-8
    for component in (mp.Ex, (mp.Hy,)):
        actual, actual_gradient = evaluate(component)
        np.testing.assert_allclose(actual, value, rtol=1e-12)
        np.testing.assert_allclose(actual_gradient, gradient, rtol=1e-12, atol=1e-13)
