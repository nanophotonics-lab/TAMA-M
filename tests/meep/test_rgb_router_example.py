from autograd import value_and_grad
import numpy as np


def test_rgb_routing_objective_uses_all_nine_incident_normalized_traces():
    import _rgb_router as example

    incident = np.array([2.0, 4.0, 5.0])
    flux = np.array(
        [
            [1.0, 0.2, 0.1],
            [0.4, 2.0, 0.2],
            [0.5, 0.25, 2.5],
        ]
    )
    dt = 0.125
    power = np.repeat((flux.ravel() / (2 * dt))[:, None], 2, axis=1)
    info = {}
    objective = example.make_routing_objective(incident, info)
    value, derivatives = value_and_grad(objective)(power, dt)
    efficiency = flux / incident[:, np.newaxis]
    desired = np.diag(efficiency)
    off_diagonal = efficiency.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    crosstalk_penalty = np.sum(off_diagonal**2, axis=1)
    expected = np.mean(desired - example.CROSSTALK_PENALTY * crosstalk_penalty)

    assert value == expected
    assert derivatives.shape == power.shape
    np.testing.assert_allclose(info["efficiency_matrix"], efficiency)
    np.testing.assert_allclose(info["desired_efficiency"], desired)
    np.testing.assert_allclose(
        info["off_diagonal_efficiency"],
        off_diagonal,
    )
    np.testing.assert_allclose(
        info["crosstalk_penalty"],
        crosstalk_penalty,
    )

    step = 1e-7
    for index in np.ndindex(power.shape):
        direction = np.zeros_like(power)
        direction[index] = 1.0
        plus = objective(power + step * direction, dt)
        minus = objective(power - step * direction, dt)
        np.testing.assert_allclose(
            derivatives[index],
            (plus - minus) / (2.0 * step),
            rtol=5e-8,
            atol=5e-10,
        )


def test_rgb_router_builds_three_reference_bands_and_nine_device_terms():
    import _rgb_router as example

    reference, _ = example.make_reference_objective()
    device, _, _ = example.make_device_objective(np.ones(3))

    assert len(reference.wavelength_bands) == 3
    assert len(device.wavelength_bands) == 9
