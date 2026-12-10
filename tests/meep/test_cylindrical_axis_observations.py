import autograd.numpy as anp
from autograd.tracer import getval
import meep as mp
import numpy as np
import pytest

import tama_m as tm
from test_cylindrical_finite_difference import (
    _directional_derivatives,
    _make_cylindrical_problem,
)


@pytest.mark.parametrize("objective_kind", ["tda", "multi"])
@pytest.mark.parametrize("m, component", [(0, None), (0, mp.Er), (1, mp.Ez)])
def test_cylindrical_disk_directional_gradient(objective_kind, m, component):
    center = mp.Vector3(0.5, 0, 0.8)
    size = mp.Vector3(1)
    if component is None:
        target = tm.FluxTarget(mp.FluxRegion(center=center, size=size, direction=mp.Z))
    else:
        target = tm.FieldTarget(mp.Volume(center=center, size=size), component)
    problem = _make_cylindrical_problem(
        m=m, objective_kind=objective_kind, target_override=target
    )
    adjoint, fd, _ = _directional_derivatives(problem)
    assert fd != 0
    assert adjoint == pytest.approx(fd, rel=2e-4)


@pytest.mark.parametrize("objective_kind", ["tda", "multi"])
def test_axis_zero_keeps_callback_column(objective_kind):
    region = mp.Volume(center=mp.Vector3(0.5, 0, 0.8), size=mp.Vector3(1))

    def objective(observation, dt):
        history = observation if objective_kind == "tda" else observation[0]
        assert history.shape[1:] == (11,)
        assert np.all(getval(history)[:, 0] == 0)
        return dt * anp.sum(anp.abs(history) ** 2 + anp.real(history))

    problem = _make_cylindrical_problem(
        m=-1,
        objective_kind=objective_kind,
        target_override=tm.FieldTarget(region, mp.Ez),
        objective=objective,
    )
    adjoint, fd, _ = _directional_derivatives(problem)
    assert fd != 0
    assert adjoint == pytest.approx(fd, rel=2e-4)
