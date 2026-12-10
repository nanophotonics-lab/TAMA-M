import numpy as np
import pytest

import tama_m as tm
from test_mixed_near2far import _problem


@pytest.mark.parametrize("path", ["field", "flux", "spectral", "broadband", "mixed"])
def test_fixed_geometry_forward_matches_explicit_update(path):
    field, far, setup = _problem("flux" if path == "flux" else "field")
    del setup["design"]
    if path in ("broadband", "mixed"):
        constructor = tm.BroadbandTDAObjective
        setup.update(
            targets=(far, field) if path == "mixed" else field,
            wavelength_bands=(None, (1.1, 2.0)) if path == "mixed" else ((1.1, 2.0),),
            kernel_length=31,
        )
    else:
        constructor = tm.TDAObjective
        setup["target"] = far if path == "spectral" else field
    updates = []
    reference = constructor(**setup, update_design=updates.append)
    x = np.empty(0)
    expected = reference.fom(x)
    assert len(updates) == 1 and updates[0] is x
    fixed = constructor(**setup)
    assert expected > 0
    assert fixed.fom() == pytest.approx(expected, rel=1e-12, abs=0)
    with pytest.raises(ValueError, match="design"):
        fixed.fom_and_grad(x)
    with pytest.raises(ValueError, match="design vector"):
        fixed.fom([0.5])
