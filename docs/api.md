# Python API

```python
import tama_m as tm
```

TAMA-M's pip distribution is named `tama-m`, and its Python import namespace is
`tama_m`. Importing the package loads a lightweight interface.
Accessing exports such as `tm.TDAObjective` and `tm.DesignGrid` loads
their Meep modules. Direct module imports are also available:

```python
from tama_m.tda_objective import TDAObjective
from tama_m.specs import DesignGrid, SimulationSpec
```

## Evaluation contract

```python
value, gradient = objective.evaluate(x, need_gradient=True)
value, no_gradient = objective.evaluate(x, need_gradient=False)
value = objective.fom(x)
value, gradient = objective.fom_and_grad(x)
value, gradient = objective(x)
```

The input is a flat real floating design vector. Outputs are a Python float and
flat NumPy gradient, or `None` for a forward-only evaluation. Scene definitions,
coordinates and units follow Meep conventions. See the
[design-gradient guide](design-gradients.md), [target guide](targets.md),
[single-target objective](tda-objective.md), and
[multiple-target objective](multi-tda-objective.md).

## Package layout

The numerical modules are under `tama_m`, including `tama_m.tda_objective`,
`tama_m.multi_tda_objective`, and `tama_m.specs`.
The `tama-m-native` distribution provides the compiled sampler under
`tama_m_native`. Build it from `native/meep` after installing the core package.
See [installation](installation.md).
