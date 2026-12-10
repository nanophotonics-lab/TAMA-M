# BroadbandTDAObjective

`BroadbandTDAObjective` records one forward simulation. It filters the temporal observations into wavelength bands and computes their combined gradient with one adjoint simulation.

## Two-band point objective

Run the repository example from its root to compare the scalar objective and all 64 material-weight derivatives with the reference output.

```bash
python examples/broadband_point.py --check
```

The following block uses the `simulation`, `design`, and `rho` from the [single-target scene](tda-objective.md#simulation-and-design).
Both bands observe the electric z component at the same point. The default objective sums their time-integrated field intensities.

```python
point = tm.FieldTarget(mp.Vector3(1, 0), mp.Ez)
bands = ((1.10, 1.35), (1.35, 1.65))
problem = tm.BroadbandTDAObjective(
    design=design,
    simulation=simulation,
    targets=point,
    wavelength_bands=bands,
    t_final=50,
    max_frequency=1.2,
)
value, gradient = problem.fom_and_grad(rho)
```

## Joint objective

Pass `objective(observations, dt)` to calculate one scalar from all observations.
TAMA-M passes **filtered field histories** for field targets. This example gives the first band's intensity twice the weight of the second band's intensity.

```python
import autograd.numpy as npa


def weighted_intensity(observations, dt):
    first, second = observations
    first_energy = 0.5 * dt * npa.sum(npa.abs(first) ** 2)
    second_energy = 0.5 * dt * npa.sum(npa.abs(second) ** 2)
    return 2 * first_energy + second_energy


weighted = tm.BroadbandTDAObjective(
    design=design,
    simulation=simulation,
    targets=point,
    wavelength_bands=bands,
    t_final=50,
    max_frequency=1.2,
    objective=weighted_intensity,
)
weighted_value, weighted_gradient = weighted.fom_and_grad(rho)
```

Use `autograd.numpy` for differentiable operations. The callback can couple observations from different bands or ports.
A field target with multiple components contributes a tuple of arrays in component order.
Flux and mode targets contribute signed-power and complex coefficient histories, respectively.
Their spatial quadrature is already included. For custom regional field integrals, `problem.target_spatial_weights[i]` holds the resolved spatial weights.

## Match targets to bands

| `targets` | Assignment |
| --- | --- |
| One temporal target | Use it for every band. |
| Flat sequence of targets | Assign one target per band in input order. |
| One nested group, such as `((left, right),)` | Observe both ports in every band. |
| One group per band, such as `((left, right), (center,))` | Observe each band's ports in the supplied order. |

Here `left`, `right`, and `center` stand for target objects.
The joint callback receives a flat tuple in band order, then target order within each group.

For discrete-frequency far fields, use a flat sequence of `Near2FarTarget` objects and omit `wavelength_bands` and FIR settings.
For a mixed flat sequence, supply one wavelength entry for each target. Use `None` for each far-field target.
For example, `targets=(far, point)` takes `wavelength_bands=(None, (1.1, 1.65))`.
The callback receives the far-field array followed by the filtered point history. Choose normalization appropriate to each physical quantity. See [target shapes and units](targets.md).

## Temporal filters and design sampling

- Enter each band as a positive wavelength interval `(lambda_min, lambda_max)` in Meep length units. The corresponding frequency interval is `(1/lambda_max, 1/lambda_min)`.
- The default FIR length is `kernel_length=2001`. The default `filter_bank="auto"` chooses power-complementary filters for at least two contiguous distinct bands with default window settings and an odd length greater than one. Other configurations use independent windowed-sinc filters.
- To configure independent filters, use `filter_bank="independent"` with `kernel_window` and optional `kernel_window_params`. For ordered contiguous bands, `filter_bank="power_complementary"` accepts a crossover width `transition_width` in frequency units.
- For `N` recorded samples and a length-`K` filter, full convolution gives `N + K - 1` samples. Flux, mode, and mixed E/H targets center H onto the E time grid and give `N + K - 2` samples. The filter tail adds no FDTD steps. Set `t_final` long enough to capture the physical response.
- `max_frequency` bounds significant design-field frequencies in units of `c/a`. Include the highest band frequency and every requested far-field frequency. The resulting Nyquist stride applies only to stored design fields. Alternatively, choose `sampling_interval` explicitly. Sparse runs can extend to the next stored sample. For a dense/sparse comparison, align `t_final` to both sampling grids. See [reconstruction settings](tda-objective.md#simulation-settings).

## Monitor history storage

`target_history_block_size` sets the maximum number of spatial columns per processing block. Supply a positive integer to enable distributed monitor histories.
This path requires the native sampler, a direct Cartesian `SimulationSpec` without mirrors, and the default objective.
The temporal targets must be either all single-component regional fields or all flux targets. Ranks share channels that cross partition boundaries.
A custom joint callback disables this path. Far-field-only objectives reject the option.
For temporal runs, `last_target_history_mode` reports `"distributed"` or `"full_history"`.

When all temporal targets are eigenmode coefficients, the direct builder projects each fixed mode during the forward run.
It stores two time traces per target, one electric and one magnetic. This also works with a custom joint callback.
The `history_dtype` and `chunk_balancer` controls are shared with the [single-target](tda-objective.md#simulation-settings) and [MPI](mpi.md) guides.
