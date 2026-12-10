import meep as mp
import numpy as np

_MEEP_AXES = {1: (2,), 2: (0, 1), 3: (0, 1, 2), mp.CYLINDRICAL: (0, 2)}


def _meep_grid_axis_boundaries(
    *,
    length: float,
    center: float,
    resolution: float,
) -> np.ndarray:
    """Return the actual Meep grid-cell boundaries for one Cartesian axis."""
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    axis_grid = mp.vol1d(length, resolution)
    axis_grid.center_origin()
    axis_grid.shift_origin(mp.vec(center))
    n_cells = axis_grid.num_direction(mp.Z)
    grid_low = axis_grid.surroundings().get_min_corner().z()
    return grid_low + np.arange(n_cells + 1, dtype=float) / resolution
