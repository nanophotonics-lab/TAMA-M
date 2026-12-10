from typing import List, Tuple

import meep as mp
from meep.simulation import Simulation


def _meep_dimensions(simulation):
    """Read Meep's grid type without initializing fields or calling a source factory."""
    if hasattr(simulation, "_infer_dimensions"):
        return simulation._infer_dimensions(simulation.k_point)
    if getattr(simulation, "is_cylindrical", False):
        return mp.CYLINDRICAL
    dimensions = getattr(simulation, "dimensions", None)
    cell_size = getattr(simulation, "cell_size", None)
    if cell_size is None:
        return dimensions

    # A SimulationSpec has no Meep grid yet. Only grid settings enter this query.
    options = {}
    if dimensions not in (None, 3):
        options["dimensions"] = dimensions
    k_point = getattr(simulation, "k_point", False)
    if k_point is not False:
        options["k_point"] = k_point
    grid = Simulation(cell_size=cell_size, resolution=simulation.resolution, **options)
    return grid._infer_dimensions(grid.k_point)


def _is_cylindrical_simulation(simulation):
    return _meep_dimensions(simulation) == mp.CYLINDRICAL


def centered_grid_coords(
    center: mp.Vector3,
    shape: Tuple[int, int],
    spacing: Tuple[float, float],
) -> Tuple[List[float], List[float]]:
    """Return regular 2D sampling-grid coordinates centered on a Meep `Vector3`.

    Args:
        center: Meep `Vector3` used as the physical center of the grid.
        shape: Number of grid points as `(nx, ny)`.
        spacing: Grid spacing as `(dx, dy)` in Meep length units.

    Returns:
        `(coords_x, coords_y)` where each item is a list of physical sample
        coordinates. These arrays can be passed directly to `FastFieldGrid`
        or `FastGradientGrid`.
    """
    nx, ny = shape
    dx, dy = spacing
    coords_x = [center.x + (i - (nx - 1) / 2) * dx for i in range(nx)]
    coords_y = [center.y + (j - (ny - 1) / 2) * dy for j in range(ny)]
    return coords_x, coords_y
