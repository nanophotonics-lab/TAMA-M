"""Flat design-vector metadata for independent, nonoverlapping regions."""

from dataclasses import dataclass

import meep as mp
import numpy as np

from .coords import _meep_dimensions
from .specs import SimulationSpec

from .sampling_grid import (
    _native_design_components,
    _native_design_gradient_scale,
    _require_axis_aligned_block,
    _requires_all_material_components,
)


@dataclass(frozen=True)
class _MaterialRegion:
    """Layout of a Meep design region for the native material derivative."""

    region: object
    material_grid: mp.MaterialGrid
    shape: tuple
    is_cylindrical: bool

    @property
    def center(self):
        return self.region.center

    @property
    def size(self):
        return self.region.size

    @property
    def dimensions(self):
        return len(self.shape)

    def update_weights(self, weights):
        self.material_grid.update_weights(np.asarray(weights))


def _as_design_grid(region, simulation):
    if isinstance(region, mp.Block):
        if type(region) is not mp.Block or not isinstance(
            region.material, mp.MaterialGrid
        ):
            raise TypeError(
                "a design Block must be an mp.Block containing an mp.MaterialGrid"
            )
        _require_axis_aligned_block(region)
        grid = region.material
    else:
        from meep.adjoint import DesignRegion

        if not isinstance(region, DesignRegion):
            raise TypeError("design must be an mp.Block or meep.adjoint.DesignRegion")
        grid = region.design_parameters
        if not isinstance(grid, mp.MaterialGrid):
            raise TypeError("Meep DesignRegion requires an mp.MaterialGrid")
    counts = tuple(map(int, grid.grid_size))
    dimensions = _meep_dimensions(simulation)
    cylindrical = dimensions == mp.CYLINDRICAL
    if (
        simulation is None
        and counts[1] == 1
        and region.size.y == 0
        and region.size.z != 0
    ):
        raise ValueError("supply SimulationSpec to identify an r-z design")
    if simulation is None and counts[2] == 1 and 0 < region.size.z < mp.inf:
        raise ValueError(
            "supply SimulationSpec to determine the dimension of a one-layer design"
        )
    if cylindrical:
        axes = (0, 2)
        if counts[1] != 1:
            raise ValueError(
                "a cylindrical MaterialGrid requires grid_size=(nr, 1, nz)"
            )
        if region.center.x - 0.5 * region.size.x < -1.0e-12:
            raise ValueError("a cylindrical design must not extend below r=0")
    elif dimensions == 2 or (simulation is None and region.size.z in (0, mp.inf)):
        axes = (0, 1)
        if counts[2] != 1:
            raise ValueError("a two-dimensional MaterialGrid requires one z weight")
    else:
        axes = (0, 1, 2)
    if any(
        not abs(region.center[i]) < mp.inf or not 0 < region.size[i] < mp.inf
        for i in axes
    ):
        raise ValueError(
            "a design region must have finite center and positive finite size in active dimensions"
        )
    return _MaterialRegion(region, grid, tuple(counts[i] for i in axes), cylindrical)


def _resolve_designs(design, designs, simulation, sim_factory=None):
    if design is not None and designs is not None:
        raise ValueError("provide either design or designs, not both")
    regions = (
        (design,)
        if design is not None
        else tuple(designs) if designs is not None else ()
    )
    if designs is not None and not regions:
        raise ValueError("designs must contain at least one design region")
    factory_owner = getattr(sim_factory, "__self__", None)
    if simulation is None and isinstance(factory_owner, SimulationSpec):
        simulation = factory_owner
    regions = tuple(_as_design_grid(region, simulation) for region in regions)
    if len(regions) < 2:
        return regions
    if len({id(region.material_grid) for region in regions}) != len(regions):
        raise ValueError("independent designs must use distinct MaterialGrid objects")
    if any(
        (region.dimensions, region.is_cylindrical)
        != (regions[0].dimensions, regions[0].is_cylindrical)
        for region in regions
    ):
        raise ValueError(
            "all designs must use the same dimensions and coordinate system"
        )
    axes = (0, 2) if regions[0].is_cylindrical else tuple(range(regions[0].dimensions))
    for i, first in enumerate(regions):
        for second in regions[i + 1 :]:
            for axis in axes:
                centers = first.center[axis], second.center[axis]
                sizes = first.size[axis], second.size[axis]
                penetration = sum(sizes) / 2 - abs(centers[0] - centers[1])
                # Reconstructing touching voxel faces from centers and sizes rounds twice.
                tolerance = 4 * np.spacing(max(abs(v) for v in (*centers, *sizes)))
                if penetration <= tolerance and centers[0] != centers[1]:
                    break
            else:
                raise ValueError("independent design regions must not overlap")
    return regions


def _apply_design_update(update_design, weights):
    if update_design is None:
        if weights is not None and np.size(weights):
            raise ValueError("Supply a design or update_design to use a design vector")
    elif weights is None:
        raise ValueError("Supply a design vector for this objective")
    else:
        update_design(weights)


class _DesignCollection:
    def __init__(self, designs):
        """Assign each design a slice of the shared design vector.

        Args:
            designs: Ordered, nonoverlapping regions with a common coordinate system.
        """
        self.designs = tuple(designs)
        self.sizes = tuple(int(np.prod(region.shape)) for region in self.designs)
        self.offsets = tuple(np.cumsum((0,) + self.sizes[:-1]).tolist())
        self.shape = (sum(self.sizes),)
        self.dimensions = self.designs[0].dimensions
        self.is_cylindrical = self.designs[0].is_cylindrical

    def update_weights(self, values):
        """Write each region's slice into its MaterialGrid.

        Args:
            values: Material weights concatenated in region order. Each region's
                slice uses NumPy C order.
        """
        values = np.asarray(values)
        if values.size != self.shape[0]:
            raise ValueError(f"design vector must contain {self.shape[0]} values")
        values = values.reshape(-1)
        for region, offset, size in zip(self.designs, self.offsets, self.sizes):
            region.material_grid.update_weights(values[offset : offset + size])


def _collection_components(sim, design, components):
    if not isinstance(design, _DesignCollection):
        return _native_design_components(sim, design, components)
    return tuple(
        (index, component)
        for index, region in enumerate(design.designs)
        for component in _native_design_components(sim, region, components)
    )


def _collection_gradient_scale(sim, design):
    if not isinstance(design, _DesignCollection):
        return _native_design_gradient_scale(sim, design)
    return np.concatenate(
        [
            np.full(size, _native_design_gradient_scale(sim, region))
            for region, size in zip(design.designs, design.sizes)
        ]
    )


def _collection_requires_all_material_components(sim, design):
    if isinstance(design, _DesignCollection):
        return any(
            _requires_all_material_components(sim, region) for region in design.designs
        )
    return _requires_all_material_components(sim, design)


def _region_component(design, key):
    if isinstance(design, _DesignCollection):
        index, component = key
        return design.designs[index], component, design.offsets[index]
    return design, key, 0
