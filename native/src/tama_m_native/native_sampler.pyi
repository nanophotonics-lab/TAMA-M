"""The native Meep/MPI extension accepts positional arguments."""

from typing import Any, Optional, Sequence, overload

import numpy as np
from numpy.typing import NDArray

API_VERSION: int

def create_native_design_plan(
    fields_addr: int,
    geps_addr: int,
    center_x: float,
    center_y: float,
    center_z: float,
    size_x: float,
    size_y: float,
    size_z: float,
    nx: int,
    ny: int,
    nz: int,
    component: int,
    material_jacobian: bool = False,
    eps_averaging: bool = False,
    subpixel_tol: float = 1e-4,
    subpixel_maxeval: int = 100000,
    material_derivative_step: float = 1e-5,
    /,
) -> Any:
    """Create a rank-local Yee/material-Jacobian plan.

    Cylindrical plans use `center_x/size_x` for r, `center_z/size_z`
    for z, `nx` for the radial node count, `ny` for the axial node count,
    and `nz == 1`.

    Args:
        fields_addr: Address of the initialized Meep fields object.
        geps_addr: Address of the geom_epsilon object for the simulation geometry.
        center_x: Design center along x, or r in cylindrical coordinates.
        center_y: Design center along Cartesian y.
        center_z: Design center along z.
        size_x: Design span along x, or r in cylindrical coordinates.
        size_y: Design span along Cartesian y.
        size_z: Design span along z.
        nx: Number of design nodes along Cartesian x or cylindrical r.
        ny: Number of design nodes along Cartesian y or cylindrical z.
        nz: Number of design nodes along Cartesian z. Use 1 in 2D and cylindrical
            simulations.
        component: Electric component whose Yee sites define the plan, for example
            mp.Ez.
        material_jacobian: Build the material Jacobian at the sampled Yee sites when
            true.
        eps_averaging: Use Meep subpixel permittivity averaging in material-Jacobian
            plans when true. For a MaterialGrid with `do_averaging=True` in a
            three-dimensional simulation or with anisotropic endpoint media, TAMA-M
            computes the electric-field rows of the effective inverse permittivity
            where Meep's analytic interface average does not apply.
        subpixel_tol: Positive tolerance for subpixel material integration.
        subpixel_maxeval: Maximum number of evaluations for subpixel integration.
        material_derivative_step: Perturbation of a material weight for numerical
            derivatives. Must be in (0, 0.25] for a material-Jacobian plan.
    """
    ...

def configure_native_material_operator(
    structure_addr: int,
    geps_addr: int,
    eps_averaging: bool,
    subpixel_tol: float,
    subpixel_maxeval: int,
    /,
) -> None:
    """Initialize anisotropic or 3D scalar MaterialGrid averaging before field creation.

    Args:
        structure_addr: Address of the Meep structure to configure before creating
            fields.
        geps_addr: Address of the geom_epsilon object for the simulation geometry.
        eps_averaging: Use Meep subpixel permittivity averaging when true. For a
            MaterialGrid with `do_averaging=True` in a three-dimensional simulation
            or with anisotropic endpoint media, TAMA-M computes the electric-field
            rows of the effective inverse permittivity where Meep's analytic
            interface average does not apply.
        subpixel_tol: Positive tolerance for subpixel material integration.
        subpixel_maxeval: Maximum number of evaluations for subpixel integration.
    """
    ...

def native_design_plan_local_size(plan: Any, /) -> int:
    """Return the rank-local history width. Identical tensor samples share a column.

    Args:
        plan: Plan returned by create_native_design_plan.
    """
    ...

def native_design_plan_signature(plan: Any, /) -> NDArray[np.int64]:
    """Return contribution coordinates and material stencil and history indices.

    Each row starts with the integer Yee coordinates of one contribution.
    Material-Jacobian rows append the tensor column `b` (0, 1, or 2) that selects
    the displacement-field component, the stencil node (-1 for the diagonal Yee
    point, 0 or 1 for an off-diagonal vertex), and the history column. The row
    count can exceed the compact history width.

    Args:
        plan: Plan returned by create_native_design_plan.
    """
    ...

def sample_native_design_plan_into(
    plan: Any,
    destination: NDArray[np.complex128],
    /,
) -> None:
    """Sample rank-local native Yee values into `destination`.

    Args:
        plan: Plan returned by create_native_design_plan.
        destination: Writable vector with one entry per local design-history column.
    """
    ...

def sample_native_design_plan_real_into(
    plan: Any,
    destination: NDArray[np.float64],
    /,
) -> None:
    """Sample real rank-local native Yee values into a writable C array.

    The Meep fields must use real storage. Supply a writable, C-contiguous,
    native-endian float64 destination.

    Args:
        plan: Plan returned by create_native_design_plan.
        destination: Writable vector with one entry per local design-history column.
    """
    ...

def accumulate_native_design_product_local_inplace(
    plan: Any,
    forward_values: NDArray[np.complex128],
    accumulator: NDArray[np.complex128],
    /,
) -> None:
    """Apply the native MaterialGrid transpose to one field-product row.

    Args:
        plan: Plan returned by create_native_design_plan.
        forward_values: Forward field factors in the plan's local history-column order.
        accumulator: Writable flat gradient array in MaterialGrid weight order.
    """
    ...

def accumulate_native_design_real_product_local_inplace(
    plan: Any,
    forward_values: NDArray[np.float64],
    accumulator: NDArray[np.float64],
    /,
) -> None:
    """Apply the native MaterialGrid transpose to one real field-product row.

    Args:
        plan: Plan returned by create_native_design_plan.
        forward_values: Forward field factors in the plan's local history-column order.
        accumulator: Writable flat gradient array in MaterialGrid weight order.
    """
    ...

def accumulate_native_design_midpoint_product_local_inplace(
    plan: Any,
    forward_values: NDArray[np.complex128],
    accumulator: NDArray[np.complex128],
    /,
) -> bool:
    """Accumulate using the midpoint of consecutive adjoint samples.

    The first call caches the current adjoint field and returns `False`.
    Later calls update `accumulator` and return `True`.

    Args:
        plan: Plan returned by create_native_design_plan.
        forward_values: Forward field factors in the plan's local history-column order.
        accumulator: Writable flat gradient array in MaterialGrid weight order.
    """
    ...

def accumulate_native_design_real_midpoint_product_local_inplace(
    plan: Any,
    forward_values: NDArray[np.float64],
    accumulator: NDArray[np.float64],
    /,
) -> bool:
    """Accumulate real fields using consecutive-adjoint-sample midpoints.

    Args:
        plan: Plan returned by create_native_design_plan.
        forward_values: Forward field factors in the plan's local history-column order.
        accumulator: Writable flat gradient array in MaterialGrid weight order.
    """
    ...

def run_native_design_adjoint_segment(
    plans: Sequence[Any],
    histories: Sequence[NDArray],
    reconstruction_weights: NDArray[np.float64],
    accumulator: NDArray,
    sampling_interval: int,
    reconstruction_first_offset: int,
    fine_step_count: int,
    start_fine_index: int,
    sample_count: int,
    dt: float,
    midpoint: bool,
    gradient_offsets: Optional[Sequence[int]] = None,
    /,
) -> float:
    """Run one native adjoint segment and return non-FDTD work seconds.

    The segment accumulates decreasing fine-grid indices beginning at
    `start_fine_index` and performs one Meep step between consecutive rows.

    Args:
        plans: Design plans for the adjoint fields, in the same order as histories.
        histories: Stored forward-field arrays, one per plan, with time rows and local
            history columns.
        reconstruction_weights: Interpolation weights indexed by fine-step phase and
            sparse-sample offset.
        accumulator: Writable flat float64 or complex128 array for the rank-local design
            gradient.
        sampling_interval: Number of Meep steps between stored design-field samples.
        reconstruction_first_offset: Sparse-sample offset of the first reconstruction
            weight relative to the coarse time index.
        fine_step_count: Total number of Meep steps on the full forward time grid.
        start_fine_index: Forward-grid sample index at which this segment starts.
        sample_count: Number of consecutive full-rate samples in this segment.
        dt: Positive Meep time step used for the field difference.
        midpoint: Average consecutive adjoint field samples for accumulation when true.
        gradient_offsets: Starting index in the flat accumulator for each plan. Omit to
            use zero for every plan.
    """
    ...

def native_forward_step_count(fields_addr: int, run_until: float, /) -> int:
    """Return the number of Meep steps for a rounded-time run duration.

    Args:
        fields_addr: Address of the initialized Meep fields object.
        run_until: Positive simulation duration in Meep time units, measured from the
            current time.
    """
    ...

def run_native_forward_segment(
    monitor_plans: Sequence[Any],
    monitor_histories: Sequence[NDArray],
    design_plans: Sequence[Any],
    design_histories: Sequence[NDArray],
    sampling_interval: int,
    fine_step_count: int,
    start_fine_index: int,
    sample_count: int,
    monitor_times: NDArray[np.float64],
    fields_addr: int = 0,
    /,
) -> float:
    """Sample rank-local histories and advance one native forward segment.

    Monitor plans are point-monitor or eigenmode-overlap plans bound to the
    same Meep fields. Point histories have one column per configured history
    index, or one per point when no subset is configured. Overlap histories
    have two columns. Design histories contain
    `fine_step_count // sampling_interval + 1` rows. The half-open sample
    range begins at `start_fine_index`, and the call advances Meep by one
    fewer step than `sample_count`. The return value is the elapsed time in
    seconds for plan and history setup and for sampling. It excludes FDTD
    stepping, signal checks, and cleanup.

    Args:
        monitor_plans: Point-monitor or eigenmode-overlap plans for the same forward
            fields.
        monitor_histories: Writable full-rate output arrays, one per monitor plan.
        design_plans: Field-sampling plans for the design regions.
        design_histories: Writable forward histories in design-plan order, sampled every
            sampling_interval steps.
        sampling_interval: Number of Meep steps between stored design-field samples.
        fine_step_count: Total number of Meep steps on the full forward time grid.
        start_fine_index: Forward-grid sample index at which this segment starts.
        sample_count: Number of consecutive full-rate samples in this segment.
        monitor_times: Writable float64 vector with space for fine_step_count + 1 Meep
            timestamps.
        fields_addr: Address of the forward fields. Zero takes the fields from a
            supplied plan. Supply the address when both plan lists are empty.
    """
    ...

def create_component_grid_plan(
    fields_addr: int,
    coords_x: Sequence[float],
    coords_y: Sequence[float],
    component: int = ...,
    /,
) -> Any:
    """Precompute native sampling metadata for one field component grid.

    Args:
        fields_addr: Integer address of Meep's low-level `fields` object.
        coords_x: x coordinates of the 2D sampling grid.
        coords_y: y coordinates of the 2D sampling grid.
        component: Meep field component integer, e.g. `int(mp.Ez)`.
            Defaults to Ez in the native module.

    Returns:
        Opaque native plan reused by plan-based sampling functions.
    """
    ...

def sample_component_grid_plan_allreduced(
    plan: Any,
    /,
) -> NDArray[np.complex128]:
    """Sample a component grid using a precomputed native plan.

    Args:
        plan: Opaque object returned by `create_component_grid_plan`.

    Returns:
        Complex sampled field grid after MPI all-reduction.
    """
    ...

@overload
def create_component_point_plan(
    fields_addr: int,
    coords_x: Sequence[float],
    coords_y: Sequence[float],
    component: int = ...,
    /,
) -> Any:
    """Precompute metadata for paired 2D `(x, y)` or cylindrical `(r, z)` points.

    Args:
        fields_addr: Address of the initialized Meep fields object.
        coords_x: One x coordinate per point, or one r coordinate in cylindrical
            geometry.
        coords_y: One Cartesian y coordinate or cylindrical z coordinate per point.
        component: Meep field component identifier. The default is mp.Ez.
    """
    ...

@overload
def create_component_point_plan(
    fields_addr: int,
    coords_x: Sequence[float],
    coords_y: Sequence[float],
    coords_z: Sequence[float],
    component: int,
    /,
) -> Any:
    """Precompute metadata for paired Cartesian 3D `(x, y, z)` points.

    Args:
        fields_addr: Address of the initialized Meep fields object.
        coords_x: One Cartesian x coordinate per point.
        coords_y: One Cartesian y coordinate per point.
        coords_z: One Cartesian z coordinate per point.
        component: Meep field component identifier.
    """
    ...

def sample_component_point_plan_allreduced(
    plan: Any,
    /,
) -> NDArray[np.complex128]:
    """Sample all paired monitor coordinates with one packed MPI reduction.

    Args:
        plan: Plan returned by create_component_point_plan.
    """
    ...

def component_point_plan_indexed_stencil(
    plan: Any,
    /,
) -> tuple[
    NDArray[np.intp],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.intp],
    NDArray[np.complex128],
]:
    """Return local Cartesian/cylindrical transpose stencil metadata.

    Args:
        plan: Plan returned by create_component_point_plan.

    Returns:
        `(offsets, components, chunk_indices, local_indices, amplitudes)`.
        `offsets` has one CSR-style interval per monitored point. The four
        remaining one-dimensional arrays describe each local Yee support
        entry and have length `offsets[-1]`. `amplitudes` contains each
        transpose interpolation weight divided by its effective Yee-cell
        volume, the cell volume times 0.5 for each mirror plane through the
        Yee point. These are the amplitudes passed to `mp.IndexedSource`.
    """
    ...

def configure_component_point_plan_history(
    plan: Any,
    indices: NDArray[np.int64],
    /,
) -> None:
    """Restrict local/native-forward history columns to selected points.

    Args:
        plan: Plan returned by create_component_point_plan.
        indices: Indices into the paired point list, in the desired history-column
            order.
    """
    ...

def populate_sourcedata(
    sourcedata_addr: int,
    component: int,
    chunk_index: int,
    local_index: int,
    /,
) -> None:
    """Populate one Meep sourcedata object with an exact rank-local field index.

    Args:
        sourcedata_addr: Address of the Meep sourcedata object to populate.
        component: Meep field component identifier.
        chunk_index: Index of the owning Meep field chunk.
        local_index: Yee site index within that chunk.
    """
    ...

def merge_sourcedata(
    destination_addr: int,
    source_addresses: Sequence[int],
    /,
) -> None:
    """Merge singleton sourcedata indices sharing one component and chunk.

    Args:
        destination_addr: Address of the Meep sourcedata object that receives the
            shared component, chunk index, and combined field indices. Its
            amplitude array is cleared. Pass amplitudes to `mp.IndexedSource`.
        source_addresses: Addresses of singleton sourcedata objects with the same
            component and chunk.
    """
    ...

def sample_component_point_plan_local_into(
    plan: Any,
    destination: NDArray[np.complex128],
    /,
) -> None:
    """Sample rank-local paired monitor contributions into `destination`.

    Args:
        plan: Plan returned by create_component_point_plan.
        destination: Writable vector with one entry per configured point, or per point
            when all points are selected.
    """
    ...

def sample_component_point_plan_local_real_into(
    plan: Any,
    destination: NDArray[np.float64],
    /,
) -> None:
    """Sample real local monitor contributions into a writable C array.

    The Meep fields must use real storage. Supply a writable, C-contiguous,
    native-endian float64 destination.

    Args:
        plan: Plan returned by create_component_point_plan.
        destination: Writable vector with one entry per configured point, or per point
            when all points are selected.
    """
    ...

def create_eigenmode_overlap_plan(
    component_plans: Sequence[Any],
    weights: Sequence[NDArray[np.complex128]],
    output_channels: NDArray[np.intp],
    /,
) -> Any:
    """Bind component point plans to fixed electric/magnetic weights.

    Args:
        component_plans: Point-sampling plans bound to the same Meep fields object.
        weights: One complex overlap-weight vector per component plan, in point order.
        output_channels: One output index per plan. Use 0 for electric overlap and 1 for
            magnetic overlap.
    """
    ...

def sample_eigenmode_overlap_plan_local_into(
    plan: Any,
    destination: NDArray[np.complex128],
    /,
) -> None:
    """Write rank-local electric and magnetic overlap contributions.

    Args:
        plan: Plan returned by create_eigenmode_overlap_plan.
        destination: Writable complex128 vector of length two for electric and magnetic
            overlap, in that order.
    """
    ...

def component_grid_plan_local_complete_mask(
    plan: Any,
    /,
) -> NDArray[np.bool_]:
    """Return points whose interpolation support is fully local to this rank.

    Args:
        plan: Opaque object returned by `create_component_grid_plan`.

    Returns:
        Boolean grid with shape `(len(coords_x), len(coords_y))`.
    """
    ...

def component_grid_plan_local_boundary_mask(
    plan: Any,
    /,
) -> NDArray[np.bool_]:
    """Return boundary points whose interpolation support includes this rank.

    Args:
        plan: Opaque object returned by `create_component_grid_plan`.

    Returns:
        Boolean grid with shape `(len(coords_x), len(coords_y))`.
    """
    ...

def configure_component_grid_plan_history(
    plan: Any,
    local_indices: NDArray[np.int64],
    boundary_indices: NDArray[np.int64],
    /,
) -> None:
    """Cache fixed history indices and boundary communication groups.

    In MPI, every active rank must call this function in the same order.
    Within each boundary support group, ranks must configure the same point
    sequence. Use `FastFieldGrid.history_sampling_indices()` rather than
    caller-selected subsets.

    Args:
        plan: Plan returned by create_component_grid_plan.
        local_indices: Flat grid indices whose interpolation support lies entirely on
            this rank.
        boundary_indices: Flat grid indices with shared interpolation support that
            includes this rank.
    """
    ...

def sample_component_grid_plan_history_into(
    plan: Any,
    destination: NDArray[np.complex128],
    /,
) -> None:
    """Sample a configured history row directly into `destination`.

    This is collective over the configured boundary support communicators. Each active rank must call it in the same order.

    Args:
        plan: Plan returned by create_component_grid_plan.
        destination: Writable complex vector with local samples first, followed by
            boundary samples.
    """
    ...

def configure_component_grid_plan_accumulation(
    plan: Any,
    indices: NDArray[np.int64],
    /,
) -> None:
    """Cache fixed indices used by repeated gradient accumulation.

    Args:
        plan: Plan returned by create_component_grid_plan.
        indices: Flat grid indices in the desired order.
    """
    ...

def sample_component_grid_plan_points_local(
    plan: Any,
    indices: NDArray[np.int64],
    /,
) -> NDArray[np.complex128]:
    """Sample selected flat point indices from rank-local plan entries.

    Args:
        plan: Plan returned by create_component_grid_plan.
        indices: Flat grid indices in the desired order.
    """
    ...

def sample_component_grid_plan_points_allreduced(
    plan: Any,
    indices: NDArray[np.int64],
    /,
) -> NDArray[np.complex128]:
    """Sample selected flat point indices and MPI-sum rank contributions.

    Args:
        plan: Plan returned by create_component_grid_plan.
        indices: Flat grid indices in the desired order.
    """
    ...

def sample_component_grid_plan_points_support_reduced(
    plan: Any,
    indices: NDArray[np.int64],
    /,
) -> NDArray[np.complex128]:
    """Sample selected boundary indices and reduce only support ranks.

    Supporting ranks must call with identical index order.

    Args:
        plan: Plan returned by create_component_grid_plan.
        indices: Flat grid indices in the desired order.
    """
    ...

def sample_component_grid(
    fields_addr: int,
    coords_x: Sequence[float],
    coords_y: Sequence[float],
    component: int = ...,
    /,
) -> NDArray[np.complex128]:
    """Sample a Meep field component on a 2D coordinate grid.

    Args:
        fields_addr: Integer address of Meep's low-level `fields` object.
        coords_x: x coordinates of the 2D sampling grid.
        coords_y: y coordinates of the 2D sampling grid.
        component: Meep field component integer. Defaults to Ez in the native
            module.

    Returns:
        Complex sampled field grid.
    """
    ...

def sample_component_grid_allreduced(
    fields_addr: int,
    coords_x: Sequence[float],
    coords_y: Sequence[float],
    component: int = ...,
    /,
) -> NDArray[np.complex128]:
    """Sample a component grid and MPI-all-reduce rank-local contributions.

    Args:
        fields_addr: Integer address of Meep's low-level `fields` object.
        coords_x: x coordinates of the 2D sampling grid.
        coords_y: y coordinates of the 2D sampling grid.
        component: Meep field component integer. Defaults to Ez in the native
            module.

    Returns:
        Complex sampled field grid with MPI rank contributions combined.
    """
    ...

def accumulate_component_product_allreduced(
    fields_addr: int,
    coords_x: Sequence[float],
    coords_y: Sequence[float],
    component: int,
    multiplier: NDArray[np.complex128],
    /,
) -> NDArray[np.complex128]:
    """Return MPI-all-reduced `sampled_field * multiplier`.

    Args:
        fields_addr: Integer address of Meep's low-level `fields` object.
        coords_x: x coordinates of the 2D sampling grid.
        coords_y: y coordinates of the 2D sampling grid.
        component: Meep field component integer.
        multiplier: Complex grid multiplied pointwise with the sampled field.

    Returns:
        Complex product grid after MPI all-reduction.
    """
    ...

def accumulate_component_product_local_inplace(
    fields_addr: int,
    coords_x: Sequence[float],
    coords_y: Sequence[float],
    component: int,
    multiplier: NDArray[np.complex128],
    accumulator: NDArray[np.complex128],
    /,
) -> None:
    """Accumulate `sampled_field * multiplier` into `accumulator` in place.

    Args:
        fields_addr: Integer address of Meep's low-level `fields` object.
        coords_x: x coordinates of the 2D sampling grid.
        coords_y: y coordinates of the 2D sampling grid.
        component: Meep field component integer.
        multiplier: Complex grid multiplied pointwise with the sampled field.
        accumulator: Complex grid updated in place on the local rank.
    """
    ...

def accumulate_component_product_plan_local_inplace(
    plan: Any,
    multiplier: NDArray[np.complex128],
    accumulator: NDArray[np.complex128],
    /,
) -> None:
    """Plan-based in-place accumulation of `sampled_field * multiplier`.

    Args:
        plan: Opaque object returned by `create_component_grid_plan`.
        multiplier: Complex grid multiplied pointwise with the sampled field.
        accumulator: Complex grid updated in place on the local rank.
    """
    ...

def accumulate_component_product_plan_points_local_inplace(
    plan: Any,
    indices: NDArray[np.int64],
    values: NDArray[np.complex128],
    accumulator: NDArray[np.complex128],
    /,
) -> None:
    """Plan-based in-place accumulation for selected flat point indices.

    Args:
        plan: Opaque object returned by `create_component_grid_plan`.
        indices: Flat point indices with nonzero multiplier values.
        values: Complex multiplier values matching `indices`.
        accumulator: Complex grid updated in place on the local rank.
    """
    ...

def accumulate_component_product_plan_configured_local_inplace(
    plan: Any,
    values: NDArray[np.complex128],
    accumulator: NDArray[np.complex128],
    /,
) -> None:
    """Accumulate products using indices cached in `plan`.

    Args:
        plan: Plan returned by create_component_grid_plan.
        values: Multiplier values in the order of the configured indices.
        accumulator: Writable grid that receives the rank-local products at the
            configured indices.
    """
    ...

def accumulate_component_difference_product_plan_configured_local_inplace(
    plan: Any,
    values: NDArray[np.complex128],
    dt: float,
    accumulator: NDArray[np.complex128],
    /,
) -> bool:
    """Accumulate values times the current-minus-previous field derivative.

    The first call caches the current field and returns `False`. Later calls
    update `accumulator` and return `True`.

    Args:
        plan: Plan returned by create_component_grid_plan.
        values: Multiplier values in the order of the configured indices.
        dt: Positive Meep time step used for the field difference.
        accumulator: Writable grid that receives the rank-local products at the
            configured indices.
    """
    ...

def reduce_complex_grid_sum(
    local_grid: NDArray[np.complex128],
    /,
) -> NDArray[np.complex128]:
    """MPI-sum a complex grid over the active Meep process group.

    Args:
        local_grid: Rank-local complex grid.

    Returns:
        Complex grid after MPI summation.
    """
    ...

def reduce_complex_grid_sum_inplace(
    local_grid: NDArray,
    /,
) -> NDArray:
    """MPI-sum a complex grid in place over the active Meep process group.

    Args:
        local_grid: Writable C-contiguous, native-endian 2D complex64 or complex128
            array to sum in place.

    Returns:
        The same array with the MPI sum in its original dtype.
    """
    ...

def reduce_real_grid_sum_inplace(
    local_grid: NDArray,
    /,
) -> NDArray:
    """MPI-sum a real grid in place over the active Meep process group.

    Args:
        local_grid: Writable C-contiguous, native-endian 2D float32 or float64 array to
            sum in place.

    Returns:
        The same array with the MPI sum in its original dtype.
    """
    ...

class TabulatedCubic:
    """Native complex piecewise-cubic callable created by its factory."""

    def __call__(self, time: float, /) -> complex:
        """Evaluate the tabulated source at the specified time.

        Args:
            time: Evaluation time in Meep units.
        """
        ...

def create_tabulated_cubic(
    breaks: NDArray[np.float64],
    coefficients: NDArray[np.complex128],
    /,
) -> TabulatedCubic:
    """Create a native callable from cubic polynomial coefficients.

    Args:
        breaks: Strictly increasing interval boundaries, with n + 1 entries.
        coefficients: Polynomial coefficients of shape (4, n), with powers in descending
            order.
    """
    ...

class TabulatedRealCubic:
    """Native real piecewise-cubic callable created by its bank factory."""

    def __call__(self, time: float, /) -> float:
        """Evaluate the tabulated source at the specified time.

        Args:
            time: Evaluation time in Meep units.
        """
        ...

def create_tabulated_real_cubic_bank(
    breaks: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    /,
) -> tuple[TabulatedRealCubic, ...]:
    """Create one real cubic callable per shared coefficient-bank channel.

    The returned callables share the coefficient bank.

    Args:
        breaks: Strictly increasing interval boundaries, with n + 1 entries.
        coefficients: Polynomial coefficients of shape (4, n, channels), with powers in
            descending order.
    """
    ...

class TabulatedBSpline:
    """Native complex cubic B-spline callable created by its bank factory."""

    def __call__(self, time: float, /) -> complex:
        """Evaluate the tabulated source at the specified time.

        Args:
            time: Evaluation time in Meep units.
        """
        ...

def create_tabulated_bspline_bank(
    knots: NDArray[np.float64],
    coefficients: NDArray[np.complex128],
    /,
) -> tuple[TabulatedBSpline, ...]:
    """Create complex cubic B-splines sharing knots and coefficients.

    The returned callables share the coefficient bank.

    Args:
        knots: Cubic B-spline knot vector of length n + 4, with four copies of each
            endpoint and strictly increasing interior knots.
        coefficients: B-spline coefficients of shape (n, channels), one column per
            source.
    """
    ...

class TabulatedRealBSpline:
    """Native real cubic B-spline callable created by its bank factory."""

    def __call__(self, time: float, /) -> float:
        """Evaluate the tabulated source at the specified time.

        Args:
            time: Evaluation time in Meep units.
        """
        ...

def create_tabulated_real_bspline_bank(
    knots: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    /,
) -> tuple[TabulatedRealBSpline, ...]:
    """Create real cubic B-splines sharing knots and coefficients.

    The returned callables share the coefficient bank.

    Args:
        knots: Cubic B-spline knot vector of length n + 4, with four copies of each
            endpoint and strictly increasing interior knots.
        coefficients: B-spline coefficients of shape (n, channels), one column per
            source.
    """
    ...

@overload
def shift_tabulated_bspline(
    source: TabulatedBSpline,
    time_shift: float,
    /,
) -> TabulatedBSpline:
    """Create a shifted view that evaluates the source at time minus time_shift.

    Args:
        source: Complex or real tabulated cubic B-spline to shift.
        time_shift: Time delay in Meep units.
    """
    ...

@overload
def shift_tabulated_bspline(
    source: TabulatedRealBSpline,
    time_shift: float,
    /,
) -> TabulatedRealBSpline:
    """Create a shifted view that evaluates `source(time - time_shift)`.

    Args:
        source: Complex or real tabulated cubic B-spline to shift.
        time_shift: Time delay in Meep units.
    """
    ...

def fold_near2far_sources(
    fields_addr: int,
    near2far_addr: int,
    source_addresses: Sequence[int],
    /,
) -> list[tuple[int, int, NDArray[np.intp], NDArray[np.complex128]]]:
    """Return chunk-grouped sources for the exact near-to-far transpose.

    Args:
        fields_addr: Address of the initialized Meep fields object.
        near2far_addr: Address of the Meep dft_near2far monitor that produced the source
            data.
        source_addresses: Meep sourcedata addresses, one per DFT chunk in the monitor
            traversal order.
    """
    ...
