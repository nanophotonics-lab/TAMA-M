"""Objectives for a reduced 3D Gamma-periodic RGB router at normal incidence.

The test scene evaluates every one of the 3 wavelength bands at every one of the
3 detector patches. A homogeneous reference run measures the three incident
band fluxes using the same source, time grid, and temporal FIRs as the device.
The reference integrates flux over the full cell. The scalar objective is

    mean_b(desired_efficiency[b]
           - CROSSTALK_PENALTY
             * sum_{d != b} signed_efficiency[b, d]**2).

Squaring the off-diagonal incident-normalized signed flux penalizes either
forward leakage or local backflow instead of rewarding a negative value.
"""

import autograd.numpy as npa
from autograd.extend import notrace_primitive
import meep as mp
import numpy as np

import tama_m as tm

RESOLUTION = 8
COURANT = 0.125
CELL_SIZE = mp.Vector3(1.75, 1.5, 3.0)
PML_THICKNESS = 0.35
DESIGN_SHAPE = (6, 6, 2)
DESIGN_SIZE = mp.Vector3(CELL_SIZE.x, CELL_SIZE.y, 0.4)
DESIGN_CENTER = mp.Vector3()
SOURCE_Z = 0.75
DETECTOR_Z = -0.65
T_FINAL = 16.0
KERNEL_LENGTH = 101
WAVELENGTH_BANDS = (
    (1.10, 1.35),
    (1.35, 1.65),
    (1.65, 2.00),
)
DETECTOR_CENTERS_X = (-0.55, 0.0, 0.55)
DETECTOR_WIDTH = 0.34
DETECTOR_HEIGHT = 0.60
CROSSTALK_PENALTY = 0.25


def _broadband_source():
    return mp.Source(
        mp.GaussianSource(frequency=0.70, fwidth=0.80),
        component=mp.Ex,
        center=mp.Vector3(0.0, 0.0, SOURCE_Z),
        size=mp.Vector3(CELL_SIZE.x, CELL_SIZE.y, 0.0),
    )


def _flux_patch(center_x, width, height, nx, ny):
    dx = width / nx
    dy = height / ny
    positions = [
        mp.Vector3(
            center_x - 0.5 * width + (ix + 0.5) * dx,
            -0.5 * height + (iy + 0.5) * dy,
            DETECTOR_Z,
        )
        for ix in range(nx)
        for iy in range(ny)
    ]
    return tm.FluxTarget(
        positions=positions,
        normal=mp.Vector3(0.0, 0.0, -1.0),
        spatial_weights=[dx * dy] * len(positions),
    )


def _common_simulation(geometry):
    return tm.SimulationSpec(
        cell_size=CELL_SIZE,
        boundary_layers=[mp.PML(PML_THICKNESS, direction=mp.Z)],
        geometry=geometry,
        sources=[_broadband_source()],
        resolution=RESOLUTION,
        courant=COURANT,
        eps_averaging=False,
        k_point=mp.Vector3(),
    )


def make_reference_objective():
    """Return the calibration objective and the band fluxes it fills on evaluation."""
    full_plane = _flux_patch(
        0.0,
        CELL_SIZE.x,
        CELL_SIZE.y,
        nx=4,
        ny=4,
    )
    incident_band_fluxes = np.zeros(len(WAVELENGTH_BANDS))

    def record_fluxes(bands, dt):
        incident_band_fluxes[:] = [dt * np.sum(power) for power in bands]
        return np.sum(incident_band_fluxes)

    reference = tm.BroadbandTDAObjective(
        simulation=_common_simulation([]),
        targets=full_plane,
        t_final=T_FINAL,
        wavelength_bands=WAVELENGTH_BANDS,
        kernel_length=KERNEL_LENGTH,
        objective=record_fluxes,
    )
    return reference, incident_band_fluxes


def make_routing_objective(incident_band_fluxes, metrics):
    """Build the objective from the nine time-domain detector power traces."""
    incident_band_fluxes = np.asarray(incident_band_fluxes, dtype=float)
    if incident_band_fluxes.shape != (len(WAVELENGTH_BANDS),):
        raise ValueError("incident_band_fluxes must have one value per band")
    if not np.all(np.isfinite(incident_band_fluxes)) or np.any(
        incident_band_fluxes <= 0.0
    ):
        raise ValueError("incident_band_fluxes must be finite and positive")

    matrix_shape = (
        len(WAVELENGTH_BANDS),
        len(DETECTOR_CENTERS_X),
    )
    diagonal = np.eye(*matrix_shape, dtype=bool)

    @notrace_primitive
    def record(efficiency, desired, leakage, penalty):
        metrics.update(
            efficiency_matrix=efficiency,
            desired_efficiency=desired,
            off_diagonal_efficiency=leakage,
            crosstalk_penalty=penalty,
        )

    def objective(bands, dt):
        flux = npa.reshape(
            npa.stack([dt * npa.sum(power) for power in bands]), matrix_shape
        )
        efficiency = flux / incident_band_fluxes[:, None]
        desired = npa.diag(efficiency)
        leakage = npa.where(diagonal, 0.0, efficiency)
        penalty = npa.sum(leakage**2, axis=1)
        record(efficiency, desired, leakage, penalty)
        return npa.mean(desired - CROSSTALK_PENALTY * penalty)

    return objective


def make_device_objective(incident_band_fluxes):
    substrate = mp.Medium(epsilon=2.1)
    dielectric = mp.Medium(epsilon=6.0)
    material_grid = mp.MaterialGrid(
        mp.Vector3(*DESIGN_SHAPE),
        mp.air,
        dielectric,
    )
    design = mp.Block(center=DESIGN_CENTER, size=DESIGN_SIZE, material=material_grid)
    geometry = [
        mp.Block(
            center=mp.Vector3(0.0, 0.0, -0.75),
            size=mp.Vector3(CELL_SIZE.x, CELL_SIZE.y, 1.1),
            material=substrate,
        ),
        design,
    ]
    detector_targets = [
        _flux_patch(
            center_x,
            DETECTOR_WIDTH,
            DETECTOR_HEIGHT,
            nx=2,
            ny=2,
        )
        for center_x in DETECTOR_CENTERS_X
    ]
    metrics = {}
    objective = tm.BroadbandTDAObjective(
        design=design,
        simulation=_common_simulation(geometry),
        targets=(detector_targets,),
        t_final=T_FINAL,
        wavelength_bands=WAVELENGTH_BANDS,
        kernel_length=KERNEL_LENGTH,
        objective=make_routing_objective(incident_band_fluxes, metrics),
    )
    return objective, design, metrics
