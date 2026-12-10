# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluate a two-band focal-field objective and its design gradient."""

import argparse
import json
from pathlib import Path

import meep as mp
import numpy as np
import tama_m as tm

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--check", action="store_true", help="Compare with the reference output."
)
args = parser.parse_args()

rho = np.full(8 * 8, 0.5)
design = mp.Block(
    center=mp.Vector3(),
    size=mp.Vector3(1, 1),
    material=mp.MaterialGrid(mp.Vector3(8, 8), mp.air, mp.Medium(epsilon=4)),
)
simulation = tm.SimulationSpec(
    cell_size=mp.Vector3(4, 3),
    resolution=20,
    boundary_layers=[mp.PML(0.5)],
    geometry=[design],
    sources=[
        mp.Source(
            mp.GaussianSource(frequency=0.75, fwidth=0.5),
            component=mp.Ez,
            center=mp.Vector3(-1, 0),
        )
    ],
)
problem = tm.BroadbandTDAObjective(
    design=design,
    simulation=simulation,
    targets=tm.FieldTarget(mp.Vector3(1, 0), mp.Ez),
    wavelength_bands=((1.10, 1.35), (1.35, 1.65)),
    t_final=50,
    max_frequency=1.2,
)
value, gradient = problem.fom_and_grad(rho)
if mp.am_master():
    print("F =", value)
    print("dF/drho =", gradient)
    if args.check:
        path = Path(__file__).with_name("broadband_point_reference.json")
        reference = json.loads(path.read_text(encoding="utf-8"))
        np.testing.assert_allclose(value, reference["objective"], rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(
            gradient, reference["gradient"], rtol=1e-6, atol=1e-10
        )
        print(f"PASS: objective and {gradient.size} gradient components match.")
