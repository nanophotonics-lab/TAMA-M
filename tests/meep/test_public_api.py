"""Root exports and direct modules expose the same implementations."""

import importlib
import inspect
from pathlib import Path

import tama_m


def test_broadband_public_objective_signature():
    params = inspect.signature(tama_m.BroadbandTDAObjective).parameters
    assert params["objective"].default is None
    assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in params.values())
    assert {
        "weights",
        "fom_fn",
        "adjoint_signal_fn",
        "scalarization_fn",
        "pixel_chunk",
        "target_chunks_per_rank",
        "min_pixel_chunk",
        "max_pixel_chunk",
    }.isdisjoint(params)


def test_adjoint_simulation_lifetime_is_automatic():
    for objective in (tama_m.TDAObjective, tama_m.BroadbandTDAObjective):
        parameters = inspect.signature(objective).parameters
        assert "reuse_simulation" not in parameters
        assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def test_root_exports_match_direct_modules():
    exports = {
        "adaptive_chunking": (
            "AdaptiveAdjointChunkBalancer",
            "AdaptiveChunkBalanceReport",
            "AdaptiveSourceBoundaryDecision",
        ),
        "coords": ("centered_grid_coords",),
        "fabrication": (
            "periodic_conic_filter",
            "periodic_conic_filter_vjp",
        ),
        "sampling_grid": (
            "FastFieldGrid",
            "FastGradientGrid",
            "native_sampler_available",
        ),
        "specs": (
            "EigenmodeCoefficientTarget",
            "FieldTarget",
            "FluxTarget",
            "Near2FarTarget",
            "SimulationSpec",
        ),
        "tda_objective": ("TDAObjective",),
        "broadband_tda_objective": ("BroadbandTDAObjective",),
        "nyquist": ("nyquist_sampling_interval",),
    }
    package_dir = Path(tama_m.__file__).parent
    names = {"__version__"}
    for module_name, attributes in exports.items():
        module = importlib.import_module(f"tama_m.{module_name}")
        assert Path(module.__file__).parent == package_dir
        for name in attributes:
            assert getattr(tama_m, name) is getattr(module, name)
            names.add(name)
    assert set(tama_m.__all__) == names


def test_native_sampler_module_identity():
    native = importlib.import_module("tama_m_native.native_sampler")
    assert importlib.import_module("tama_m.native_sampler") is native
    assert tama_m.native_sampler_available()
