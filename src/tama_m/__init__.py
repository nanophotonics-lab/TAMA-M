"""TAMA-M: time-domain adjoint optimization for Meep."""

from importlib import import_module as _import_module

__version__ = "0.7.0a2"

_EXPORTS = {
    "AdaptiveAdjointChunkBalancer": "adaptive_chunking",
    "AdaptiveChunkBalanceReport": "adaptive_chunking",
    "AdaptiveSourceBoundaryDecision": "adaptive_chunking",
    "centered_grid_coords": "coords",
    "periodic_conic_filter": "fabrication",
    "periodic_conic_filter_vjp": "fabrication",
    "FastFieldGrid": "sampling_grid",
    "FastGradientGrid": "sampling_grid",
    "EigenmodeCoefficientTarget": "specs",
    "FieldTarget": "specs",
    "FluxTarget": "specs",
    "Near2FarTarget": "specs",
    "SimulationSpec": "specs",
    "TDAObjective": "tda_objective",
    "BroadbandTDAObjective": "broadband_tda_objective",
    "nyquist_sampling_interval": "nyquist",
}


def native_sampler_available() -> bool:
    """Return whether this process can load Meep and a compatible native sampler."""
    try:
        from .sampling_grid import _native_sampler_compatible
    except (ImportError, OSError):
        return False
    return _native_sampler_compatible


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = f".{_EXPORTS[name]}"
    try:
        value = getattr(_import_module(module, __name__), name)
    except ModuleNotFoundError as exc:
        if exc.name != "meep":
            raise
        raise ModuleNotFoundError(
            f"tama_m.{name} requires pymeep in the active environment.",
            name="meep",
        ) from exc
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    "AdaptiveAdjointChunkBalancer",
    "AdaptiveChunkBalanceReport",
    "AdaptiveSourceBoundaryDecision",
    "centered_grid_coords",
    "periodic_conic_filter",
    "periodic_conic_filter_vjp",
    "FastFieldGrid",
    "FastGradientGrid",
    "EigenmodeCoefficientTarget",
    "FieldTarget",
    "FluxTarget",
    "Near2FarTarget",
    "SimulationSpec",
    "TDAObjective",
    "BroadbandTDAObjective",
    "native_sampler_available",
    "nyquist_sampling_interval",
]
