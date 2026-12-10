"""Load the separate Meep extension without changing its native API."""

from importlib import import_module as _import_module
import sys as _sys

try:
    _native = _import_module("tama_m_native.native_sampler")
except ModuleNotFoundError as exc:
    if exc.name not in ("tama_m_native", "tama_m_native.native_sampler"):
        raise
    raise ImportError(
        "TAMA native sampler extension is not built. Install tama-m-native "
        "from TAMA-M/native in the active Meep/MPI conda environment."
    ) from exc

_sys.modules[__name__] = _native
