"""TAMA-M's native Meep/MPI sampler is built against the active environment."""

import meep as _meep

_meep_version = getattr(_meep, "__version__", None)
if _meep_version != "1.35.0":
    raise ImportError(f"TAMA-M requires PyMeep 1.35.0, found {_meep_version!r}.")
