"""Result serialization helpers."""

from __future__ import annotations

from otter.io._npz import save_npz_atomic
from otter.io.results import (
    save_full_external_data,
    save_mixture_data,
    save_resonance_window,
)
from otter.io.state import (
    STATE_EXPORT_GROUPS,
    STATE_EXPORT_PROFILES,
    STATE_SCHEMA_VERSION,
    StateExportOptions,
    build_state_arrays,
    load_plasma_state,
    save_plasma_state,
    validate_state_arrays,
)

__all__ = [
    "STATE_EXPORT_GROUPS",
    "STATE_EXPORT_PROFILES",
    "STATE_SCHEMA_VERSION",
    "StateExportOptions",
    "build_state_arrays",
    "load_plasma_state",
    "save_full_external_data",
    "save_mixture_data",
    "save_npz_atomic",
    "save_resonance_window",
    "save_plasma_state",
    "validate_state_arrays",
]
