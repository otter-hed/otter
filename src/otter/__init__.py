"""Public API for otter."""

from __future__ import annotations

from otter._version import __version__
from otter.electronic.orbitals import bound_wavefunctions, ion_orbital_form_factors
from otter.electronic.spectra import compute_electronic_spectrum
from otter.plasma import (
    Plasma,
    PreparedQOZ,
    parse_formula_composition,
    resolve_plasma_composition,
)
from otter.io.state import (
    STATE_EXPORT_GROUPS,
    STATE_EXPORT_PROFILES,
    StateExportOptions,
    load_plasma_state,
    save_plasma_state,
)
from otter.ionic.structure_factor import rayleigh_weight
from otter.literature import (
    CitationMixin,
    bibliography_entries,
    get_bibtex_ref_string,
    get_cite_ref_string,
    get_formatted_ref_string,
    write_citations_markdown,
)

__all__ = [
    "__version__",
    "CitationMixin",
    "Plasma",
    "PreparedQOZ",
    "STATE_EXPORT_GROUPS",
    "STATE_EXPORT_PROFILES",
    "StateExportOptions",
    "bibliography_entries",
    "bound_wavefunctions",
    "compute_electronic_spectrum",
    "get_bibtex_ref_string",
    "get_cite_ref_string",
    "get_formatted_ref_string",
    "ion_orbital_form_factors",
    "parse_formula_composition",
    "load_plasma_state",
    "rayleigh_weight",
    "resolve_plasma_composition",
    "save_plasma_state",
    "write_citations_markdown",
]
