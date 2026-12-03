"""Chemical element data and density helpers."""
from __future__ import annotations

from pathlib import Path

from otter.data.elements import Element, atomic_weight, element
from otter.data.helpers import ion_density_bohr3, mu_guess_from_density

REFERENCE_DATA = Path(__file__).with_name("reference_data")

__all__ = [
    "REFERENCE_DATA",
    "Element",
    "atomic_weight",
    "element",
    "ion_density_bohr3",
    "mu_guess_from_density",
]
