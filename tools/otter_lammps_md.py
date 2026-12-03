"""Compatibility imports for the Otter LAMMPS driver."""
from otter.ionic.md import (
    MDConfig, MDSpecies, PairPotential, pair_potentials_from_matrix,
    pair_potentials_from_otter, prepare_lammps_run, run_otter_lammps_md,
)
