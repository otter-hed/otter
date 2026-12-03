"""Reproduce the audited CH1.36 benchmark archive at 100 kK."""

from __future__ import annotations

import sys
import time
from typing import Any

import numpy as np

from otter.io.files import repository_root
from otter import PlasmaWorkflowConfig, solve_plasma_workflow
from otter.numerics.constants import KELVIN_TO_EV


# =============================================================================
# User input
# =============================================================================
ELEMENTS = ("C", "H")
COUNTS = (1.0, 1.36)
RHO_G_CC = 5.0
TEMPERATURE_K = 100_000.0
TE_EV = TEMPERATURE_K * KELVIN_TO_EV
TI_EV = TE_EV

COMMON_MU_TOL_HA = 1.0e-4
HNC_CLOSURE_TOL = 1.0e-4
# =============================================================================


SCHEMA = "otter_ch136_mixture_workflow_v1"


ROOT = repository_root(__file__)

sys.path.insert(0, str(ROOT))
from benchmarks.runners.ion_structure_validation import validated_mixture

OUTPUT_DIR = ROOT / "benchmarks" / "outputs" / "ch136_mixture_workflow_100kk"
RECOMPUTED_PATH = OUTPUT_DIR / "recomputed" / "CH1p36_5gcc_100kK.npz"


def workflow_config() -> PlasmaWorkflowConfig:
    """Return the complete public configuration for the archive."""
    return PlasmaWorkflowConfig(
        elements=list(ELEMENTS),
        counts=list(COUNTS),
        temperature_ev=TE_EV,
        ion_temperature_ev=TI_EV,
        rho_g_cc=RHO_G_CC,
    )


def result_arrays(workflow: dict[str, Any], elapsed_s: float) -> dict[str, np.ndarray]:
    """Convert one strictly accepted workflow into a pickle-free archive."""
    electronic, ion = validated_mixture(
        workflow,
        species_symbols=ELEMENTS,
        mu_e_tol_ha=COMMON_MU_TOL_HA,
        hnc_tol=workflow_config().hnc_tol,
        hnc_closure_tol=HNC_CLOSURE_TOL,
    )
    species = electronic["species"]
    meta = dict(electronic["meta"])
    charge = dict(ion["charge_fix"])
    mu_species = np.asarray(
        [float(dict(entry["result"])["mu"]) for entry in species], dtype=float
    )
    arrays = {
        "schema_version": np.asarray(SCHEMA),
        "storage_profile": np.asarray("gallery_analysis"),
        "species_symbols": np.asarray(ELEMENTS),
        "species_counts": np.asarray(COUNTS, dtype=float),
        "rho_g_cc": np.asarray(RHO_G_CC),
        "temperature_k": np.asarray(TEMPERATURE_K),
        "temperature_ev": np.asarray(TE_EV),
        "r_bohr": np.asarray(ion["r"], dtype=float),
        "k_bohr_inv": np.asarray(ion["k"], dtype=float),
        "gij_r": np.asarray(ion["gij_r"], dtype=float),
        "sij_k": np.asarray(ion["sij_k"], dtype=float),
        "q_k": np.asarray(ion["n_scr_k"], dtype=float),
        "vij_k": np.asarray(ion["vij_k"], dtype=float),
        "mu_species_ha": mu_species,
        "mu_common_ha": np.asarray(float(np.mean(mu_species))),
        "root_residual_initial_ha": np.asarray(float(meta["mu_residual_max_ha"])),
        "root_residual_final_ha": np.asarray(float(meta["final_mu_residual_max_ha"])),
        "zbar_partition": np.asarray(ion["zbar_partition"], dtype=float),
        "zbar_qoz": np.asarray(ion["zbar_qoz"], dtype=float),
        "zbar_aa_ws": np.asarray(ion["zbar_aa_ws"], dtype=float),
        "q_scr_native_raw": np.asarray(charge["q_scr_native_raw"], dtype=float),
        "q_scr_dst_raw": np.asarray(charge["q_scr_dst_raw"], dtype=float),
        "q_scr_dst_used": np.asarray(charge["q_scr_dst_used"], dtype=float),
        "q_scr_scale_factor": np.asarray(charge["scale_factor"], dtype=float),
        "hnc_output_residual": np.asarray(float(ion["hnc_output_residual"])),
        "hnc_closure_mismatch": np.asarray(float(ion["closure_transform_max_abs"])),
        "hnc_s_min": np.asarray(float(ion["hnc_s_min"])),
        "hnc_s_max": np.asarray(float(ion["hnc_s_max"])),
        "producer_elapsed_s": np.asarray(float(elapsed_s)),
    }
    if any(value.dtype.hasobject for value in arrays.values()):
        raise TypeError("Gallery archives cannot contain object arrays.")
    return arrays


def calculate_with_otter() -> dict[str, np.ndarray]:
    """Run and save the complete calculation defined above."""
    started = time.perf_counter()
    workflow = solve_plasma_workflow(workflow_config())
    elapsed_s = time.perf_counter() - started
    arrays = result_arrays(workflow, elapsed_s)
    RECOMPUTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RECOMPUTED_PATH, **arrays)
    print(f"[saved] {RECOMPUTED_PATH}")
    return arrays


if __name__ == "__main__":
    calculate_with_otter()
