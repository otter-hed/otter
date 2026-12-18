"""Numerical checks used by the ion-structure benchmarks."""
from __future__ import annotations

import numpy as np

from otter._workflow_results import hnc_at_full_strength

# This is the existing library archive-test limit, not a new solver tolerance.
MAX_RAW_SCREENING_CHARGE_ERROR = 7.0e-3


def validate_screening_charge(ion: dict) -> None:
    """Reject a failed native-grid sum rule before publishing a curve.

    ``zbar_screening_integral_raw`` is the native electronic radial integral,
    not ``charge_fix.q_scr_raw`` on the remapped QOZ/DST lattice.
    """
    raw = np.asarray(ion["zbar_screening_integral_raw"]).item()
    target = np.asarray(ion["zbar_partition"]).item()
    error = abs(raw-target)
    if not np.isfinite(raw) or not np.isfinite(target) or error > MAX_RAW_SCREENING_CHARGE_ERROR:
        raise RuntimeError(
            f"Native screening-charge error {error:.6e} e exceeds the library "
            f"limit {MAX_RAW_SCREENING_CHARGE_ERROR:.6e} e; refine and validate "
            "the electronic calculation before publishing this state."
        )


def validated_single_species(workflow: dict) -> tuple[dict, dict]:
    """Reject unconverged electronic or HNC best-effort output."""
    electronic = workflow["electronic"]["species"][0]["result"]
    ion = dict(workflow["ion"])
    if electronic.get("stage2_converged") is not True:
        raise RuntimeError("Full average-atom stage 2 did not converge.")
    if dict(electronic.get("ext_status", {})).get("converged") is not True:
        raise RuntimeError("External fixed-mu average atom did not converge.")
    if str(electronic.get("threshold_state_status", "")).lower() == "unresolved":
        raise RuntimeError("The threshold-state representation is unresolved.")
    if ion.get("hnc_converged") is not True:
        raise RuntimeError("HNC did not reach a physical fixed point.")
    resolved = dict(workflow["configuration"])
    if not 0.0 <= float(ion["hnc_output_residual"]) <= float(resolved["hnc_tol"]):
        raise RuntimeError("HNC residual exceeds the configured tolerance.")
    closure_tol = float(ion["closure_transform_tol"])
    if not 0.0 <= float(ion["closure_transform_max_abs"]) <= closure_tol:
        raise RuntimeError("The g/S transform-closure audit failed.")
    return electronic, ion


def validated_mixture(
    workflow: dict,
    *, species_symbols, hnc_closure_tol, hnc_tol, mu_e_tol_ha) -> tuple[dict, dict]:
    """Reject unconverged common-mu, AA, external-AA, or HNC output."""
    if str(workflow["electronic"]["kind"]) != "mixture":
        raise RuntimeError("Expected a mixture workflow result.")
    electronic = dict(workflow["electronic"]["result"])
    meta = dict(electronic.get("meta", {}))
    if not bool(meta.get("root_success", False)):
        raise RuntimeError("The common-mu root did not converge.")
    if not 0.0 <= float(meta.get("mu_residual_max_ha", np.inf)) <= mu_e_tol_ha:
        raise RuntimeError("The common-mu residual exceeds tolerance.")
    if not bool(meta.get("final_mu_root_success", False)):
        raise RuntimeError("The full+external rerun lost common-mu closure.")
    if not 0.0 <= float(meta.get("final_mu_residual_max_ha", np.inf)) <= mu_e_tol_ha:
        raise RuntimeError("The final common-mu residual exceeds tolerance.")

    species = [dict(entry) for entry in electronic["species"]]
    if tuple(str(entry["element"]) for entry in species) != tuple(species_symbols):
        raise RuntimeError("Unexpected species order in the mixture result.")
    for entry in species:
        symbol = str(entry["element"])
        result = dict(entry["result"])
        if result.get("stage2_converged") is not True:
            raise RuntimeError(f"{symbol}: full AA stage 2 did not converge.")
        if str(result.get("threshold_state_status", "")).lower() == "unresolved":
            raise RuntimeError(f"{symbol}: unresolved threshold state.")
        if dict(result.get("ext_status", {})).get("converged") is not True:
            raise RuntimeError(f"{symbol}: external AA did not converge.")

    ion = dict(workflow["ion"])
    if ion.get("hnc_converged") is not True or not hnc_at_full_strength(ion):
        raise RuntimeError("The mixture HNC did not reach a physical root.")
    if not 0.0 <= float(ion["hnc_output_residual"]) <= hnc_tol:
        raise RuntimeError("The mixture HNC residual exceeds tolerance.")
    if not 0.0 <= float(ion["closure_transform_max_abs"]) <= hnc_closure_tol:
        raise RuntimeError("The mixture g/S transform-closure audit failed.")
    return electronic, ion
