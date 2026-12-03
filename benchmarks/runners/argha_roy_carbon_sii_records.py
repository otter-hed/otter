"""Produce the Argha Roy comparison records and report rejected states."""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

import numpy as np

from benchmarks.runners.gallery import plot_argha_roy_carbon_sii as gallery
from benchmarks.runners.gallery.plot_argha_roy_carbon_sii import (
    STATES,
    load_reference,
    state_id,
)
from otter.io import save_npz_atomic
from otter.ionic.validation import validated_single_species

OUTPUT_DIR = gallery.OUTPUT_DIR / "gallery_recomputed"
SCHEMA = "otter_argha_roy_carbon_sii_state_v1"


__all__ = ["load_reference", "state_id"]


def record_state(state):
    workflow, elapsed_s = gallery.solve_state(state)
    config = workflow["configuration"]
    identifier = state["state_id"]
    electronic, ion = validated_single_species(workflow)
    resolved = dict(workflow["configuration"])
    k = np.asarray(ion["k"], dtype=float)
    mask = k <= config["state_k_max_bohr_inv"]
    signature = {
        "state": state,
        "structure_model": "IS",
        "resolved_configuration": resolved,
    }
    payload = {
        "schema_version": np.asarray(SCHEMA),
        "storage_profile": np.asarray("benchmark_analysis"),
        "state_id": np.asarray(str(state["state_id"])),
        "element": np.asarray(str(state["element"])),
        "rho_g_cc": np.asarray(float(state["rho_g_cc"])),
        "te_ev": np.asarray(float(state["te_ev"])),
        "ti_ev": np.asarray(float(state["ti_ev"])),
        "producer_signature_json": np.asarray(
            json.dumps(signature, sort_keys=True, separators=(",", ":"))
        ),
        "producer_elapsed_s": np.asarray(float(elapsed_s)),
        "mu_ha": np.asarray(float(electronic["mu"])),
        "zbar_aa": np.asarray(float(electronic["zbar"])),
        "zbar_partition": np.asarray(np.asarray(ion["zbar_partition"]).item()),
        "threshold_state_status": np.asarray(
            str(electronic.get("threshold_state_status", "none"))
        ),
        "threshold_state_representation": np.asarray(
            str(electronic.get("threshold_state_representation", "none"))
        ),
        "shallowest_bound_energy_ha": np.asarray(
            float(electronic.get("shallowest_bound_energy_ha", np.nan))
        ),
        "bound_zero_tail_finite_wall_energy_ha": np.asarray(
            float(electronic.get("bound_zero_tail_finite_wall_energy_ha", np.nan))
        ),
        "bound_zero_tail_matched_energy_ha": np.asarray(
            float(electronic.get("bound_zero_tail_matched_energy_ha", np.nan))
        ),
        "bound_zero_tail_exterior_probability": np.asarray(
            float(electronic.get("bound_zero_tail_exterior_probability", np.nan))
        ),
        "k_bohr_inv": k[mask],
        "sii_k": np.asarray(ion["sij_k"][0, 0], dtype=float)[mask],
        "hnc_output_residual": np.asarray(float(ion["hnc_output_residual"])),
        "closure_transform_max_abs": np.asarray(
            float(ion["closure_transform_max_abs"])
        ),
    }
    return identifier, payload


def main():
    """Calculate the temperature grid and record rejected states.

    Strictly rejected states are recorded as diagnostics.  The benchmark is
    accepted only when all five displayed temperatures pass every gate.
    """
    loaded: dict[str, dict[str, np.ndarray]] = {}
    failures: list[str] = []
    for state in STATES:
        try:
            identifier, payload = record_state(state)
        except Exception as exc:
            message = f"{state['state_id']}: {exc}"
            failures.append(message)
            print(f"[rejected] {message}")
            continue
        loaded[identifier] = payload

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for identifier, payload in loaded.items():
        path = OUTPUT_DIR / f"{identifier}.npz"
        save_npz_atomic(path, payload)
        print(f"[saved] {path}")
    rejection_path = OUTPUT_DIR / "rejections.json"
    rejection_path.write_text(
        json.dumps(
            {
                "schema_version": "otter_strict_rejections_v1",
                "failures": failures,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[saved] {rejection_path}")

    required = {state["state_id"] for state in STATES}
    missing_required = sorted(required.difference(loaded))
    if missing_required:
        detail = "\n- ".join(failures) if failures else "no error captured"
        raise RuntimeError(
            "A reviewed comparison state failed the strict live calculation: "
            f"{missing_required}.\n- {detail}"
        )
    gallery.plot_results(loaded)


if __name__ == "__main__":
    main()
