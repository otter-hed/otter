"""Reference data and reproduction routines for the johnson et al 2025 two temperature al comparison."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from otter.electronic.full_external import FullExternalConfig
from otter.io.files import sha256_file

BENCHMARK_ID = "johnson_et_al_2025_two_temperature_al"
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "benchmarks" / "outputs" / BENCHMARK_ID
CANDIDATE_DIR = OUTPUT_DIR / "gallery_recomputed"
SCRIPT_PATH = ROOT / "benchmarks/runners/gallery/plot_johnson_et_al_2025_two_temperature_al.py"


def _pack_structure_result(
    workflow: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Retain the checked electronic and ionic fields used by the archive."""
    electronic = workflow["electronic"]["species"][0]["result"]
    ion = workflow["ion"]
    r = np.asarray(ion["r"], dtype=float)
    k = np.asarray(ion["k"], dtype=float)
    r_electronic = np.asarray(electronic["r"], dtype=float)
    r_mask = r <= workflow["configuration"]["state_r_max_bohr"]
    k_mask = k <= workflow["configuration"]["state_k_max_bohr_inv"]
    return {
        "r_bohr": r[r_mask],
        "gii_r": np.asarray(ion["gij_r"][0, 0], dtype=float)[r_mask],
        "vii_r_ha": np.asarray(ion["vii_r"], dtype=float)[r_mask],
        "k_bohr_inv": k[k_mask],
        "sii_k": np.asarray(ion["sij_k"][0, 0], dtype=float)[k_mask],
        "ion_density_bohr3": np.asarray(np.asarray(ion["n_i"]).item()),
        "mu_ha": np.asarray(float(electronic["mu"])),
        "r_ws_bohr": np.asarray(float(electronic["r_ws"])),
        "zbar_partition": np.asarray(np.asarray(ion["zbar_partition"]).item()),
        "bound_charge": np.asarray(
            4.0
            * np.pi
            * np.trapezoid(
                np.asarray(electronic["n_bound"], dtype=float) * r_electronic**2,
                r_electronic,
            )
        ),
        "hnc_solver_path": np.asarray(str(ion["hnc_solver_path"])),
        "hnc_fallback_used": np.asarray(bool(ion["hnc_fallback_used"])),
        "hnc_primary_best_residual": np.asarray(
            float(ion["hnc_primary_best_residual"])
        ),
        "hnc_best_residual": np.asarray(float(ion["hnc_output_residual"])),
        "hnc_s_min": np.asarray(float(ion["hnc_s_min"])),
        "hnc_closure_mismatch": np.asarray(float(ion["closure_transform_max_abs"])),
        "hnc_bridge_model": np.asarray(str(ion["hnc_bridge_model"])),
    }


def pack_result(
    hnc_workflow: dict[str, Any],
    vmhnc_workflow: dict[str, Any],
    state: dict[str, Any],
    hnc_elapsed_s: float,
    vmhnc_elapsed_s: float,
    *,
    run_same_potential_md,
    workflow_config,
) -> dict[str, np.ndarray]:
    """Store paired HNC/VMHNC closures from one IS electronic result."""
    hnc = _pack_structure_result(hnc_workflow)
    vmhnc = _pack_structure_result(vmhnc_workflow)
    vmhnc_ion = dict(vmhnc_workflow["ion"])
    if str(hnc["hnc_bridge_model"].item()) != "none":
        raise RuntimeError("The ordinary-HNC curve unexpectedly used a bridge.")
    if str(vmhnc["hnc_bridge_model"].item()) != "rosenfeld_ashcroft":
        raise RuntimeError("The VMHNC curve did not use Rosenfeld--Ashcroft.")
    if not np.isclose(
        float(hnc["mu_ha"]),
        float(vmhnc["mu_ha"]),
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise RuntimeError("HNC and VMHNC did not reuse the same IS electronic state.")

    payload = {
        "schema_version": np.asarray("otter_johnson_2025_al_v3"),
        "storage_profile": np.asarray("benchmark_analysis"),
        "state_id": np.asarray(str(state["state_id"])),
        "rho_g_cc": np.asarray(hnc_workflow["rho_g_cc"]),
        "te_ev": np.asarray(float(state["te_ev"])),
        "ti_ev": np.asarray(hnc_workflow["ion_temperature_ev"]),
        "paper_panel": np.asarray(str(state["panel"])),
        "structure_model": np.asarray("IS"),
        "producer_elapsed_s": np.asarray(float(hnc_elapsed_s + vmhnc_elapsed_s)),
        "hnc_elapsed_s": np.asarray(float(hnc_elapsed_s)),
        "vmhnc_elapsed_s": np.asarray(float(vmhnc_elapsed_s)),
        **hnc,
        **{
            f"vmhnc_{key}": value
            for key, value in vmhnc.items()
            if key
            in {
                "gii_r",
                "hnc_solver_path",
                "hnc_fallback_used",
                "hnc_primary_best_residual",
                "hnc_best_residual",
                "hnc_s_min",
                "hnc_closure_mismatch",
                "hnc_bridge_model",
            }
        },
        "vmhnc_eta": np.asarray(float(vmhnc_ion["vmhnc_eta"])),
        "vmhnc_sigma_bohr": np.asarray(float(vmhnc_ion["vmhnc_sigma_bohr"])),
        "vmhnc_variational_residual": np.asarray(
            float(vmhnc_ion["vmhnc_variational_residual"])
        ),
    }
    metadata = {
        "archive_role": "project_generated_example_or_benchmark_baseline",
        "archive_schema_version": "otter_johnson_2025_al_v3",
        "configuration": dict(hnc_workflow["configuration"]),
        "citation_keys": list(
            workflow_config(state, bridge_model="vmhnc").citation_keys
        )
        + (["ThompsonEtAl2022"] if run_same_potential_md else []),
        "closures": ["HNC", "Rosenfeld--Ashcroft VMHNC"],
        "electronic_state_reused_between_closures": True,
        "same_potential_md": {
            "enabled": bool(run_same_potential_md),
            "engine_citation_key": "ThompsonEtAl2022",
            "ensemble_sequence": "NVT->NVE",
        },
        "producer": producer_info(),
    }
    payload["metadata_json"] = np.asarray(
        json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    )
    return payload


def producer_info() -> dict[str, Any]:
    """Identify both the batch producer and the workflow it executes."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        head, dirty = None, None
    producer = Path(__file__).resolve()
    return {
        "script_relative_path": producer.relative_to(ROOT).as_posix(),
        "script_sha256": sha256_file(producer),
        "gallery_source_sha256": sha256_file(SCRIPT_PATH),
        "lammps_input_sha256": sha256_file(ROOT / "src/otter/data/reference_data/johnson_et_al_2025_two_temperature_al/johnson_al_rdf.in"),
        "git_commit": head,
        "worktree_dirty": dirty,
    }


def refresh_archive_metadata(
    payload: dict[str, np.ndarray], *, workflow_config
) -> None:
    """Bring a completed closure/MD payload onto the compact archive schema."""
    metadata = json.loads(str(payload["metadata_json"].item()))
    metadata["schema_version"] = "otter_compact_archive_metadata_v1"
    resolved = workflow_config({"te_ev": float(payload["te_ev"])}, bridge_model="rosenfeld_ashcroft")
    metadata["analysis_configuration"] = {
        "structure_model": "IS",
        "lfc_model": str(resolved.qoz_response_lfc_model),
        "ionic_closures": ["HNC", "Rosenfeld--Ashcroft VMHNC"],
        "same_potential_md": bool("md_gii_r" in payload),
        "hnc_tolerance": float(resolved.hnc_tol),
        "vmhnc_eta_tolerance": resolved.vmhnc_eta_tol,
    }
    metadata["state"] = {
        "state_id": str(payload["state_id"].item()),
        "element": "Al",
        "rho_g_cc": float(payload["rho_g_cc"]),
        "te_ev": float(payload["te_ev"]),
        "ti_ev": float(payload["ti_ev"]),
    }
    metadata["producer"]["project"] = "Otter"
    metadata["convergence"] = {
        "hnc_best_residual": float(payload["hnc_best_residual"]),
        "hnc_closure_mismatch": float(payload["hnc_closure_mismatch"]),
        "vmhnc_best_residual": float(payload["vmhnc_hnc_best_residual"]),
        "vmhnc_closure_mismatch": float(payload["vmhnc_hnc_closure_mismatch"]),
        "vmhnc_variational_residual": float(payload["vmhnc_variational_residual"]),
        "md_nve_relative_energy_drift": (
            float(payload["md_nve_relative_energy_drift"])
            if "md_nve_relative_energy_drift" in payload
            else None
        ),
    }
    metadata["fields"] = sorted(key for key in payload if key != "metadata_json")
    payload["metadata_json"] = np.asarray(
        json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    )


def save_candidates(
    states: dict[str, dict[str, np.ndarray]],
    failures: dict[str, str],
    *,
    run_same_potential_md,
    state_definitions,
    md_settings,
    workflow_config,
) -> None:
    """Write candidates and a manifest with real file hashes."""
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for definition in state_definitions:
        state_id = str(definition["state_id"])
        if state_id in failures:
            records.append(
                {
                    "state_id": state_id,
                    "status": "strict_calculation_rejected",
                    "baseline_file": None,
                    "baseline_sha256": None,
                    "reason": failures[state_id],
                }
            )
            continue
        payload = states[state_id]
        for key in (
            "k_bohr_inv",
            "sii_k",
            "vmhnc_k_bohr_inv",
            "vmhnc_sii_k",
            "vii_r_ha",
            "ion_density_bohr3",
            "md_k_bohr_inv",
            "md_sii_k",
            "md_sii_block_sem",
            "md_sii_vectors_per_bin",
        ):
            payload.pop(key, None)
        filename = f"{state_id}.npz"
        path = CANDIDATE_DIR / filename
        refresh_archive_metadata(
            payload, workflow_config=workflow_config
        )
        np.savez_compressed(path, **payload)
        record = {
            "state_id": state_id,
            "status": "candidate_unreviewed",
            "baseline_file": filename,
            "baseline_sha256": sha256_file(path),
            "structure_model": "IS",
            "ionic_closures": ["HNC", "Rosenfeld--Ashcroft VMHNC"],
            "zbar_partition": float(payload["zbar_partition"]),
            "vmhnc_eta": float(payload["vmhnc_eta"]),
            "vmhnc_variational_residual": float(payload["vmhnc_variational_residual"]),
            "same_potential_md": "md_gii_r" in payload,
        }
        records.append(record)
        print(f"[candidate] {path}")

    config = workflow_config(state_definitions[0], bridge_model="rosenfeld_ashcroft")
    candidate_manifest = {
        "schema_version": "otter_candidate_manifest_v1",
        "benchmark_id": BENCHMARK_ID,
        "producer": producer_info(),
        "configuration": {
            "aa_n_points": 4096,
            "qoz_n_points_before_padding": int(
                config.qoz_linear_n_points
            ),
            "continuum_workers_per_state": FullExternalConfig.cont_n_jobs,
            "lfc_model": str(
                config.qoz_response_lfc_model
            ),
            "hnc_tolerance": float(config.hnc_tol),
            "hnc_transform_closure_tolerance": config.hnc_closure_transform_tol,
            "hnc_primary_solver": "anderson",
            "hnc_fallback_solver": "newton_krylov",
            "hnc_potential_scales": [
                float(value)
                for value in config.hnc_potential_scales
            ],
            "hnc_adaptive_continuation": bool(
                config.hnc_adaptive_continuation
            ),
            "ionic_closures": ["HNC", "Rosenfeld--Ashcroft VMHNC"],
            "electronic_state_reused_between_closures": True,
            "vmhnc_points_per_diameter": int(
                config.vmhnc_points_per_diameter
            ),
            "vmhnc_eta_bounds": [
                float(value)
                for value in config.vmhnc_eta_bounds
            ],
            "vmhnc_eta_tolerance": float(
                config.vmhnc_eta_tol
            ),
            "same_potential_md": {
                "enabled": bool(run_same_potential_md),
                "atoms": 4 * md_settings["cells_per_axis"] ** 3,
                "ensemble_sequence": "NVT->NVE",
                "timestep_omega_p_inv": md_settings["timestep_omega_p_inv"],
                "equilibration_omega_p_inv": md_settings["equilibration_omega_p_inv"],
                "production_omega_p_inv": md_settings["production_omega_p_inv"],
                "rdf_bins": md_settings["rdf_bins"],
            },
        },
        "states": records,
    }
    (CANDIDATE_DIR / "candidate_manifest.json").write_text(
        json.dumps(candidate_manifest, indent=2) + "\n",
        encoding="utf-8",
    )



def main():
    from benchmarks.runners.gallery import (
        plot_johnson_et_al_2025_two_temperature_al as gallery,
    )

    if (gallery.ELEMENT, gallery.RHO_G_CC, gallery.TI_EV) != ("Al", 2.7, 1.0):
        raise ValueError("The Johnson archive requires Al at 2.7 g/cm³ and Ti = 1 eV.")
    solved, md, failures = gallery.solve_all_states()
    by_id = {state["state_id"]: state for state in gallery.STATES}
    states = {}
    for key, (hnc, vmhnc) in solved.items():
        states[key] = pack_result(
            hnc, vmhnc, by_id[key], hnc["runtime_s"], vmhnc["runtime_s"],
            run_same_potential_md=gallery.RUN_SAME_POTENTIAL_MD, workflow_config=gallery.workflow_config,
        )
        states[key].update(md.get(key, {}))
    save_candidates(states, failures, run_same_potential_md=gallery.RUN_SAME_POTENTIAL_MD,
                    state_definitions=gallery.STATES, md_settings=gallery.MD_SETTINGS,
                    workflow_config=gallery.workflow_config)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
