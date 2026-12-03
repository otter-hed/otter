"""Produce compact Schörner benchmark archives from the gallery solver."""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
from typing import Any

import numpy as np

from benchmarks.runners.gallery import plot_schorner_et_al_2022_al_sii as gallery
from benchmarks.runners.gallery.plot_schorner_et_al_2022_al_sii import (
    BENCHMARK_ID,
    CANDIDATE_DIR,
    MD_SETTINGS,
    OUTPUT_DIR,
    RUN_SAME_POTENTIAL_MD,
    SCHEMA,
    STATES,
    XC_MODELS,
    add_same_potential_md,
    case_id,
    load_reference_curves,
    run_same_potential_md,
)
from otter import __version__ as otter_version
from otter.electronic import FullExternalConfig
from otter.io import save_npz_atomic
from otter.io.files import sha256_file
from otter.literature import citation_keys_for_xc_model

__all__ = [
    "CANDIDATE_DIR", "OUTPUT_DIR", "case_id", "load_reference_curves",
    "pack_result", "run_same_potential_md", "save_candidates",
]


def pack_result(
    hnc_workflow: dict[str, Any],
    vmhnc_workflow: dict[str, Any],
    state: dict[str, Any],
    xc: dict[str, str],
    hnc_elapsed_s: float,
    vmhnc_elapsed_s: float,
) -> dict[str, np.ndarray]:
    """Store HNC and VMHNC from one shared IS electronic/QOZ potential."""
    xc_model = xc["xc_model"]
    xc_provenance = hnc_workflow["electronic"]["species"][0]["result"]["xc_provenance"]
    payload = {
        "schema_version": np.asarray(SCHEMA),
        "storage_profile": np.asarray("benchmark_analysis"),
        "state_id": np.asarray(case_id(state, xc)),
        "thermodynamic_state_id": np.asarray(str(state["state_id"])),
        "element": np.asarray("Al"),
        "rho_g_cc": np.asarray(float(state["rho_g_cc"])),
        "te_ev": np.asarray(float(state["te_ev"])),
        "ti_ev": np.asarray(float(state["ti_ev"])),
        "structure_model": np.asarray("IS"),
        "xc_model": np.asarray(xc_model),
        "xc_label": np.asarray(str(xc["label"])),
        "xc_provenance_json": np.asarray(
            json.dumps(xc_provenance, sort_keys=True, separators=(",", ":"))
        ),
        "producer_elapsed_s": np.asarray(hnc_elapsed_s + vmhnc_elapsed_s),
        "hnc_elapsed_s": np.asarray(hnc_elapsed_s),
        "vmhnc_elapsed_s": np.asarray(vmhnc_elapsed_s),
        **gallery.structure_curves(hnc_workflow, vmhnc_workflow, state, xc),
    }
    metadata = {
        "schema_version": "otter_compact_archive_metadata_v1",
        "archive_role": "project_generated_example_or_benchmark_baseline",
        "archive_schema_version": SCHEMA,
        "package_id": BENCHMARK_ID,
        "configuration": {
            "elements": ["Al"],
            "structure_model": "IS",
            "temperature_ev": float(state["te_ev"]),
            "ion_temperature_ev": float(state["ti_ev"]),
            "rho_g_cc": float(state["rho_g_cc"]),
            "xc_model": xc_model,
            "ionic_closures": ["HNC", "Rosenfeld--Ashcroft VMHNC"],
            "electronic_state_reused_between_closures": True,
            "continuum_workers_per_case": FullExternalConfig.cont_n_jobs,
            "hnc_tolerance": hnc_workflow["configuration"]["hnc_tol"],
            "hnc_transform_closure_tolerance": hnc_workflow["ion"]["closure_transform_tol"],
            "vmhnc_eta_tolerance": vmhnc_workflow["configuration"]["vmhnc_eta_tol"],
        },
        "state": {
            "state_id": case_id(state, xc),
            "thermodynamic_state_id": str(state["state_id"]),
            "element": "Al",
            "rho_g_cc": float(state["rho_g_cc"]),
            "te_ev": float(state["te_ev"]),
            "ti_ev": float(state["ti_ev"]),
            "xc_model": xc_model,
            "xc_label": str(xc["label"]),
        },
        "producer": {
            "project": "Otter",
            "version": otter_version,
            "script_relative_path": Path(gallery.__file__).resolve().relative_to(Path(__file__).resolve().parents[2]).as_posix(),
            "script_sha256": sha256_file(Path(gallery.__file__)),
            "runner_sha256": sha256_file(Path(__file__)),
        },
        "citation_keys": [
            "SchornerEtAl2022",
            "RosenfeldAshcroft1979",
            "Faussurier2004",
            "ThompsonEtAl2022",
            *citation_keys_for_xc_model(xc_model),
        ],
        "convergence": {
            "aa_stage2_converged": True,
            "aa_ext_converged": True,
            "threshold_state_status": str(payload["threshold_state_status"].item()),
            "hnc_output_residual": float(payload["hnc_output_residual"]),
            "hnc_closure_transform_max_abs": float(payload["closure_transform_max_abs"]),
            "vmhnc_output_residual": float(payload["vmhnc_hnc_output_residual"]),
            "vmhnc_closure_transform_max_abs": float(
                payload["vmhnc_closure_transform_max_abs"]
            ),
            "vmhnc_variational_residual": float(
                payload["vmhnc_variational_residual"]
            ),
        },
        "fields": sorted(payload),
    }
    payload["metadata_json"] = np.asarray(
        json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    )
    return payload


def _refresh_metadata(payload: dict[str, np.ndarray], *, md_settings) -> None:
    """Record MD diagnostics and the final portable field inventory."""
    metadata = json.loads(str(payload["metadata_json"].item()))
    md_enabled = "md_sii_k" in payload
    metadata["configuration"]["same_potential_md"] = {
        "enabled": md_enabled,
        "atoms": 4 * md_settings["cells_per_axis"] ** 3,
        "ensemble_sequence": "NVT->NVE",
        "timestep_omega_p_inv": md_settings["timestep_omega_p_inv"],
        "equilibration_omega_p_inv": md_settings["equilibration_omega_p_inv"],
        "production_omega_p_inv": md_settings["production_omega_p_inv"],
        "rdf_bins": md_settings["rdf_bins"],
        "trajectory_frames": (
            int(payload["md_trajectory_frames"]) if md_enabled else None
        ),
        "sii_estimator": "complete periodic reciprocal-shell average",
        "reciprocal_vectors_per_bin": "all available half-space modes",
        "uncertainty": "SEM across shell-averaged saved production frames",
    }
    if md_enabled:
        metadata["convergence"]["md_nve_relative_energy_drift"] = float(
            payload["md_nve_relative_energy_drift"]
        )
    metadata["fields"] = sorted(key for key in payload if key != "metadata_json")
    payload["metadata_json"] = np.asarray(
        json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    )


def save_candidates(
    states: dict[str, dict[str, np.ndarray]],
    *,
    run_same_potential_md,
    xc_models,
    md_settings,
) -> None:
    """Write the complete unreviewed candidate package and its checksums."""
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for identifier, source in sorted(states.items()):
        payload = dict(source)
        for key in (
            "r_bohr",
            "gii_r",
            "vmhnc_r_bohr",
            "vmhnc_gii_r",
            "vmhnc_k_bohr_inv",
            "vii_r_ha",
            "ion_density_bohr3",
            "md_r_bohr",
            "md_gii_r",
            "md_gii_block_sem",
        ):
            payload.pop(key, None)
        _refresh_metadata(payload, md_settings=md_settings)
        path = CANDIDATE_DIR / f"{identifier}.npz"
        save_npz_atomic(path, payload)
        records.append(
            {
                "state_id": identifier,
                "status": "candidate_unreviewed",
                "baseline_file": path.name,
                "baseline_sha256": sha256_file(path),
                "zbar_partition": float(payload["zbar_partition"]),
                "hnc_output_residual": float(payload["hnc_output_residual"]),
                "vmhnc_output_residual": float(payload["vmhnc_hnc_output_residual"]),
                "vmhnc_eta": float(payload["vmhnc_eta"]),
                "vmhnc_variational_residual": float(
                    payload["vmhnc_variational_residual"]
                ),
                "same_potential_md": "md_sii_k" in payload,
                **(
                    {
                        "md_nve_relative_energy_drift": float(
                            payload["md_nve_relative_energy_drift"]
                        )
                    }
                    if "md_nve_relative_energy_drift" in payload
                    else {}
                ),
            }
        )
        print(f"[candidate] {path}")
    manifest = {
        "schema_version": "otter_candidate_manifest_v1",
        "benchmark_id": BENCHMARK_ID,
        "producer": {
            "project": "Otter",
            "project_version": otter_version,
            "script_relative_path": Path(gallery.__file__).resolve().relative_to(Path(__file__).resolve().parents[2]).as_posix(),
            "script_sha256": sha256_file(Path(gallery.__file__)),
            "runner_sha256": sha256_file(Path(__file__)),
        },
        "configuration": {
            "structure_model": "IS",
            "xc_models": [str(item["xc_model"]) for item in xc_models],
            "ionic_closures": ["HNC", "Rosenfeld--Ashcroft VMHNC"],
            "electronic_state_reused_between_closures": True,
            "same_potential_md": {
                "enabled": bool(run_same_potential_md),
                "atoms": 4 * md_settings["cells_per_axis"] ** 3,
                "ensemble_sequence": "NVT->NVE",
                "timestep_omega_p_inv": md_settings["timestep_omega_p_inv"],
                "equilibration_omega_p_inv": md_settings["equilibration_omega_p_inv"],
                "production_omega_p_inv": md_settings["production_omega_p_inv"],
                "trajectory_blocks": 20,
                "sii_estimator": "complete periodic reciprocal-shell average",
                "radial_bin_width_angstrom_inv": (
                    md_settings["k_bin_width_angstrom_inv"]
                ),
                "reciprocal_vectors_per_bin": "all available half-space modes",
                "uncertainty": ("SEM across shell-averaged saved production frames"),
            },
        },
        "states": records,
    }
    (CANDIDATE_DIR / "candidate_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main():
    """Calculate all state/XC closures and same-potential MD cases."""
    solved: dict[str, dict[str, np.ndarray]] = {}
    failures: dict[str, str] = {}
    cases = [(state, xc) for state in STATES for xc in XC_MODELS]
    for state, xc in cases:
        try:
            hnc, vmhnc, th, tv = gallery.solve_case(state, xc)
            identifier = case_id(state, xc)
            payload = pack_result(hnc, vmhnc, state, xc, th, tv)
        except Exception as exc:
            failures[case_id(state, xc)] = f"{type(exc).__name__}: {exc}"
            continue
        solved[identifier] = payload
        print(f"[computed closures] {identifier}")
    if RUN_SAME_POTENTIAL_MD and not failures:
        add_same_potential_md(solved)
    # Preserve successful closures even if a different state/XC failed.
    save_candidates(
        solved,
        run_same_potential_md=RUN_SAME_POTENTIAL_MD,
        xc_models=XC_MODELS,
        md_settings=MD_SETTINGS,
    )
    (CANDIDATE_DIR / "failures.json").write_text(json.dumps(failures, indent=2))
    if failures:
        raise RuntimeError(f"Schörner state/XC failures: {failures}")
    gallery.plot_results(solved)


if __name__ == "__main__":
    main()
