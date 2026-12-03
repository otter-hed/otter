"""Reference data and reproduction routines for the starrett saumon 2013 electronic comparison."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any
import numpy as np
from otter.io.files import sha256_file
from otter.data.helpers import ion_level_weight


BENCHMARK_ID = "starrett_saumon_2013_electronic"
SCHEMA = "otter_starrett_saumon_2013_electronic_v2"
STRUCTURE_LABELS = ("is", "sc")
LEVEL_LABELS = ("1s", "2s", "2p", "3s")
ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from benchmarks.runners.gallery.plot_starrett_saumon_2013_electronic import (
    SC_CONTROLS, load_reference_tables, solve_pair, state_definitions, workflow_config,
)

def benchmark_states():
    states = state_definitions()
    for state in states:
        rho = f"{state['rho_g_cc']:g}"
        if state["element"] == "Al":
            rho = rho.replace(".", "p")
        state["state_id"] = (f"{state['element'].lower()}_rho{rho}_"
                             f"te{state['temperature_ev']:g}_{state['electronic_model']}")
    return states


STATES = benchmark_states()


def level_label(l_value: int, radial_index: int) -> str:
    """Convert stored angular/radial indices to a spectroscopic label."""
    letters = "spdfgh"
    return f"{radial_index + l_value}{letters[l_value]}"


def reduce_electronic(
    result: dict[str, Any], *, electronic_model: str
) -> dict[str, Any]:
    """Apply convergence gates and retain compact electronic diagnostics."""
    if result.get("stage2_converged") is not True:
        raise RuntimeError("full average-atom stage 2 did not converge")
    threshold = str(result.get("threshold_state_status", "none")).lower()
    if threshold == "unresolved":
        raise RuntimeError("threshold-state representation is unresolved")

    n_i = float(dict(result["meta"])["n_i_bohr3"])
    zstar = float(result["n0"]) / n_i
    zbar = float(result["zbar_partition"])
    if not np.all(np.isfinite((n_i, zstar, zbar))):
        raise RuntimeError("full AA returned a non-finite ionization diagnostic")

    energies = np.full(len(LEVEL_LABELS), np.nan)
    weights = np.full(len(LEVEL_LABELS), np.nan)
    gamma = float(
        result.get(
            "ion_gamma",
            dict(result.get("meta", {})).get("ion_gamma_final", np.nan),
        )
    )
    if str(electronic_model) != "tf":
        energy_table = np.asarray(result["bound_energy_ha"], dtype=float)
        weight_table = np.asarray(result["bound_m"], dtype=float)
        l_values = np.asarray(result["bound_l_list"], dtype=int)
        n_indices = np.asarray(result["bound_n_index"], dtype=int)
        for l_row, l_value in enumerate(l_values):
            for column, radial_index in enumerate(n_indices):
                label = level_label(int(l_value), int(radial_index))
                if label not in LEVEL_LABELS:
                    continue
                energy = float(energy_table[l_row, column])
                if not np.isfinite(energy) or energy >= 0.0:
                    continue
                index = LEVEL_LABELS.index(label)
                energies[index] = energy
                weights[index] = float(weight_table[l_row, column])
                expected = ion_level_weight(energy, gamma)
                if not np.isclose(weights[index], expected, atol=2.0e-13):
                    raise RuntimeError(f"stored M(E) is inconsistent for {label}")

    history = list(result.get("history", ()))
    final_error = float(history[-1].get("err", np.nan)) if history else np.nan
    return {
        "n_i_bohr3": n_i,
        "r_ws_bohr": float(result["r_ws"]),
        "zstar": zstar,
        "zbar_partition": zbar,
        "ion_gamma_ha": gamma,
        "level_energy_ha": energies,
        "level_m": weights,
        "stage2_error": final_error,
        "stage2_iters": int(result.get("stage2_iters", len(history))),
        "threshold_state_status": threshold,
    }


def electronic_result(workflow: dict[str, Any]) -> dict[str, Any]:
    """Return the single-species full+external result from one workflow."""
    if str(workflow["electronic"]["kind"]) != "single_species":
        raise ValueError("This benchmark expects one species per workflow.")
    return workflow["electronic"]["species"][0]["result"]


def pack_rows(
    rows: list[dict[str, Any]], *, sc_controls, state_definitions, workflow_config
) -> dict[str, np.ndarray]:
    """Pack ordered IS/SC rows into one pickle-free portable archive."""
    by_id = {str(row["state_id"]): row for row in rows}
    ordered = [by_id[str(state["state_id"])] for state in state_definitions]
    archive: dict[str, np.ndarray] = {
        "schema_version": np.asarray(SCHEMA),
        "storage_profile": np.asarray("electronic_summary"),
        "structure_labels": np.asarray(STRUCTURE_LABELS),
        "level_labels": np.asarray(LEVEL_LABELS),
    }
    for field in (
        "state_id",
        "element",
        "electronic_model",
        "rho_g_cc",
        "temperature_ev",
        "is_elapsed_s",
        "sc_extension_elapsed_s",
        "sc_converged",
        "sc_iterations",
        "fixed_is_mu_ha",
        "sc_max_g_change",
        "sc_v_corr_residual_ha",
        "sc_inner_full_refined",
    ):
        archive[field] = np.asarray([row[field] for row in ordered])
    for field in (
        "n_i_bohr3",
        "r_ws_bohr",
        "zstar",
        "zbar_partition",
        "ion_gamma_ha",
        "stage2_error",
        "stage2_iters",
        "threshold_state_status",
    ):
        archive[field] = np.asarray(
            [
                [row[structure][field] for structure in STRUCTURE_LABELS]
                for row in ordered
            ]
        )
    for field in ("level_energy_ha", "level_m"):
        archive[field] = np.asarray(
            [
                [row[structure][field] for structure in STRUCTURE_LABELS]
                for row in ordered
            ],
            dtype=float,
        )
    return add_archive_metadata(
        archive,
        sc_controls=sc_controls,
        state_definitions=state_definitions,
        workflow_config=workflow_config,
    )


def add_archive_metadata(
    arrays: dict[str, np.ndarray], *, sc_controls, state_definitions, workflow_config
) -> dict[str, np.ndarray]:
    """Attach the compact provenance block required of accepted baselines."""
    archive = {
        key: np.asarray(value)
        for key, value in arrays.items()
        if key != "metadata_json"
    }
    state_count = int(np.asarray(archive["state_id"]).size)
    metadata = {
        "schema_version": "otter_compact_archive_metadata_v1",
        "configuration": {
            "scope": "is_and_experimental_sc_feedback",
            "aa_n_points": 4096,
            "bound_energy_cut_mode": "zero",
            "aa_input_overrides_by_state": {
                state["state_id"]: workflow_config(state).aa_overrides
                for state in state_definitions
            },
            "ion_gamma_mode": "scattering",
            "al_electronic_model": "qm",
            "fe_electronic_model": "tf",
            "fe_mu_bounds_ha": [-2000.0, 200.0],
            "sc_max_outer": int(sc_controls.max_outer),
            "sc_g_tol": float(sc_controls.g_tol),
            "sc_v_corr_tol_ha": float(sc_controls.v_corr_tol),
            "sc_v_corr_mix": float(sc_controls.v_corr_mix),
            "sc_fixed_is_mu": True,
            "sc_inner_full_tol_scale": sc_controls.inner_full_tol_scale,
            "sc_potential_convergence_metric": "unmixed_current_output_minus_used_input",
        },
        "state": {"benchmark_id": BENCHMARK_ID, "count": state_count},
        "producer": {
            "project": "Otter",
            "script_relative_path": (
                "benchmarks/runners/starrett_saumon_2013_electronic_records.py"
            ),
        },
        "citation_keys": ["StarrettSaumon2013", "StarrettSaumon2014"],
        "convergence": {
            "accepted_state_pairs": state_count,
            "failed_state_pairs": 0,
            "is_stage2_converged": True,
            "sc_feedback_converged": True,
        },
        "fields": sorted(archive),
        "units": {
            "rho_g_cc": "g cm^-3",
            "temperature_ev": "eV",
            "n_i_bohr3": "Bohr^-3",
            "r_ws_bohr": "Bohr",
            "ion_gamma_ha": "Hartree",
            "level_energy_ha": "Hartree",
        },
    }
    archive["metadata_json"] = np.asarray(
        json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    )
    return archive


def git_head() -> str:
    """Return the producing revision when Git metadata is available."""
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unknown"


def validate_archive(state: dict[str, np.ndarray], *, state_definitions) -> None:
    """Validate state order, IS/SC dimensions, and accepted diagnostics."""
    if str(state["schema_version"].item()) != SCHEMA:
        raise ValueError("Unsupported electronic benchmark schema.")
    expected_ids = np.asarray([str(item["state_id"]) for item in state_definitions])
    if not np.array_equal(np.asarray(state["state_id"], dtype=str), expected_ids):
        raise ValueError("Electronic benchmark state order changed.")
    if not np.array_equal(
        np.asarray(state["structure_labels"], dtype=str), STRUCTURE_LABELS
    ):
        raise ValueError("Electronic benchmark structure order changed.")
    if np.asarray(state["level_energy_ha"]).shape != (len(state_definitions), 2, 4):
        raise ValueError("Malformed bound-level table.")
    for field in ("n_i_bohr3", "r_ws_bohr", "zstar", "zbar_partition"):
        values = np.asarray(state[field], dtype=float)
        if values.shape != (len(state_definitions), 2) or not np.all(
            np.isfinite(values)
        ):
            raise ValueError(f"Malformed or non-finite accepted field: {field}.")
    if not np.all(np.asarray(state["sc_converged"], dtype=bool)):
        raise ValueError("The accepted archive contains unconverged SC feedback.")


OUTPUT_DIR = ROOT / "benchmarks" / "outputs" / BENCHMARK_ID
CANDIDATE_PATH = OUTPUT_DIR / "electronic_states.npz"
CANDIDATE_MANIFEST = OUTPUT_DIR / "manifest.json"


def producer_source() -> dict[str, Any]:
    """Identify the actual script, without inventing a notebook source hash."""
    source = globals().get("__file__")
    path = Path(source).resolve() if source is not None else None
    return {
        "execution_mode": "script" if path is not None else "interactive",
        "script_filename": path.name if path is not None else None,
        "script_relative_path": path.relative_to(ROOT).as_posix()
        if path is not None and path.is_relative_to(ROOT) else None,
        "script_sha256_current": sha256_file(path) if path is not None else None,
    }


def solve_state(state: dict[str, Any]) -> dict[str, Any]:
    """Solve one IS workflow and continue it to experimental SC feedback."""
    is_workflow, sc_workflow, is_elapsed_s, sc_extension_elapsed_s = solve_pair(
        workflow_config(state)
    )
    feedback = dict(sc_workflow["sc_feedback"])
    return {
        **state,
        "is": reduce_electronic(
            electronic_result(is_workflow),
            electronic_model=str(state["electronic_model"]),
        ),
        "sc": reduce_electronic(
            electronic_result(sc_workflow),
            electronic_model=str(state["electronic_model"]),
        ),
        "is_elapsed_s": float(is_elapsed_s),
        "sc_extension_elapsed_s": float(sc_extension_elapsed_s),
        "sc_converged": bool(feedback["converged"]),
        "sc_iterations": int(feedback["iterations"]),
        "fixed_is_mu_ha": float(feedback["fixed_is_mu_ha"]),
        "sc_max_g_change": float(feedback["history"][-1]["max_g_change"]),
        "sc_v_corr_residual_ha": float(feedback["history"][-1]["max_v_corr_residual_ha"]),
        "sc_inner_full_refined": bool(feedback["history"][-1]["inner_full_refined"]),
    }


def compute_candidate() -> dict[str, np.ndarray]:
    """Calculate and checkpoint each IS/SC pair."""
    rows: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    checkpoint_dir = OUTPUT_DIR / "completed_pairs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for state in STATES:
        state_id = str(state["state_id"])
        try:
            row = solve_state(state)
        except Exception as error:
            failures[state_id] = f"{type(error).__name__}: {error}"
            print(f"[rejected] {state_id}: {failures[state_id]}", flush=True)
        else:
            rows.append(row)
            # Compact scalar/level rows, not a restartable AA density dump.
            (checkpoint_dir / f"{state_id}.json").write_text(
                json.dumps(row, indent=2, default=lambda value: np.asarray(value).tolist())
            )
            total = row["is_elapsed_s"] + row["sc_extension_elapsed_s"]
            print(
                f"[accepted] {state_id}: {total:.1f} s, "
                f"SC outer={row['sc_iterations']}", flush=True,
            )
    (OUTPUT_DIR / "failures.json").write_text(json.dumps(failures, indent=2))
    if failures:
        raise RuntimeError(f"IS/SC benchmark failures: {failures}")

    archive = pack_rows(
        rows,
        sc_controls=SC_CONTROLS,
        state_definitions=STATES,
        workflow_config=workflow_config,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CANDIDATE_PATH, **archive)
    manifest = {
        "schema_version": "otter_benchmark_manifest_v1",
        "benchmark_id": BENCHMARK_ID,
        "status": "candidate_not_accepted",
        "configuration": {
            "scope": "is_and_experimental_sc_feedback",
            "external_average_atom": True,
            "qoz_hnc": True,
            "bound_energy_cut_mode": "zero",
            "aa_input_overrides_by_state": {
                state["state_id"]: workflow_config(state).aa_overrides for state in STATES
            },
            "al_electronic_model": "qm",
            "fe_electronic_model": "tf",
            "fe_mu_bounds_ha": [-2000.0, 200.0],
            "aa_n_points": 4096,
            "sc_controls": {
                "max_outer": int(SC_CONTROLS.max_outer),
                "g_tol": float(SC_CONTROLS.g_tol),
                "v_corr_tol_ha": float(SC_CONTROLS.v_corr_tol),
                "v_corr_mix": float(SC_CONTROLS.v_corr_mix),
                "fixed_is_mu": True,
                "inner_full_tol_scale": SC_CONTROLS.inner_full_tol_scale,
                "potential_convergence_metric": "unmixed_current_output_minus_used_input",
            },
        },
        "producer": {
            **producer_source(),
            "gallery_source_sha256": sha256_file(Path(solve_pair.__code__.co_filename)),
            "git_commit": git_head(),
        },
        "state": {
            "data_file": CANDIDATE_PATH.name,
            "data_sha256": sha256_file(CANDIDATE_PATH),
            "count": len(STATES),
        },
    }
    CANDIDATE_MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return archive


if __name__ == "__main__":
    load_reference_tables()
    validate_archive(compute_candidate(), state_definitions=STATES)
