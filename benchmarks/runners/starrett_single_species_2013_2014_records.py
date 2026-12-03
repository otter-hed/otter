"""Validate archived Starrett benchmark states."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
from typing import Any

import numpy as np

from benchmarks.runners.gallery import plot_starrett_single_species_2013_2014 as gallery
from benchmarks.runners.gallery.plot_starrett_single_species_2013_2014 import (
    BENCHMARK_ID,
    CALCULATIONS,
    SCHEMA,
    ion_sphere_radius_bohr,
)
from otter import __version__
from otter.io import save_npz_atomic
from otter.io.files import sha256_file

CANDIDATE_DIR = gallery.OUTPUT_DIR / "gallery_recomputed"


def validate_baseline_payload(
    payload: dict[str, np.ndarray],
    state: dict[str, Any],
    record: dict[str, Any],
    path: Path,
    *,
    config,
) -> None:
    """Validate scientific metadata and arrays in one compact baseline."""
    required = {
        "schema_version",
        "state_id",
        "panel_id",
        "element",
        "electronic_model",
        "rho_g_cc",
        "te_ev",
        "ti_ev",
        "r_ws_bohr",
        "r_bohr",
        "gii_r",
        "k_bohr_inv",
        "sii_k",
        "zbar_partition",
        "hnc_output_residual",
        "closure_transform_max_abs",
        "threshold_state_status",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(f"{path} is missing fields: {sorted(missing)}")

    expected_strings = {
        "schema_version": SCHEMA,
        "state_id": str(state["state_id"]),
        "panel_id": str(state["panel_id"]),
        "element": str(state["element"]),
        "electronic_model": str(state["model"]),
    }
    for key, expected in expected_strings.items():
        value = np.asarray(payload[key])
        if value.shape != () or str(value.item()) != expected:
            raise ValueError(f"{path}: invalid {key}.")

    expected_scalars = {
        "rho_g_cc": float(state["rho_g_cc"]),
        "te_ev": float(state["te_ev"]),
        "ti_ev": float(state["ti_ev"]),
    }
    for key, expected in expected_scalars.items():
        value = np.asarray(payload[key])
        if value.shape != () or not np.isfinite(float(value)):
            raise ValueError(f"{path}: invalid {key}.")
        if not np.isclose(float(value), expected, rtol=0.0, atol=1.0e-12):
            raise ValueError(f"{path}: metadata mismatch for {key}.")

    r_ws = float(np.asarray(payload["r_ws_bohr"]))
    expected_r_ws = ion_sphere_radius_bohr(state)
    if not np.isfinite(r_ws) or not np.isclose(
        r_ws, expected_r_ws, rtol=1.0e-8, atol=1.0e-10
    ):
        raise ValueError(f"{path}: inconsistent ion-sphere radius.")

    r = np.asarray(payload["r_bohr"], dtype=float)
    g = np.asarray(payload["gii_r"], dtype=float)
    k = np.asarray(payload["k_bohr_inv"], dtype=float)
    s = np.asarray(payload["sii_k"], dtype=float)
    for name, grid, values in (
        ("real-space", r, g),
        ("reciprocal-space", k, s),
    ):
        if grid.ndim != 1 or values.ndim != 1 or grid.size < 2:
            raise ValueError(f"{path}: invalid {name} array dimensions.")
        if grid.shape != values.shape:
            raise ValueError(f"{path}: mismatched {name} arrays.")
        if not np.all(np.isfinite(grid)) or not np.all(np.isfinite(values)):
            raise ValueError(f"{path}: non-finite {name} data.")
        if not np.all(np.diff(grid) > 0.0) or grid[0] <= 0.0:
            raise ValueError(f"{path}: {name} grid is not positive/ordered.")
    if r[-1] > config["r_retained_max_bohr"] + 1.0e-10:
        raise ValueError(f"{path}: real-space data exceed the retention limit.")
    if k[-1] > config["k_retained_max_bohr_inv"] + 1.0e-10:
        raise ValueError(f"{path}: reciprocal-space data exceed the retention limit.")

    residual = float(np.asarray(payload["hnc_output_residual"]))
    closure = float(np.asarray(payload["closure_transform_max_abs"]))
    zbar = float(np.asarray(payload["zbar_partition"]))
    threshold = str(np.asarray(payload["threshold_state_status"]).item()).lower()
    if not np.isfinite(zbar) or zbar <= 0.0:
        raise ValueError(f"{path}: invalid pseudoatom-partition Zbar.")
    configured_hnc_tol = float(config["hnc_nonlinear_tolerance"])
    if not np.isfinite(residual) or residual > configured_hnc_tol:
        raise ValueError(f"{path}: HNC residual does not pass the strict gate.")
    if not np.isfinite(closure) or closure > config["hnc_transform_closure_tolerance"]:
        raise ValueError(f"{path}: transform closure does not pass the gate.")
    if threshold == "unresolved":
        raise ValueError(f"{path}: unresolved threshold representation.")

    manifest_scalars = {
        "zbar_partition": zbar,
        "hnc_output_residual": residual,
        "closure_transform_max_abs": closure,
    }
    for key, payload_value in manifest_scalars.items():
        if not np.isclose(
            float(record[key]), payload_value, rtol=1.0e-12, atol=1.0e-14
        ):
            raise ValueError(f"{path}: manifest mismatch for {key}.")


def save_candidates(
    solved: dict[str, dict[str, np.ndarray]],
    failures: dict[str, str],
    attempted: set[str],
    *,
    calculations,
) -> None:
    """Save accepted candidates and explicit non-promoted failures."""
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for state in calculations:
        state_id = str(state["state_id"])
        if state_id not in attempted:
            records.append(
                {
                    "state_id": state_id,
                    "status": "not_attempted_by_state_filter",
                    "candidate_file": None,
                    "candidate_sha256": None,
                }
            )
        elif state_id in failures:
            records.append(
                {
                    "state_id": state_id,
                    "status": "strict_calculation_rejected",
                    "candidate_file": None,
                    "candidate_sha256": None,
                    "reason": failures[state_id],
                }
            )
        else:
            filename = f"{state_id}.npz"
            path = CANDIDATE_DIR / filename
            save_npz_atomic(path, solved[state_id])
            records.append(
                {
                    "state_id": state_id,
                    "status": "candidate_passed_strict_gates",
                    "candidate_file": filename,
                    "candidate_sha256": sha256_file(path),
                }
            )
    controller = Path(gallery.__file__).resolve()
    manifest = {
        "schema_version": "otter_candidate_manifest_v1",
        "benchmark_id": BENCHMARK_ID,
        "producer": {
            "script_relative_path": controller.relative_to(Path(__file__).resolve().parents[2]).as_posix(),
            "runner_sha256": sha256_file(Path(__file__)),
            "script_sha256": sha256_file(controller),
            "project_version": __version__,
            "git_commit": None,
            "worktree_dirty": None,
        },
        "states": records,
    }
    (CANDIDATE_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    """Calculate and save the selected state/model pairs."""
    solved: dict[str, dict[str, np.ndarray]] = {}
    failures: dict[str, str] = {}
    for state in CALCULATIONS:
        state_id = str(state["state_id"])
        try:
            solved[state_id] = gallery.solve_state(state)
            print(f"[accepted] {state_id}")
        except Exception as exc:  # scientific rejection is recorded
            failures[state_id] = f"{type(exc).__name__}: {exc}"
            print(f"[rejected] {state_id}: {failures[state_id]}")
    save_candidates(
        solved,
        failures,
        {str(state["state_id"]) for state in CALCULATIONS},
        calculations=CALCULATIONS,
    )
    if failures:
        raise RuntimeError(f"Incomplete Starrett scan: {failures}; successful candidates retained")
    gallery.plot_results(solved)


if __name__ == "__main__":
    main()
