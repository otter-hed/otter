"""Single-species Starrett--Saumon ion-structure benchmarks"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from otter import PlasmaWorkflowConfig, solve_plasma_workflow
from otter.data import REFERENCE_DATA, atomic_weight, ion_density_bohr3
from otter.io import save_npz_atomic
from otter.io.files import sha256_file
from otter.ionic.correlation import ion_sphere_radius_from_density
from otter.ionic.validation import validated_single_species
from otter.plotting import grid_figsize, save_figure, set_style

# =============================================================================
# User input
# =============================================================================
# Element, density (g/cm³), Te (eV), Ti (eV).
STATE_POINTS = (
    ("Fe", 22.5, 10.0, 10.0),
    ("H", 80.0, 5.0, 5.0),
    ("H", 80.0, 172.0, 172.0),
    ("C", 12.64, 64.64, 64.64),
    ("W", 40.0, 10.0, 10.0),
    ("W", 40.0, 60.0, 60.0),
)
over_write = {
    "hnc_closure_transform_tol": 0.0025,
}
# =============================================================================


def main() -> None:
    states = solve_selected_states()
    plot_results(states)


BENCHMARK_ID = "starrett_single_species_2013_2014"
SCHEMA = "otter_starrett_single_species_state_v1"
REFERENCE_DIR = REFERENCE_DATA / BENCHMARK_ID
OUTPUT_DIR = Path.cwd() / "benchmarks" / "outputs" / BENCHMARK_ID

PHYSICAL_STATES = []
for element, rho, te, ti in STATE_POINTS:
    reference_id = f"{element.lower()}_{te:g}".replace(".", "p")
    # Keep the published identifiers for the original equilibrium states.
    unique = sum(e == element and t == te for e, _, t, _ in STATE_POINTS) == 1
    panel_id = reference_id if ti == te and unique else f"{reference_id}_rho{rho:g}_ti{ti:g}".replace(".", "p")
    PHYSICAL_STATES.append(dict(panel_id=panel_id, reference_id=reference_id,
                                element=element, rho_g_cc=rho, te_ev=te, ti_ev=ti))

CALCULATIONS: tuple[dict[str, Any], ...] = tuple(
    {
        **state,
        "model": model,
        "state_id": f"{state['panel_id']}_{model}",
    }
    for state in PHYSICAL_STATES
    for model in ("qm", "tf")
)

REFERENCE_SERIES: dict[str, tuple[dict[str, str], ...]] = {
    "fe_10": (
        {
            "file": "gii_Fe_22.5gcc_10.0ev_starrett.csv",
            "label": "Ref. 2013",
            "coordinate": "r_over_rws",
        },
    ),
    "h_5": (
        {
            "file": "gii_H_80gcc_5.0ev_starrett.csv",
            "label": "Ref. 2014",
            "coordinate": "bohr",
        },
    ),
    "h_172": (
        {
            "file": "gii_H_80gcc_172.0ev_starrett.csv",
            "label": "Ref. 2014",
            "coordinate": "bohr",
        },
    ),
    "c_64p64": (
        {
            "file": "gii_C_12.64gcc_64.64ev_starrett.csv",
            "label": "Ref. 2013",
            "coordinate": "r_over_rws",
        },
    ),
    "w_10": (
        {
            "file": "gii_W_40gcc_10.0ev_starrett_TF.csv",
            "label": "Ref. 2014",
            "coordinate": "bohr",
        },
    ),
    "w_60": (
        {
            "file": "gii_W_40gcc_60.0ev_starrett.csv",
            "label": "Ref. 2014",
            "coordinate": "bohr",
        },
    ),
}


FIGURE_DIR = OUTPUT_DIR / "figures"


def solve_state(state: dict[str, Any]) -> dict[str, np.ndarray]:
    started = time.perf_counter()
    config = PlasmaWorkflowConfig(
        elements=[state["element"]], temperature_ev=state["te_ev"],
        ion_temperature_ev=state["ti_ev"], rho_g_cc=state["rho_g_cc"],
        electronic_model=state["model"], **over_write,
    )
    workflow = solve_plasma_workflow(config)
    return pack_result(
        workflow,
        state,
        time.perf_counter() - started,
    )


def solve_selected_states():
    states = {}
    for state in CALCULATIONS:
        key = state["state_id"]
        states[key] = solve_state(state)
        save_npz_atomic(OUTPUT_DIR / "states" / f"{key}.npz", states[key])
    return states


def plot_results(states):
    for definition in CALCULATIONS:
        state_id = str(definition["state_id"])
        if state_id not in states:
            continue
        payload = states[state_id]
        print(
            f"{state_id:18s}  "
            f"Zbar={float(payload['zbar_partition']):.8f}  "
            f"HNC={float(payload['hnc_output_residual']):.3e}  "
            f"closure={float(payload['closure_transform_max_abs']):.3e}"
        )


    set_style("thesis", palette="bing")
    ncols = min(len(PHYSICAL_STATES), 3)
    nrows = (len(PHYSICAL_STATES) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=grid_figsize(nrows, ncols),
        squeeze=False,
    )
    axes_flat = axes.ravel()
    reference_colors = ("#333333", "#666666")
    model_styles = {
        "qm": {
            "label": "Otter QM",
            "color": "#0072B2",
            "ls": "-",
        },
        "tf": {"label": "Otter TF", "color": "#D55E00", "ls": "--"},
    }

    for unused in axes_flat[len(PHYSICAL_STATES):]:
        unused.remove()
    for axis, physical in zip(axes_flat, PHYSICAL_STATES):
        panel_id = str(physical["panel_id"])
        for index, reference in enumerate(
            load_reference(
                panel_id,
                physical_states=PHYSICAL_STATES,
                reference_series=REFERENCE_SERIES,
            )
        ):
            axis.plot(
                reference["r_over_rws"],
                reference["gii"],
                ls="none",
                marker="o",
                ms=5.4,
                mfc="none",
                mew=1.15,
                color=reference_colors[index % len(reference_colors)],
                label=str(reference["label"]),
            )

        for model in ("qm", "tf"):
            state_id = f"{panel_id}_{model}"
            if state_id not in states:
                continue
            payload = states[state_id]
            style = model_styles[model]
            axis.plot(
                np.asarray(payload["r_bohr"], dtype=float)
                / float(payload["r_ws_bohr"]),
                np.asarray(payload["gii_r"], dtype=float),
                color=str(style["color"]),
                ls=str(style["ls"]),
                lw=2.0,
                label=str(style["label"]),
            )

        missing_models = [
            model
            for model in ("qm", "tf")
            if f"{panel_id}_{model}" not in states
        ]
        if missing_models:
            axis.text(
                0.03,
                0.05,
                "No Otter "
                + "/".join(model.upper() for model in missing_models)
                + " result",
                transform=axis.transAxes,
                fontsize="small",
                color="0.35",
            )

        axis.axhline(1.0, color="#777777", ls=":", lw=0.8)
        axis.set_xlim(-0.5, {"Fe": 5.0, "C": 4.0}.get(physical["element"], 6.2))
        axis.set_ylim(-0.04, 1.86)
        axis.set_title(rf"{physical['element']}, {physical['rho_g_cc']:g} g cm$^{{-3}}$, "
                       rf"Te={physical['te_ev']:g}, Ti={physical['ti_ev']:g} eV")
        axis.set_xlabel(r"$r/R_{\rm WS}$")
        axis.set_ylabel(r"$g_{ii}(r)$")
        axis.legend(fontsize="small", loc="best")

    fig.suptitle(
        "Single-species ion structure: Otter and Starrett–Saumon references",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.965), pad=0.55)
    saved = save_figure(
        fig,
        FIGURE_DIR / "starrett_single_species_2013_2014",
        formats=("png", "pdf"),
    )
    print(
        "[saved] "
        + ", ".join(str(path) for path in saved.values())
    )


def reference_records_by_file(*, reference_series) -> dict[str, dict[str, Any]]:
    """Verify the attributed reference manifest and return file records."""
    manifest_path = REFERENCE_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "otter_reference_manifest_v1":
        raise ValueError(f"Unexpected reference schema in {manifest_path}.")
    if manifest.get("reference_id") != BENCHMARK_ID:
        raise ValueError(f"Unexpected reference identifier in {manifest_path}.")
    if manifest.get("redistribution_status") != (
        "published_by_maintainer_with_attribution"
    ):
        raise ValueError("Reference-data release status was not reviewed.")

    records = {str(record["path"]): dict(record) for record in manifest["files"]}
    expected = {
        str(record["file"])
        for panel_records in reference_series.values()
        for record in panel_records
    }
    if not expected.issubset(records):
        raise RuntimeError(
            "Reference manifest lacks a curve listed in REFERENCE_SERIES."
        )
    for filename, record in records.items():
        path = REFERENCE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(f"Reference checksum mismatch for {path}.")

    return records


def validated_two_column_curve(path: Path) -> np.ndarray:
    """Load one finite two-column curve and return it in radius order.

    The inherited W 60 eV ``60.0ev`` extraction contains one adjacent
    coordinate inversion.  The source CSV remains byte-for-byte unchanged;
    plotting applies a stable coordinate sort after rejecting duplicate
    radii.
    """
    raw = np.asarray(np.loadtxt(path, delimiter=","), dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 2 or raw.shape[0] < 2:
        raise ValueError(f"{path} must contain an N x 2 curve with N >= 2.")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{path} contains non-finite values.")
    if np.unique(raw[:, 0]).size != raw.shape[0]:
        raise ValueError(f"{path} contains duplicate radius coordinates.")
    order = np.argsort(raw[:, 0], kind="stable")
    ordered = raw[order]
    if not np.all(np.diff(ordered[:, 0]) > 0.0):
        raise ValueError(f"{path} radius coordinates cannot be ordered.")
    return ordered


def ion_sphere_radius_bohr(state: dict[str, Any]) -> float:
    """WS radius in Bohr at the tabulated atomic mass and mass density."""
    return ion_sphere_radius_from_density(
        ion_density_bohr3(state["rho_g_cc"], atomic_weight(state["element"]))
    )


def load_reference(
    panel_id: str, *, physical_states, reference_series
) -> list[dict[str, Any]]:
    """Load raw publication coordinates and map only at plot time."""
    manifest_records = reference_records_by_file(reference_series=reference_series)
    state = next(item for item in physical_states if item["panel_id"] == panel_id)
    rws = ion_sphere_radius_bohr(state)
    loaded: list[dict[str, Any]] = []
    for record in reference_series.get(state.get("reference_id", panel_id), ()):
        filename = str(record["file"])
        manifest_record = manifest_records[filename]
        if (manifest_record["rho_g_cc"] != state["rho_g_cc"]
                or manifest_record["temperature_ev"] != state["te_ev"] or state["te_ev"] != state["ti_ev"]):
            continue
        raw = validated_two_column_curve(REFERENCE_DIR / filename)
        coordinate = str(record["coordinate"])
        if coordinate == "bohr":
            if manifest_record.get("column_1_unit") != "Bohr":
                raise ValueError(f"Unit mismatch for {filename}.")
            x = raw[:, 0] / rws
        elif coordinate == "r_over_rws":
            if manifest_record.get("column_1_unit") != "r_over_R_WS_dimensionless":
                raise ValueError(f"Unit mismatch for {filename}.")
            x = raw[:, 0]
        else:
            raise ValueError(f"Unknown coordinate convention: {coordinate}")
        loaded.append(
            {
                **record,
                "r_over_rws": np.asarray(x, dtype=float),
                "gii": np.asarray(raw[:, 1], dtype=float),
            }
        )
    return loaded


def pack_result(
    workflow: dict[str, Any],
    state: dict[str, Any],
    elapsed_s: float,
) -> dict[str, np.ndarray]:
    """Check electronic and HNC convergence and retain the radial profiles."""
    electronic, ion = validated_single_species(workflow)
    threshold = str(electronic.get("threshold_state_status", "none")).lower()
    residual = float(ion["hnc_output_residual"])
    closure = float(ion["closure_transform_max_abs"])
    r = np.asarray(ion["r"], dtype=float)
    k = np.asarray(ion["k"], dtype=float)
    r_mask = r <= workflow["configuration"]["state_r_max_bohr"]
    k_mask = k <= workflow["configuration"]["state_k_max_bohr_inv"]
    rws = float(electronic["r_ws"])
    return {
        "schema_version": np.asarray(SCHEMA),
        "storage_profile": np.asarray("benchmark_analysis"),
        "state_id": np.asarray(str(state["state_id"])),
        "panel_id": np.asarray(str(state["panel_id"])),
        "element": np.asarray(str(state["element"])),
        "electronic_model": np.asarray(str(state["model"])),
        "rho_g_cc": np.asarray(float(state["rho_g_cc"])),
        "te_ev": np.asarray(float(state["te_ev"])),
        "ti_ev": np.asarray(float(state["ti_ev"])),
        "producer_elapsed_s": np.asarray(float(elapsed_s)),
        "r_ws_bohr": np.asarray(rws),
        "r_bohr": r[r_mask],
        "gii_r": np.asarray(ion["gij_r"][0, 0], dtype=float)[r_mask],
        "k_bohr_inv": k[k_mask],
        "sii_k": np.asarray(ion["sij_k"][0, 0], dtype=float)[k_mask],
        "zbar_partition": np.asarray(np.asarray(ion["zbar_partition"]).item()),
        "hnc_output_residual": np.asarray(residual),
        "closure_transform_max_abs": np.asarray(closure),
        "threshold_state_status": np.asarray(threshold),
    }


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_starrett_single_species_2013_2014/thumbnail.png"
