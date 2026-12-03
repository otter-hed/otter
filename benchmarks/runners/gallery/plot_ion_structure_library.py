"""Ion-structure literature library"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import physical_constants

from otter import (
    PlasmaWorkflowConfig,
    continue_plasma_workflow_from_electronic_result,
    solve_plasma_workflow,
)
from otter.data import REFERENCE_DATA
from otter.io import save_npz_atomic
from otter.ionic.validation import (
    validate_screening_charge,
    validated_single_species,
)
from otter.numerics.constants import BOHR_TO_ANGSTROM
from otter.plotting import (
    MODEL_STYLES,
    grid_figsize,
    save_figure,
    style_context,
)

# =============================================================================
# User input
# =============================================================================
# Study, element, density (g/cm³), Te (eV), Ti values (eV).
STATE_POINTS = (
    ("gill", "Al", 2.7, 5.0, (5.0,)),
    ("clerouin", "Al", 8.1, 10.0, (10.0, 2.0)),
    ("wunsch", "Be", 5.544, 13.0, (13.0,)),
    ("starrett", "C", 20.0, 50.0, (50.0,)),
)
over_write = {
    "hnc_closure_transform_tol": 0.0025,
}

vmhnc_over_write = {"vmhnc_eta_tol": 1.0e-6}

# Molecular dynamics
RUN_WUNSCH_SAME_POTENTIAL_MD = True
MD_SETTINGS = {
    "atoms": 2048, "mpi_processes": 10, "k_max_angstrom_inv": 10.2,
    "timestep_omega_p_inv": 0.005, "min_timestep_fs": 0.01,
    "equilibration_omega_p_inv": 50.0, "production_omega_p_inv": 500.0,
}
# =============================================================================


def main() -> None:
    states = solve_all_states()
    plot_results(states)


REFERENCE_DIR = REFERENCE_DATA / "ion_structure_library"
OUTPUT_DIR = (
    Path.cwd() / "benchmarks" / "outputs" / "ion_structure_library" / "gallery_recomputed"
)

MD_MIN_HALF_SPACE_MODES_PER_BIN = 4


# States with common Te and density share an electronic solve.
STATE_GROUPS = []
for study, element, rho, te, ion_temperatures in STATE_POINTS:
    models = ("qm", "tf") if study == "clerouin" else ("qm",)
    for model in models:
        group = []
        for ti in ion_temperatures:
            name = f"{element.lower()}_{study}_rho{rho:g}_te{te:g}_ti{ti:g}".replace(".", "p")
            group.append(dict(state_id=name if model == "qm" else name + "_tf",
                              element=element, rho_g_cc=rho, te_ev=te, ti_ev=ti,
                              electronic_model=model))
        STATE_GROUPS.append(group)


REFERENCE_SERIES: dict[str, tuple[dict[str, str], ...]] = {
    "al_gill_rho2p7_te5_ti5": (
        {
            "observable": "sii",
            "label": "Gill KS-PAMD",
            "file": "gill_et_al_2015/Sii_Al_T5ev_rho2.7_KS-PAMD_Gill.csv",
            "x_unit": "angstrom^-1",
        },
        {
            "observable": "sii",
            "label": "Gill TF-PAMD",
            "file": "gill_et_al_2015/Sii_Al_T5ev_rho2.7_TF-PAMD_Gill.csv",
            "x_unit": "angstrom^-1",
        },
        {
            "observable": "sii",
            "label": "Gill TF-DFT-MD",
            "file": "gill_et_al_2015/Sii_Al_T5ev_rho2.7_QMD_Gill.csv",
            "x_unit": "angstrom^-1",
        },
    ),
    "al_clerouin_rho8p1_te10_ti10": (
        {
            "observable": "sii",
            "label": "Clérouin OFMD",
            "file": ("clerouin_et_al_2015/" "Jean_2015_Al_rho8.1_Te10.0_Ti10.csv"),
            "x_unit": "angstrom^-1",
        },
    ),
    "al_clerouin_rho8p1_te10_ti2": (
        {
            "observable": "sii",
            "label": "Clérouin OFMD",
            "file": (
                "clerouin_et_al_2015/" "Jean_2015_Al_rho8.1_Te10.0_Ti2.0_OFMD.csv"
            ),
            "x_unit": "angstrom^-1",
        },
        {
            "observable": "sii",
            "label": "HNC-Y-SRR",
            "file": ("clerouin_et_al_2015/" "Jean_2015_Al_rho8.1_Te10.0_Ti2.0_SRR.csv"),
            "x_unit": "angstrom^-1",
        },
    ),
    "be_wunsch_rho5p544_te13_ti13": (
        {
            "observable": "sii",
            "label": "Wünsch DFT-MD",
            "file": ("wunsch_et_al_2009/" "Sii_DFTMD_Be_3rho0_T13_Z2_wunsch2009.csv"),
            "x_unit": "angstrom^-1",
        },
        {
            "observable": "sii",
            "label": "HNC-Y-SRR",
            "file": (
                "wunsch_et_al_2009/" "Sii_HNC-YSRR_Be_3rho0_T13_Z2_wunsch2009.csv"
            ),
            "x_unit": "angstrom^-1",
        },
        {
            "observable": "sii",
            "label": "HNC-KK",
            "file": ("wunsch_et_al_2009/" "Sii_HNCKK_Be_3rho0_T13_Z2_wunsch2009.csv"),
            "x_unit": "angstrom^-1",
        },
        {
            "observable": "sii",
            "label": "HNC-Y",
            "file": ("wunsch_et_al_2009/" "Sii_HNCY_Be_3rho0_T13_Z2_wunsch2009.csv"),
            "x_unit": "angstrom^-1",
        },
        {
            "observable": "gii",
            "label": "Wünsch DFT-MD",
            "file": ("wunsch_et_al_2009/" "gii_DFTMD_Be_3rho0_T13_Z2_wunsch2009.csv"),
            "x_unit": "angstrom",
        },
        {
            "observable": "gii",
            "label": "HNC-Y-SRR",
            "file": (
                "wunsch_et_al_2009/" "gii_HNC-YSRR_Be_3rho0_T13_Z2_wunsch2009.csv"
            ),
            "x_unit": "angstrom",
        },
        {
            "observable": "gii",
            "label": "HNC-KK",
            "file": ("wunsch_et_al_2009/" "gii_HNC-KK_Be_3rho0_T13_Z2_wunsch2009.csv"),
            "x_unit": "angstrom",
        },
        {
            "observable": "gii",
            "label": "HNC-Y",
            "file": ("wunsch_et_al_2009/" "gii_HNC-Y_Be_3rho0_T13_Z2_wunsch2009.csv"),
            "x_unit": "angstrom",
        },
    ),
    "c_starrett_rho20_te50_ti50": (
        {
            "observable": "gii",
            "label": "Starrett PA-HNC",
            "file": ("starrett_saumon_2013/" "gii_C_20gcc_50.0ev_starrett.csv"),
            "x_unit": "bohr",
        },
    ),
}

STATE_TITLES = {
    "al_gill_rho2p7_te5_ti5": (r"Al: $\rho=2.7$ g cm$^{-3}$, $T_e=T_i=5$ eV"),
    "al_clerouin_rho8p1_te10_ti10": (r"Al: $\rho=8.1$ g cm$^{-3}$, $T_e=T_i=10$ eV"),
    "al_clerouin_rho8p1_te10_ti2": (
        r"Al: $\rho=8.1$ g cm$^{-3}$, $T_e=10$, $T_i=2$ eV"
    ),
    "be_wunsch_rho5p544_te13_ti13": (r"Be: $\rho=5.544$ g cm$^{-3}$, $T_e=T_i=13$ eV"),
    "c_starrett_rho20_te50_ti50": (r"C: $\rho=20$ g cm$^{-3}$, $T_e=T_i=50$ eV"),
}

OTTER_SERIES = {
    state_id: ((state_id, "Otter KS", "-", ""),) for state_id in REFERENCE_SERIES
}
OTTER_SERIES.update(
    {
        "al_clerouin_rho8p1_te10_ti10": (
            ("al_clerouin_rho8p1_te10_ti10", "Otter KS", "-", ""),
            ("al_clerouin_rho8p1_te10_ti10_tf", "Otter TF", "--", ""),
        ),
        "al_clerouin_rho8p1_te10_ti2": (
            ("al_clerouin_rho8p1_te10_ti2", "Otter KS", "-", ""),
            ("al_clerouin_rho8p1_te10_ti2_tf", "Otter TF", "--", ""),
        ),
        "be_wunsch_rho5p544_te13_ti13": (
            ("be_wunsch_rho5p544_te13_ti13", "Otter-HNC", "-", ""),
            (
                "be_wunsch_rho5p544_te13_ti13",
                "Otter-VMHNC",
                "--",
                "vmhnc_",
            ),
            ("be_wunsch_rho5p544_te13_ti13", "Otter-MD", "-.", "md_"),
        ),
    }
)


FIGURE_DIR = Path.cwd() / "benchmarks" / "outputs" / "ion_structure_library" / "figures"


def workflow_config(
    state: dict[str, Any],
    *,
    ion_temperature_ev: float | None,
    bridge_model: str = "none",
) -> PlasmaWorkflowConfig:
    """Build the complete public Otter workflow for one thermodynamic state."""
    model = str(state.get("electronic_model", "qm"))
    model_override = {} if model == "qm" else {"electronic_model": model}
    return PlasmaWorkflowConfig(
        elements=[str(state["element"])],
        temperature_ev=float(state["te_ev"]),
        ion_temperature_ev=(
            None if ion_temperature_ev is None else float(ion_temperature_ev)
        ),
        rho_g_cc=float(state["rho_g_cc"]),
        **model_override,
        hnc_bridge_model=bridge_model,
        **((vmhnc_over_write if bridge_model != "none" else {}) | over_write),
    )


def add_wunsch_vmhnc(
    payload: dict[str, np.ndarray],
    hnc_workflow: dict[str, Any],
    vmhnc_workflow: dict[str, Any],
) -> None:
    """Store the second closure after checking that its potential is unchanged."""
    _, hnc = strict_check(hnc_workflow)
    _, vmhnc = strict_check(vmhnc_workflow)
    if str(hnc["hnc_bridge_model"]) != "none":
        raise RuntimeError("The ordinary-HNC Wünsch curve used a bridge.")
    if str(vmhnc["hnc_bridge_model"]) != "rosenfeld_ashcroft":
        raise RuntimeError("The Wünsch VMHNC curve used the wrong bridge.")
    if not np.allclose(hnc["vii_r"], vmhnc["vii_r"], rtol=0.0, atol=0.0):
        raise RuntimeError("Wünsch HNC and VMHNC did not reuse one potential.")
    r = np.asarray(vmhnc["r"], dtype=float)
    k = np.asarray(vmhnc["k"], dtype=float)
    r_mask, k_mask = r <= vmhnc_workflow["configuration"]["state_r_max_bohr"], k <= vmhnc_workflow["configuration"]["state_k_max_bohr_inv"]
    payload.update(
        {
            "vmhnc_gii_r": np.asarray(vmhnc["gij_r"][0, 0])[r_mask],
            "vmhnc_sii_k": np.asarray(vmhnc["sij_k"][0, 0])[k_mask],
            "vmhnc_best_residual": np.asarray(float(vmhnc["hnc_output_residual"])),
            "vmhnc_closure_mismatch": np.asarray(
                float(vmhnc["closure_transform_max_abs"])
            ),
            "vmhnc_eta": np.asarray(float(vmhnc["vmhnc_eta"])),
            "vmhnc_variational_residual": np.asarray(
                float(vmhnc["vmhnc_variational_residual"])
            ),
        }
    )


def solve_group(
    group: tuple[dict[str, Any], ...],
) -> dict[str, dict[str, np.ndarray]]:
    """Solve one electronic state and reuse it when only Ti changes."""
    first = group[0]
    started = time.perf_counter()
    electronic_only = solve_plasma_workflow(
        workflow_config(first, ion_temperature_ev=None)
    )
    electronic_elapsed = time.perf_counter() - started
    electronic_kind = str(electronic_only["electronic"]["kind"])
    electronic = electronic_only["electronic"]["species"][0]["result"]

    solved: dict[str, dict[str, np.ndarray]] = {}
    for state in group:
        ion_started = time.perf_counter()
        workflow = continue_plasma_workflow_from_electronic_result(
            workflow_config(
                state,
                ion_temperature_ev=float(state["ti_ev"]),
            ),
            electronic_kind=electronic_kind,
            electronic_result=electronic,
        )
        elapsed = electronic_elapsed + time.perf_counter() - ion_started
        payload = pack_result(
            workflow,
            state,
            elapsed_s=elapsed,
        )
        if str(state["state_id"]).startswith("be_wunsch"):
            vmhnc = continue_plasma_workflow_from_electronic_result(
                workflow_config(
                    state,
                    ion_temperature_ev=float(state["ti_ev"]),
                    bridge_model="rosenfeld_ashcroft",
                ),
                electronic_kind=electronic_kind,
                electronic_result=electronic,
            )
            add_wunsch_vmhnc(payload, workflow, vmhnc)
            if RUN_WUNSCH_SAME_POTENTIAL_MD:
                add_wunsch_md(payload, workflow, OUTPUT_DIR / "md_work" / state["state_id"],
                              **MD_SETTINGS)
        solved[str(state["state_id"])] = payload
    return solved


def solve_all_states() -> dict[str, dict[str, np.ndarray]]:
    """Compute each group of states sharing an electronic calculation."""
    loaded = {}
    for group in STATE_GROUPS:
        loaded.update(solve_group(group))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for state_id, state in loaded.items():
        path = OUTPUT_DIR / f"{state_id}.npz"
        save_npz_atomic(path, state)
        print(f"[saved] {path}")
    return loaded


def otter_curve(
    state: dict[str, np.ndarray],
    observable: str,
    x_unit: str,
    prefix: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert only the Otter coordinate to the publication's stated unit."""
    coordinate_prefix = "" if prefix == "vmhnc_" else prefix
    if observable == "sii":
        x = np.asarray(state[f"{coordinate_prefix}k_bohr_inv"], dtype=float)
        y = np.asarray(state[f"{prefix}sii_k"], dtype=float)
        if prefix == "md_":
            reliable = (
                np.asarray(state["md_sii_vectors_per_bin"], dtype=int)
                >= MD_MIN_HALF_SPACE_MODES_PER_BIN
            )
            x, y = x[reliable], y[reliable]
        if x_unit == "angstrom^-1":
            x = x / BOHR_TO_ANGSTROM
        elif x_unit != "bohr^-1":
            raise ValueError(f"Unsupported reciprocal unit {x_unit!r}.")
        return x, y
    if observable == "gii":
        x = np.asarray(state[f"{coordinate_prefix}r_bohr"], dtype=float)
        y = np.asarray(state[f"{prefix}gii_r"], dtype=float)
        if x_unit == "angstrom":
            x = x * BOHR_TO_ANGSTROM
        elif x_unit != "bohr":
            raise ValueError(f"Unsupported radius unit {x_unit!r}.")
        return x, y
    raise ValueError(f"Unknown observable {observable!r}.")


def model_curves(states, state_id):
    """Select the calculated curves available at this state."""
    if state_id in OTTER_SERIES:
        candidates = OTTER_SERIES[state_id]
    else:
        candidates = [(state_id, "Otter KS", "-", ""), (state_id + "_tf", "Otter TF", "--", ""),
                      (state_id, "Otter-VMHNC", "--", "vmhnc_"), (state_id, "Otter-MD", "-.", "md_")]
    return [curve for curve in candidates if curve[0] in states
            and (not curve[3] or curve[3] + "gii_r" in states[curve[0]])]



def print_metrics(states: dict[str, dict[str, np.ndarray]]) -> None:
    if any(bool(state.get("md_is_historical", False)) for state in states.values()):
        print("The archived MD trajectories used an earlier pair potential than the HNC and VMHNC calculations.")
    print(
        f"{'state':42s} {'model':10s} {'obs':>3s} {'reference':19s} "
        f"{'RMSE':>10s} {'MAE':>10s} {'max':>10s}"
    )
    for state_id, series_list in REFERENCE_SERIES.items():
        for result_id, model_label, _, prefix in model_curves(states, state_id):
            for series in series_list:
                x_ref, y_ref = load_reference(series)
                x_otter, y_otter = otter_curve(
                    states[result_id],
                    str(series["observable"]),
                    str(series["x_unit"]),
                    prefix,
                )
                mask = (x_ref >= x_otter[0]) & (x_ref <= x_otter[-1])
                delta = np.interp(x_ref[mask], x_otter, y_otter) - y_ref[mask]
                print(
                    f"{state_id:42s} {model_label:10s} "
                    f"{series['observable']:>3s} "
                    f"{series['label'][:19]:19s} "
                    f"{np.sqrt(np.mean(delta**2)):10.4e} "
                    f"{np.mean(np.abs(delta)):10.4e} "
                    f"{np.max(np.abs(delta)):10.4e}"
                )


def plot_results(states):
    print_metrics(states)


    def plot_observable(
        *,
        observable: str,
        state_ids: list[str],
    ) -> plt.Figure:
        """Draw one self-contained comparison figure."""
        ncols = 2
        nrows = (len(state_ids) + ncols - 1) // ncols
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=grid_figsize(nrows, ncols),
            squeeze=False,
        )
        marker_cycle = ("o", "s", "^", "x")
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for panel, state_id in enumerate(state_ids):
            axis = axes.ravel()[panel]
            series_list = [
                item
                for item in REFERENCE_SERIES.get(state_id, ())
                if item["observable"] == observable
            ]
            display_unit = series_list[0]["x_unit"] if series_list else {"sii": "bohr^-1", "gii": "bohr"}[observable]
            for model_index, (result_id, label, line_style, prefix) in enumerate(
                model_curves(states, state_id)
            ):
                x_otter, y_otter = otter_curve(
                    states[result_id],
                    observable,
                    display_unit,
                    prefix,
                )
                style = dict(MODEL_STYLES["otter"])
                style["linestyle"] = line_style
                style["alpha"] = 0.82
                if model_index == 1:
                    style["color"] = colors[0]
                elif model_index == 2:
                    style["color"] = colors[1]
                if prefix == "md_":
                    style.update(linestyle="--", marker="o", markersize=2.5,
                                 markevery=10)
                if prefix == "md_" and bool(states[result_id].get("md_is_historical", False)):
                    label += " (old potential)"
                axis.plot(x_otter, y_otter, label=label, **style)
                sem_key = (
                    "md_sii_frame_sem"
                    if prefix == "md_" and observable == "sii"
                    else "md_gii_block_sem"
                )
                if prefix == "md_" and sem_key in states[result_id]:
                    sem = np.asarray(states[result_id][sem_key], dtype=float)
                    if observable == "sii":
                        reliable = (
                            np.asarray(
                                states[result_id]["md_sii_vectors_per_bin"],
                                dtype=int,
                            )
                            >= MD_MIN_HALF_SPACE_MODES_PER_BIN
                        )
                        sem = sem[reliable]
                    axis.fill_between(
                        x_otter,
                        y_otter - 2.0 * sem,
                        y_otter + 2.0 * sem,
                        color=style["color"],
                        alpha=0.14,
                        linewidth=0.0,
                    )
            reference_x: list[np.ndarray] = []
            for index, series in enumerate(series_list):
                x_ref, y_ref = load_reference(series)
                reference_x.append(x_ref)
                marker = marker_cycle[index % len(marker_cycle)]
                scatter_options: dict[str, Any] = {
                    "s": 25,
                    "marker": marker,
                    "linewidths": 1.2,
                    "label": series["label"],
                    "zorder": 3,
                }
                color = colors[index % len(colors)]
                if marker == "x":
                    scatter_options["color"] = color
                else:
                    scatter_options["facecolors"] = "none"
                    scatter_options["edgecolors"] = color
                axis.scatter(x_ref, y_ref, **scatter_options)
            title = STATE_TITLES.get(state_id)
            if title is None:
                state = states[state_id]
                title = (f"{state['element']}, {state['rho_g_cc']:g} g/cm³, "
                         f"Te={state['te_ev']:g} eV, Ti={state['ti_ev']:g} eV")
            axis.set_title(title, fontsize=10)
            axis.set_ylabel(r"$S_{ii}(k)$" if observable == "sii" else r"$g_{ii}(r)$")
            if display_unit == "angstrom^-1":
                axis.set_xlabel(r"$k$ [$\mathrm{\AA}^{-1}$]")
            elif display_unit == "angstrom":
                axis.set_xlabel(r"$r$ [$\mathrm{\AA}$]")
            elif display_unit == "bohr^-1":
                axis.set_xlabel(r"$k$ [Bohr$^{-1}$]")
            else:
                axis.set_xlabel(r"$r$ [Bohr]")
            if reference_x:
                all_reference_x = np.concatenate(reference_x)
                span = float(np.ptp(all_reference_x))
                margin = max(0.03 * span, 1.0e-6)
                left = (
                    -0.5
                    if observable == "gii"
                    else max(0.0, float(np.min(all_reference_x)) - margin)
                )
                axis.set_xlim(left, float(np.max(all_reference_x)) + margin)
            axis.axhline(1.0, color="0.55", lw=0.8, ls=":")
            axis.legend(fontsize="small")
        for panel in range(len(state_ids), axes.size):
            axes.ravel()[panel].set_visible(False)
        if set(state_ids) == {key for key, series in REFERENCE_SERIES.items()
                              if any(row["observable"] == observable for row in series)}:
            fig.suptitle("Otter ion structure versus curated literature curves", y=0.985)
            source_line = (
                "Reference data: Gill et al. (2015); Clérouin et al. (2015); "
                "Wunsch et al. (2009)."
                if observable == "sii"
                else "Reference data: Wunsch et al. (2009); "
                "C. E. Starrett (private communication)."
            )
            fig.text(
                0.5,
                0.006,
                source_line,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        else:
            fig.suptitle("Otter ion structure", y=0.985)
        fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.965), pad=0.55)
        return fig


    with style_context("thesis", palette="bing"):
        for observable in ("sii", "gii"):
            panels = [key for key, series in REFERENCE_SERIES.items()
                      if key in states and any(row["observable"] == observable for row in series)]
            panels.extend(key for key in states if key not in REFERENCE_SERIES and not key.endswith("_tf"))
            if panels:
                fig = plot_observable(observable=observable, state_ids=panels)
                save_figure(fig, FIGURE_DIR / f"ion_structure_library_{observable}", close=False)

    plt.show()


def strict_check(
    workflow: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reject unconverged electronic or HNC best-effort output."""
    electronic, ion = validated_single_species(workflow)
    validate_screening_charge(ion)
    return electronic, ion


def pack_result(
    workflow: dict[str, Any],
    state: dict[str, Any],
    *,
    elapsed_s: float,
) -> dict[str, np.ndarray]:
    """Keep the portable arrays needed by this benchmark and downstream use."""
    electronic, ion = strict_check(workflow)
    r = np.asarray(ion["r"], dtype=float)
    k = np.asarray(ion["k"], dtype=float)
    r_mask = r <= workflow["configuration"]["state_r_max_bohr"]
    k_mask = k <= workflow["configuration"]["state_k_max_bohr_inv"]
    return {
        "schema_version": np.asarray("otter_gallery_ion_library_v2"),
        "storage_profile": np.asarray("benchmark_analysis"),
        "state_id": np.asarray(str(state["state_id"])),
        "electronic_model": np.asarray(str(state.get("electronic_model", "qm"))),
        "element": np.asarray(str(state["element"])),
        "rho_g_cc": np.asarray(float(state["rho_g_cc"])),
        "te_ev": np.asarray(float(state["te_ev"])),
        "ti_ev": np.asarray(float(state["ti_ev"])),
        "producer_elapsed_s": np.asarray(float(elapsed_s)),
        "n0_bohr3": np.asarray(float(electronic["n0"])),
        "r_ws_bohr": np.asarray(float(electronic["r_ws"])),
        "mu_ha": np.asarray(float(electronic["mu"])),
        "r_bohr": r[r_mask],
        "gii_r": np.asarray(ion["gij_r"][0, 0])[r_mask],
        "k_bohr_inv": k[k_mask],
        "sii_k": np.asarray(ion["sij_k"][0, 0])[k_mask],
        "zbar_partition": np.asarray(np.asarray(ion["zbar_partition"]).item()),
        "hnc_best_residual": np.asarray(float(ion["hnc_output_residual"])),
        "hnc_closure_mismatch": np.asarray(float(ion["closure_transform_max_abs"])),
    }


def add_wunsch_md(payload, workflow, output_dir, *, atoms, mpi_processes, k_max_angstrom_inv,
                  timestep_omega_p_inv, min_timestep_fs, equilibration_omega_p_inv,
                  production_omega_p_inv, **md_options):
    """Run the reusable single-/multi-species LAMMPS driver for Wünsch Be."""
    from otter.ionic.md import (
        MDConfig,
        MDSpecies,
        PairPotential,
        run_otter_lammps_md,
    )

    ion = dict(workflow["ion"])
    mass_u = 9.0121831
    mass_ratio = (
        physical_constants["atomic mass constant"][0]
        / physical_constants["electron mass"][0]
    )
    atomic_time_ps = physical_constants["atomic unit of time"][0] * 1.0e12
    omega_p = np.sqrt(
        4.0
        * np.pi
        * np.asarray(ion["n_i"]).item()
        * np.asarray(ion["zbar_partition"]).item() ** 2
        / (mass_u * mass_ratio)
    )
    dt_omega = max(timestep_omega_p_inv, min_timestep_fs * 1e-3 / atomic_time_ps * omega_p)
    production_steps = round(production_omega_p_inv / dt_omega)
    result = run_otter_lammps_md(
        MDConfig(
            output_dir=output_dir,
            species=(MDSpecies("Be", mass_u, atoms),),
            ion_density_bohr3=np.asarray(ion["n_i"]).item(),
            ion_temperature_ev=float(payload["ti_ev"]),
            timestep_ps=dt_omega / omega_p * atomic_time_ps,
            thermostat_damp_ps=0.5 / omega_p * atomic_time_ps,
            equilibration_steps=round(equilibration_omega_p_inv / dt_omega),
            production_steps=production_steps,
            rdf_every=max(1, production_steps // 1000),
            trajectory_every=max(1, production_steps // 20),
            k_max_angstrom_inv=k_max_angstrom_inv,
            mpi_processes=mpi_processes,
            structure_factor_workers=mpi_processes,
            reuse_completed=False,
            **md_options,
        ),
        [PairPotential("Be", "Be", np.asarray(ion["r"]), np.asarray(ion["vii_r"]))],
    )
    payload.update(result)
    payload["md_gii_r"] = np.asarray(result["md_gij_r"])[:, 0]
    payload["md_gii_block_sem"] = np.asarray(result["md_gij_block_sem"])[:, 0]
    payload["md_sii_k"] = np.asarray(result["md_snn_k"])
    payload["md_sii_frame_sem"] = np.asarray(result["md_snn_frame_sem"])
    payload["md_sii_vectors_per_bin"] = np.asarray(result["md_vectors_per_k_bin"])
    for key in (
        "md_gij_r",
        "md_gij_block_sem",
        "md_snn_k",
        "md_snn_frame_sem",
        "md_sij_k",
        "md_sij_frame_sem",
        "md_vectors_per_k_bin",
    ):
        payload.pop(key, None)


def load_reference(series: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """Load one two-column digitization without changing its coordinate unit."""
    path = (REFERENCE_DIR / series["file"]).resolve()
    if not path.is_relative_to(REFERENCE_DIR.resolve()):
        raise ValueError("Reference path escapes its package directory.")
    values = np.asarray(
        np.genfromtxt(path, delimiter=",", comments="#"),
        dtype=float,
    )
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError(f"Expected two reference columns in {path}.")
    mask = np.isfinite(values[:, 0]) & np.isfinite(values[:, 1])
    return values[mask, 0], values[mask, 1]


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_ion_structure_library/thumbnail.png"
