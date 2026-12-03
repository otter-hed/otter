"""Experimental IS/SC feedback for aluminium"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from otter import PlasmaWorkflowConfig, solve_plasma_workflow
from otter.electronic.orbitals import finite_bound_levels as _finite_bound_levels
from otter.experimental import SCFeedbackConfig, solve_sc_feedback_workflow
from otter.numerics.constants import HA_TO_EV
from otter.plotting import (
    MODEL_STYLES,
    PALETTES,
    grid_figsize,
    save_figure,
    style_context,
)

# =============================================================================
# User input
# =============================================================================
ELEMENT = "Al"
RHO_G_CC = 8.1
TE_EV = 15.0
TI_EV = 15.0
MODELS = ("qm", "tf")
SC_CONTROLS = SCFeedbackConfig(
    max_outer=16,
    v_corr_mix=0.5,
)
over_write = {
    "hnc_closure_transform_tol": 0.0025,
}
# =============================================================================


def main() -> None:
    config = PlasmaWorkflowConfig(
        elements=[ELEMENT], rho_g_cc=RHO_G_CC, temperature_ev=TE_EV,
        ion_temperature_ev=TI_EV, **over_write,
    )
    state = recompute_state(config)
    validate_state(state, models=MODELS, structures=STRUCTURES, hnc_tol=config.hnc_tol)
    plot_results(state)


MODEL_DISPLAY_LABELS = ("KS-DFT", "Thomas--Fermi")
SCHEMA = "otter_al_is_sc_comparison_v1"

STRUCTURES = ("is", "sc")


OUTPUT_DIR = Path.cwd() / "benchmarks" / "outputs" / "al_is_sc_comparison"
CANDIDATE_PATH = (
    OUTPUT_DIR
    / "recomputed"
    / (f"{ELEMENT}_rho{RHO_G_CC:g}gcc_Te{TE_EV:g}eV_Ti{TI_EV:g}eV".replace(".", "p")
       + "_" + "_".join(MODELS) + "_is_sc.npz")
)
FIGURE_DIR = OUTPUT_DIR / "figures"


def _solve_model(config: PlasmaWorkflowConfig) -> dict[str, Any]:
    """Calculate one IS result and continue it to experimental SC."""
    started = time.perf_counter()
    is_workflow = solve_plasma_workflow(config)
    is_elapsed_s = time.perf_counter() - started

    started = time.perf_counter()
    sc_workflow = solve_sc_feedback_workflow(
        config,
        is_workflow,
        feedback_cfg=SC_CONTROLS,
    )
    sc_extension_elapsed_s = time.perf_counter() - started
    feedback = dict(sc_workflow["sc_feedback"])
    history = list(feedback["history"])
    return {
        "is": _extract_path(is_workflow),
        "sc": _extract_path(sc_workflow),
        "is_elapsed_s": float(is_elapsed_s),
        "sc_extension_elapsed_s": float(sc_extension_elapsed_s),
        "sc_total_elapsed_s": float(is_elapsed_s + sc_extension_elapsed_s),
        "sc_converged": bool(feedback["converged"]),
        "sc_iterations": int(feedback["iterations"]),
        "fixed_is_mu_ha": float(feedback["fixed_is_mu_ha"]),
        "history_iteration": np.asarray(
            [int(item["iteration"]) for item in history],
            dtype=int,
        ),
        "history_max_g_change": np.asarray(
            [float(item["max_g_change"]) for item in history],
            dtype=float,
        ),
        "history_max_v_corr_change_ha": np.asarray(
            [float(item["max_v_corr_change_ha"]) for item in history],
            dtype=float,
        ),
        "history_max_v_corr_residual_ha": np.asarray(
            [float(item["max_v_corr_residual_ha"]) for item in history],
        ),
        "history_inner_full_refined": np.asarray(
            [bool(item["inner_full_refined"]) for item in history],
        ),
    }


def recompute_state(config) -> dict[str, np.ndarray]:
    """Run the public Otter API and stage a fresh local candidate."""
    solved = {model: _solve_model(replace(config, electronic_model=model)) for model in MODELS}
    state = _pack_state(
        solved,
        element=ELEMENT,
        models=MODELS,
        rho_g_cc=RHO_G_CC,
        structures=STRUCTURES,
        te_ev=TE_EV,
        ti_ev=TI_EV,
    )
    CANDIDATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CANDIDATE_PATH, **state)
    print(f"Saved IS and SC results to {CANDIDATE_PATH}")
    return state


def level_rows(
    state: dict[str, np.ndarray],
    structure: str,
) -> list[dict[str, float | str]]:
    """Return the finite KS levels for one structure model."""
    structure_key = str(structure).strip().lower()
    if structure_key not in STRUCTURES:
        raise ValueError("structure must be 'is' or 'sc'.")
    prefix = f"qm_{structure_key}_"
    symbols = ("s", "p", "d", "f", "g", "h")
    rows: list[dict[str, float | str]] = []
    for l_value, n_index, energy, fd, occupation in zip(
        state[prefix + "bound_l"],
        state[prefix + "bound_n_index"],
        state[prefix + "bound_energy_ha"],
        state[prefix + "bound_fd"],
        state[prefix + "bound_occ_deg_fd"],
        strict=True,
    ):
        l_int = int(l_value)
        principal_n = int(n_index) + l_int
        label = (
            f"{principal_n}{symbols[l_int]}"
            if l_int < len(symbols)
            else f"n={principal_n}, l={l_int}"
        )
        rows.append(
            {
                "level": label,
                "energy_ha": float(energy),
                "energy_ev": HA_TO_EV * float(energy),
                "fd": float(fd),
                "occupation": float(occupation),
            }
        )
    return rows


def print_summary(state: dict[str, np.ndarray]) -> None:
    """Print chemical potentials, ionisation, timings, and KS levels."""
    print(
        f"\n{ELEMENT}: rho={RHO_G_CC:g} g/cc, Te={TE_EV:g} eV, Ti={TI_EV:g} eV"
        "\nSC status: experimental; Starrett--Saumon (2014), "
        "Sec. 2.4, Eqs. (19)--(20)."
    )
    print(
        "\nmodel             path      mu [Ha]       Zbar       "
        "HNC residual   total wall time [s]"
    )
    print("-" * 87)
    mu = np.asarray(state["mu_ha"], dtype=float)
    zbar = np.asarray(state["zbar_partition"], dtype=float)
    residual = np.asarray(state["hnc_residual"], dtype=float)
    for model_index, model_name in enumerate(
        state["model_display_labels"].tolist()
    ):
        values = (
            (
                "IS",
                float(state["is_elapsed_s"][model_index]),
            ),
            (
                "SC",
                float(state["sc_total_elapsed_s"][model_index]),
            ),
        )
        for structure_index, (path_name, elapsed) in enumerate(values):
            print(
                f"{model_name:<17s} {path_name:<5s} "
                f"{mu[model_index, structure_index]:12.8f} "
                f"{zbar[model_index, structure_index]:10.6f} "
                f"{residual[model_index, structure_index]:14.3e} "
                f"{elapsed:15.2f}"
            )

    print("SC total = initial IS calculation + SC feedback stage.")

    is_levels = {row["level"]: row for row in level_rows(state, "is")}
    sc_levels = {row["level"]: row for row in level_rows(state, "sc")}
    labels = list(dict.fromkeys([*is_levels, *sc_levels]))
    print(
        "\nKS-DFT finite bound levels"
        "\nlevel    E_IS [Ha]    E_SC [Ha]    FD_IS      FD_SC"
    )
    print("-" * 57)
    for label in labels:
        is_row = is_levels.get(label)
        sc_row = sc_levels.get(label)
        print(
            f"{label:<6s} "
            f"{float(is_row['energy_ha']) if is_row else np.nan:11.6f} "
            f"{float(sc_row['energy_ha']) if sc_row else np.nan:11.6f} "
            f"{float(is_row['fd']) if is_row else np.nan:10.6f} "
            f"{float(sc_row['fd']) if sc_row else np.nan:10.6f}"
        )
    print(
        "Thomas--Fermi is a semiclassical density model and has no "
        "discrete KS-level table.\n"
    )


def plot_results(state):
    print_summary(state)


    # Ion structure.

    r = np.asarray(state["r_bohr"], dtype=float)
    k = np.asarray(state["k_bohr_inv"], dtype=float)
    gii = np.asarray(state["gii_r"], dtype=float)
    sii = np.asarray(state["sii_k"], dtype=float)
    model_names = tuple(state["model_display_labels"].tolist())
    structure_names = ("IS", "SC (experimental)")
    structure_styles = (
        dict(MODEL_STYLES["is"]),
        dict(MODEL_STYLES["sc"]),
    )
    r_mask = r <= 10.0
    k_mask = k <= 6.0

    with style_context("thesis", palette="bing"):
        fig_structure, axes = plt.subplots(
            2,
            2,
            figsize=grid_figsize(2, 2),
            sharex="col",
        )
        for model_index, model_name in enumerate(model_names):
            for structure_index, structure_name in enumerate(structure_names):
                style = structure_styles[structure_index]
                axes[model_index, 0].plot(
                    r[r_mask],
                    gii[model_index, structure_index, r_mask],
                    label=structure_name,
                    **style,
                )
                axes[model_index, 1].plot(
                    k[k_mask],
                    sii[model_index, structure_index, k_mask],
                    label=structure_name,
                    **style,
                )
            axes[model_index, 0].set_ylabel(
                model_name + "\n" + r"$g_{ii}(r)$"
            )
            axes[model_index, 1].set_ylabel(r"$S_{ii}(k)$")
            axes[model_index, 0].axhline(
                1.0, color="0.55", ls=":", lw=0.9
            )
            axes[model_index, 1].axhline(
                1.0, color="0.55", ls=":", lw=0.9
            )
            axes[model_index, 0].set_xlim(-0.5, 10.0)
            axes[model_index, 1].set_xlim(0.0, 6.0)
            for axis in axes[model_index]:
                axis.legend()
        axes[0, 0].set_title("Pair distribution")
        axes[0, 1].set_title("Static structure factor")
        axes[-1, 0].set_xlabel(r"$r$ [Bohr]")
        axes[-1, 1].set_xlabel(r"$k$ [Bohr$^{-1}$]")
        fig_structure.suptitle(
            rf"{ELEMENT}: $\rho={RHO_G_CC:g}$ g cm$^{{-3}}$, $T_e={TE_EV:g}$ eV, $T_i={TI_EV:g}$ eV",
            y=0.985,
        )
        fig_structure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        save_figure(
            fig_structure,
            FIGURE_DIR / "al_is_sc_ionic_structure",
            close=False,
        )


    # KS-DFT level shifts.

    is_level_map = {row["level"]: row for row in level_rows(state, "is")}
    sc_level_map = {row["level"]: row for row in level_rows(state, "sc")}
    all_level_names = list(dict.fromkeys([*is_level_map, *sc_level_map]))
    deep_levels = [name for name in all_level_names if name == "1s"]
    valence_levels = [name for name in all_level_names if name != "1s"]


    def _draw_level_paths(
        axis: Any,
        labels: list[str],
        *,
        title: str,
    ) -> None:
        for color, label in zip(PALETTES["bing"][1:], labels, strict=False):
            is_row = is_level_map.get(label)
            sc_row = sc_level_map.get(label)
            values = [
                np.nan if is_row is None else float(is_row["energy_ev"]),
                np.nan if sc_row is None else float(sc_row["energy_ev"]),
            ]
            axis.plot(
                (0.0, 1.0),
                values,
                color=color,
                marker="o",
                ms=6.0,
                label=label,
            )
        axis.set(
            xticks=(0.0, 1.0),
            xticklabels=("IS", "SC"),
            ylabel="KS energy [eV]",
            title=title,
        )
        axis.set_xlim(-0.25, 1.25)
        axis.legend()


    with style_context("thesis", palette="bing"):
        fig_levels, level_axes = plt.subplots(
            1,
            2,
            figsize=grid_figsize(1, 2),
        )
        _draw_level_paths(
            level_axes[0],
            deep_levels,
            title="Deep level",
        )
        _draw_level_paths(
            level_axes[1],
            valence_levels,
            title="Valence levels",
        )
        fig_levels.suptitle(
            "KS-DFT bound levels under IS and experimental SC feedback",
            y=0.985,
        )
        fig_levels.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        save_figure(
            fig_levels,
            FIGURE_DIR / "al_is_sc_bound_levels",
            close=False,
        )


    # Runtime and SC convergence.

    is_time = np.asarray(state["is_elapsed_s"], dtype=float)
    sc_total_time = np.asarray(state["sc_total_elapsed_s"], dtype=float)
    x = np.arange(len(model_names), dtype=float)
    width = 0.34

    with style_context("thesis", palette="bing"):
        fig_convergence, (ax_time, ax_history) = plt.subplots(
            1,
            2,
            figsize=grid_figsize(1, 2),
        )
        for offset, values, label, color in (
            (-0.5 * width, is_time, "IS", PALETTES["bing"][1]),
            (
                0.5 * width,
                sc_total_time,
                "SC",
                PALETTES["bing"][2],
            ),
        ):
            bars = ax_time.bar(
                x + offset,
                values,
                width,
                label=label,
                color=color,
            )
            ax_time.bar_label(bars, fmt="%.2f s", padding=2, fontsize=9)
        ax_time.set(
            xticks=x,
            xticklabels=model_names,
            ylabel="total wall time [s]",
            title="Recorded total wall time",
        )
        ax_time.set_ylim(
            0.0,
            1.18 * float(max(np.max(is_time), np.max(sc_total_time))),
        )
        ax_time.legend()

        for model, model_name, color in zip(
            MODELS,
            model_names,
            PALETTES["bing"][1:3],
            strict=True,
        ):
            iteration = np.asarray(
                state[f"{model}_sc_history_iteration"], dtype=int
            )
            dg = np.asarray(
                state[f"{model}_sc_history_max_g_change"], dtype=float
            )
            dv = np.asarray(
                state[f"{model}_sc_history_max_v_corr_residual_ha"],
                dtype=float,
            )
            ax_history.semilogy(
                iteration,
                dg,
                color=color,
                marker="o",
                ms=4.5,
                label=model_name + r" $\max|\Delta g|$",
            )
            ax_history.semilogy(
                iteration,
                dv,
                color=color,
                ls="--",
                marker="s",
                ms=4.0,
                label=model_name + r" $\max|V^C_{\rm out}-V^C_{\rm in}|$ [Ha]",
            )
        ax_history.axhline(
            SC_CONTROLS.g_tol,
            color="0.45",
            ls=":",
            lw=1.0,
            label="tolerance",
        )
        ax_history.set(
            xlabel="SC outer iteration",
            ylabel="maximum change",
            title="Experimental SC convergence",
        )
        ax_history.legend(fontsize=8.5)
        fig_convergence.suptitle(
            rf"{ELEMENT}: $\rho={RHO_G_CC:g}$ g cm$^{{-3}}$, $T_e={TE_EV:g}$ eV, $T_i={TI_EV:g}$ eV",
            y=0.985,
        )
        fig_convergence.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        save_figure(
            fig_convergence,
            FIGURE_DIR / "al_is_sc_timing_convergence",
            close=False,
        )

    plt.show()


def _extract_path(
    workflow: dict[str, Any]
) -> dict[str, Any]:
    """Extract the quantities retained by this example."""
    electronic = workflow["electronic"]["species"][0]["result"]
    ion = dict(workflow["ion"])
    r = np.asarray(ion["r"], dtype=float)
    k = np.asarray(ion["k"], dtype=float)
    r_mask = r <= workflow["configuration"]["state_r_max_bohr"]
    k_mask = k <= workflow["configuration"]["state_k_max_bohr_inv"]
    return {
        "r": r[r_mask],
        "k": k[k_mask],
        "gii": np.asarray(ion["gij_r"][0, 0], dtype=float)[r_mask],
        "sii": np.asarray(ion["sij_k"][0, 0], dtype=float)[k_mask],
        "mu": float(electronic["mu"]),
        "zbar": np.asarray(ion["zbar_partition"]).item(),
        "hnc_residual": float(ion["hnc_output_residual"]),
        "levels": _finite_bound_levels(electronic),
    }


def _interpolate(
    target: np.ndarray,
    source: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    return np.interp(
        np.asarray(target, dtype=float),
        np.asarray(source, dtype=float),
        np.asarray(values, dtype=float),
    )


def _pack_state(
    by_model: dict[str, dict[str, Any]],
    *,
    element,
    models,
    rho_g_cc,
    structures,
    te_ev,
    ti_ev,
) -> dict[str, np.ndarray]:
    """Pack recomputed results in the reviewed, pickle-free schema."""
    r = np.asarray(by_model["qm"]["is"]["r"], dtype=float)
    k = np.asarray(by_model["qm"]["is"]["k"], dtype=float)
    gii = np.empty((len(models), len(structures), r.size), dtype=float)
    sii = np.empty((len(models), len(structures), k.size), dtype=float)
    mu = np.empty((len(models), len(structures)), dtype=float)
    zbar = np.empty_like(mu)
    hnc_residual = np.empty_like(mu)

    for model_index, model in enumerate(models):
        for structure_index, structure in enumerate(structures):
            path = by_model[model][structure]
            gii[model_index, structure_index] = _interpolate(r, path["r"], path["gii"])
            sii[model_index, structure_index] = _interpolate(k, path["k"], path["sii"])
            mu[model_index, structure_index] = float(path["mu"])
            zbar[model_index, structure_index] = float(path["zbar"])
            hnc_residual[model_index, structure_index] = float(path["hnc_residual"])

    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray(SCHEMA),
        "example_id": np.asarray("al_is_sc_comparison"),
        "storage_profile": np.asarray("gallery_analysis"),
        "element_symbol": np.asarray(element),
        "rho_g_cc": np.asarray(rho_g_cc),
        "te_ev": np.asarray(te_ev),
        "ti_ev": np.asarray(ti_ev),
        "model_labels": np.asarray(models),
        "model_display_labels": np.asarray(MODEL_DISPLAY_LABELS),
        "structure_labels": np.asarray(structures),
        "sc_status": np.asarray("experimental"),
        "sc_reference": np.asarray("Starrett and Saumon 2014 Sec. 2.4 Eqs. (19)-(20)"),
        "r_bohr": r,
        "k_bohr_inv": k,
        "gii_r": gii,
        "sii_k": sii,
        "mu_ha": mu,
        "zbar_partition": zbar,
        "hnc_residual": hnc_residual,
        "is_elapsed_s": np.asarray(
            [by_model[model]["is_elapsed_s"] for model in models]
        ),
        "sc_extension_elapsed_s": np.asarray(
            [by_model[model]["sc_extension_elapsed_s"] for model in models]
        ),
        "sc_total_elapsed_s": np.asarray(
            [by_model[model]["sc_total_elapsed_s"] for model in models]
        ),
        "sc_converged": np.asarray(
            [by_model[model]["sc_converged"] for model in models],
            dtype=bool,
        ),
        "sc_iterations": np.asarray(
            [by_model[model]["sc_iterations"] for model in models],
            dtype=int,
        ),
        "fixed_is_mu_ha": np.asarray(
            [by_model[model]["fixed_is_mu_ha"] for model in models]
        ),
        "tf_discrete_ks_levels_defined": np.asarray(False),
    }
    for model in models:
        for structure in structures:
            levels = by_model[model][structure]["levels"]
            for name, values in levels.items():
                payload[f"{model}_{structure}_{name}"] = np.asarray(values)
        payload[f"{model}_sc_history_iteration"] = np.asarray(
            by_model[model]["history_iteration"]
        )
        payload[f"{model}_sc_history_max_g_change"] = np.asarray(
            by_model[model]["history_max_g_change"]
        )
        payload[f"{model}_sc_history_max_v_corr_change_ha"] = np.asarray(
            by_model[model]["history_max_v_corr_change_ha"]
        )
        for field in ("history_max_v_corr_residual_ha", "history_inner_full_refined"):
            payload[f"{model}_sc_{field}"] = np.asarray(by_model[model][field])
    return payload


def validate_state(
    state: dict[str, np.ndarray], *, models, structures, hnc_tol
) -> None:
    """Reject an incompatible or unconverged stored result."""
    if str(state["schema_version"].item()) != SCHEMA:
        raise ValueError("Unsupported Al IS/SC state schema.")
    if tuple(state["model_labels"].tolist()) != models:
        raise ValueError("Expected QM and TF model ordering.")
    if tuple(state["structure_labels"].tolist()) != structures:
        raise ValueError("Expected IS and SC structure ordering.")
    if str(state["sc_status"].item()) != "experimental":
        raise ValueError("SC must remain explicitly labelled experimental.")
    if not np.all(np.asarray(state["sc_converged"], dtype=bool)):
        raise ValueError("An experimental SC calculation is unconverged.")
    if np.any(
        np.asarray(state["hnc_residual"], dtype=float)
        > hnc_tol
    ):
        raise ValueError("An HNC residual exceeds the documented tolerance.")
    r = np.asarray(state["r_bohr"], dtype=float)
    k = np.asarray(state["k_bohr_inv"], dtype=float)
    if (
        r.ndim != 1
        or k.ndim != 1
        or not np.all(np.diff(r) > 0.0)
        or not np.all(np.diff(k) > 0.0)
    ):
        raise ValueError("Stored r and k grids must be strictly increasing.")
    if np.asarray(state["gii_r"]).shape != (2, 2, r.size):
        raise ValueError("Unexpected gii_r dimensions.")
    if np.asarray(state["sii_k"]).shape != (2, 2, k.size):
        raise ValueError("Unexpected sii_k dimensions.")
    fixed_mu = np.asarray(state["fixed_is_mu_ha"], dtype=float)
    mu = np.asarray(state["mu_ha"], dtype=float)
    np.testing.assert_allclose(mu[:, 0], fixed_mu, atol=2.0e-10, rtol=0.0)
    np.testing.assert_allclose(mu[:, 1], fixed_mu, atol=2.0e-10, rtol=0.0)
    if bool(state["tf_discrete_ks_levels_defined"]):
        raise ValueError("Thomas--Fermi cannot define discrete KS levels.")


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_al_is_sc_comparison/thumbnail.png"
