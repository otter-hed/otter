"""Carbon: local-field-correction sensitivity"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from otter import (
    PlasmaWorkflowConfig,
    continue_plasma_workflow_from_electronic_result,
    solve_plasma_workflow,
)
from otter.io import save_npz_atomic
from otter.ionic import decompose_effective_pair_potential_k
from otter.plotting import grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "C"
RHO_G_CC = 5.0
TE_VALUES_EV = (2.0, 100.0)
TI_VALUES_EV = TE_VALUES_EV
LFC_MODELS = (
    "none",
    "hubbard",
    "utsumiichimaru",
    "chabrier1990",
    "gregori2007",
)
over_write = {
    "hnc_tol": 1e-05,
}
# =============================================================================


def main() -> None:
    states = solve_all_states()
    plot_results(states)


REFERENCE_LFC = "chabrier1990"


MODEL_LABELS = {
    "none": "RPA",
    "hubbard": "Hubbard",
    "utsumiichimaru": "Utsumi–Ichimaru",
    "chabrier1990": "Chabrier-1990",
    "gregori2007": "Gregori interpolation",
}


OUTPUT_DIR = Path.cwd() / "benchmarks" / "outputs" / "carbon_lfc_sensitivity"
CANDIDATE_DIR = OUTPUT_DIR / "gallery_recomputed"
FIGURE_DIR = OUTPUT_DIR / "figures"


def solve_temperature(temperature_ev: float, *, ion_temperature_ev=None) -> dict[str, np.ndarray]:
    """Solve one KS state, then reuse it for every LFC/QOZ/HNC branch."""
    electronic_started = time.perf_counter()
    ti = temperature_ev if ion_temperature_ev is None else ion_temperature_ev
    config = PlasmaWorkflowConfig(
        elements=[ELEMENT], temperature_ev=temperature_ev, rho_g_cc=RHO_G_CC, **over_write,
    )
    shared = solve_plasma_workflow(config)
    electronic_elapsed_s = time.perf_counter() - electronic_started
    electronic_kind = str(shared["electronic"]["kind"])
    electronic = shared["electronic"]["species"][0]["result"]
    _validate_electronic(electronic)

    ion_results: list[dict[str, Any]] = []
    ion_elapsed_s: list[float] = []
    for model in LFC_MODELS:
        ion_started = time.perf_counter()
        workflow = continue_plasma_workflow_from_electronic_result(
            replace(config, ion_temperature_ev=ti, qoz_response_lfc_model=model),
            electronic_kind=electronic_kind,
            electronic_result=electronic,
        )
        ion_elapsed_s.append(time.perf_counter() - ion_started)
        ion = dict(workflow["ion"])
        if not ion["hnc_converged"]:
            raise RuntimeError(f"{model}: HNC did not converge.")
        ion_results.append(ion)

    electronic_r = np.asarray(electronic["r"], dtype=float)
    electronic_mask = electronic_r <= config.state_r_max_bohr
    r, k = ion_results[0]["r"], ion_results[0]["k"]
    r_mask = r <= config.state_r_max_bohr
    k_mask = k <= config.state_k_max_bohr_inv

    return {
        "schema_version": np.asarray("otter_gallery_carbon_lfc_v1"),
        "rho_g_cc": np.asarray(RHO_G_CC),
        "element": np.asarray(ELEMENT),
        "temperature_ev": np.asarray(float(temperature_ev)),
        "ion_temperature_ev": np.asarray(float(ti)),
        "model_labels": np.asarray(LFC_MODELS),
        "reference_model": np.asarray(REFERENCE_LFC),
        "electronic_elapsed_s": np.asarray(electronic_elapsed_s),
        "ion_elapsed_s": np.asarray(ion_elapsed_s),
        "electronic_r_bohr": electronic_r[electronic_mask],
        "n_bound_bohr3": np.asarray(electronic["n_bound"])[electronic_mask],
        "n_ion_bohr3": np.asarray(electronic["n_ion"])[electronic_mask],
        "n_scr_bohr3": np.asarray(electronic["n_scr"])[electronic_mask],
        "r_bohr": r[r_mask],
        "k_bohr_inv": k[k_mask],
        "gii_r": np.asarray([ion["gij_r"][0, 0, r_mask] for ion in ion_results]),
        "sii_k": np.asarray([ion["sij_k"][0, 0, k_mask] for ion in ion_results]),
        "vii_k_ha_bohr3": np.asarray(
            [ion["vij_k"][0, 0, k_mask] for ion in ion_results]
        ),
        "chi_ee_k": np.asarray(
            [ion["chi_ee_k"][k_mask] for ion in ion_results]
        ),
        "gee_k": np.asarray([ion["gee_k"][k_mask] for ion in ion_results]),
        "n_scr_k": ion_results[0]["n_scr_k"][0, k_mask],
        "chi0_k": ion_results[0]["chi0_k"][k_mask],
        "zbar_qoz": np.asarray(
            [np.asarray(ion["zbar_qoz"]).item() for ion in ion_results]
        ),
        "hnc_output_residual": np.asarray(
            [float(ion["hnc_output_residual"]) for ion in ion_results]
        ),
    }


def solve_all_states() -> list[dict[str, np.ndarray]]:
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    states = []
    for temperature, ti in zip(TE_VALUES_EV, TI_VALUES_EV, strict=True):
        state = solve_temperature(temperature, ion_temperature_ev=ti)
        token = (f"{temperature:g}" if ti == temperature else f"{temperature:g}_Ti{ti:g}").replace(".", "p")
        rho = f"{RHO_G_CC:g}".replace(".", "p")
        save_npz_atomic(CANDIDATE_DIR / f"{ELEMENT}_rho{rho}gcc_T{token}eV_lfc.npz", state)
        states.append(state)
    return states


def plot_results(states):
    symbol = str(states[0].get("element", "C"))
    rho = float(states[0]["rho_g_cc"])
    model_labels = LFC_MODELS
    reference_index = model_labels.index(REFERENCE_LFC)
    print(
        f"{'T[eV]':>7s} {'model':>18s} {'max|dg|':>11s} "
        f"{'max|dS|':>11s} {'max|dV|[Ha Bohr^3]':>20s}"
    )
    for state in states:
        r = np.asarray(state["r_bohr"], dtype=float)
        k = np.asarray(state["k_bohr_inv"], dtype=float)
        for model_index, model in enumerate(model_labels):
            dg = np.asarray(state["gii_r"])[model_index] - np.asarray(
                state["gii_r"]
            )[reference_index]
            ds = np.asarray(state["sii_k"])[model_index] - np.asarray(
                state["sii_k"]
            )[reference_index]
            dv = np.asarray(state["vii_k_ha_bohr3"])[model_index] - np.asarray(
                state["vii_k_ha_bohr3"]
            )[reference_index]
            print(
                f"{float(state['temperature_ev']):7.1f} "
                f"{model:>18s} "
                f"{np.max(np.abs(dg[r <= 20.0])):11.5f} "
                f"{np.max(np.abs(ds[k <= 6.0])):11.5f} "
                f"{np.max(np.abs(dv[k <= 6.0])):20.5f}"
            )

    cold_state = min(states, key=lambda item: float(item["temperature_ev"]))
    cold_low_k = low_k_decomposition(cold_state)
    cold_k = np.asarray(cold_state["k_bohr_inv"], dtype=float)
    cold_chi = np.asarray(cold_state["chi_ee_k"], dtype=float)
    cold_vii = np.asarray(cold_state["vii_k_ha_bohr3"], dtype=float)
    first_mode = 0
    print(
        "\nLow-k audit at "
        f"T={float(cold_state['temperature_ev']):g} eV, "
        f"k={cold_k[first_mode]:.8f} Bohr^-1"
    )
    print(
        f"{'model':>18s} {'chi_ee':>14s} {'dchi/chi_ref[%]':>18s} "
        f"{'G/k^2[Bohr^2]':>18s} {'V_LFC':>12s} {'V_ii':>12s}"
    )
    for model_index, model in enumerate(model_labels):
        relative_chi = 100.0 * (
            cold_chi[model_index, first_mode]
            / cold_chi[reference_index, first_mode]
            - 1.0
        )
        print(
            f"{model:>18s} "
            f"{cold_chi[model_index, first_mode]:14.7e} "
            f"{relative_chi:18.7e} "
            f"{cold_low_k['g_over_k2'][model_index, first_mode]:18.7e} "
            f"{cold_low_k['lfc'][model_index, first_mode]:12.5f} "
            f"{cold_vii[model_index, first_mode]:12.5f}"
        )


    with style_context("thesis", palette="bing"):
        fig_density, density_axes = plt.subplots(
            1,
            len(states),
            figsize=grid_figsize(1, len(states)),
            squeeze=False,
        )
        for axis, state in zip(density_axes[0], states, strict=True):
            electronic_r = np.asarray(state["electronic_r_bohr"], dtype=float)
            shell_weight = 4.0 * np.pi * electronic_r**2
            mask = electronic_r <= 12.0
            for key, label in (
                ("n_bound_bohr3", r"$n_{\rm bound}$"),
                ("n_ion_bohr3", r"$n_{\rm ion}$"),
                ("n_scr_bohr3", r"$n_{\rm scr}$"),
            ):
                axis.plot(
                    electronic_r[mask],
                    (shell_weight * np.asarray(state[key], dtype=float))[mask],
                    label=label,
                )
            axis.set(
                xlim=(-0.5, 12.0),
                xlabel=r"$r$ [Bohr]",
                ylabel=r"$4\pi r^2n(r)$ [Bohr$^{-1}$]",
                title=rf"$T_e={float(state['temperature_ev']):g}$ eV",
            )
        density_axes[0, 0].legend(frameon=False)
        fig_density.suptitle(
            rf"{symbol}, $\rho={rho:g}$ g cm$^{{-3}}$: shared KS densities",
            y=0.985,
        )
        fig_density.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        save_figure(
            fig_density,
            FIGURE_DIR / "carbon_lfc_electronic_structure",
            close=False,
        )


    with style_context("thesis", palette="bing"):
        colors = dict(
            zip(model_labels, plt.rcParams["axes.prop_cycle"].by_key()["color"])
        )
        fig_response, response_axes = plt.subplots(
            len(states),
            4,
            figsize=grid_figsize(len(states), 4),
            squeeze=False,
        )
        for row, state in enumerate(states):
            k = np.asarray(state["k_bohr_inv"], dtype=float)
            decomposition = low_k_decomposition(state)
            response_axes[row, 1].plot(
                k,
                np.asarray(state["chi0_k"], dtype=float),
                color="0.25",
                ls=":",
                label=r"shared $\chi^0_{ee}$",
            )
            for model_index, model in enumerate(model_labels):
                label = MODEL_LABELS[model]
                color = colors[model]
                response_axes[row, 0].plot(
                    k,
                    np.asarray(state["gee_k"], dtype=float)[model_index],
                    color=color,
                    label=label,
                )
                response_axes[row, 1].plot(
                    k,
                    np.asarray(state["chi_ee_k"], dtype=float)[model_index],
                    color=color,
                    label=label,
                )
                response_axes[row, 2].plot(
                    k,
                    decomposition["g_over_k2"][model_index],
                    color=color,
                    label=label,
                )
                response_axes[row, 3].plot(
                    k,
                    np.asarray(state["vii_k_ha_bohr3"], dtype=float)[model_index],
                    color=color,
                    label=label,
                )
            temperature = float(state["temperature_ev"])
            response_axes[row, 0].set_ylabel(
                rf"{temperature:g} eV" + "\n" + r"$G_{ee}(k)$"
            )
            response_axes[row, 1].set_ylabel(
                r"$\chi_{ee}$ [Bohr$^{-3}$ Ha$^{-1}$]"
            )
            response_axes[row, 2].set_ylabel(
                r"$G_{ee}(k)/k^2$ [Bohr$^2$]"
            )
            response_axes[row, 3].set_ylabel(
                r"$V_{ii}$ [Ha Bohr$^3$]"
            )
            for axis in response_axes[row]:
                axis.set_xlim(0.0, 6.0)
        for axis, title in zip(
            response_axes[0],
            (
                r"$G_{ee}(k)$",
                r"$\chi_{ee}(k)$",
                r"$G_{ee}(k)/k^2$",
                r"$V_{ii}(k)$",
            ),
            strict=True,
        ):
            axis.set_title(title)
        for axis in response_axes[-1]:
            axis.set_xlabel(r"$k$ [Bohr$^{-1}$]")
        handles, labels = response_axes[0, 0].get_legend_handles_labels()
        fig_response.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=5,
            frameon=False,
        )
        fig_response.suptitle(
            rf"{symbol}, $\rho={rho:g}$ g cm$^{{-3}}$: LFC response chain",
            y=0.985,
        )
        fig_response.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
        save_figure(
            fig_response,
            FIGURE_DIR / "carbon_lfc_response",
            close=False,
        )


    with style_context("thesis", palette="bing"):
        colors = dict(
            zip(model_labels, plt.rcParams["axes.prop_cycle"].by_key()["color"])
        )
        fig_low_k, low_k_axes = plt.subplots(
            2,
            2,
            figsize=grid_figsize(2, 2),
            squeeze=False,
        )
        k_zoom = 1.2  # Bohr⁻¹
        low_k_mask = cold_k <= k_zoom
        shared_non_lfc = np.asarray(cold_low_k["shared_non_lfc"], dtype=float)
        if not np.allclose(
            shared_non_lfc,
            shared_non_lfc[reference_index],
            rtol=1.0e-12,
            atol=1.0e-10,
        ):
            raise RuntimeError("Expected a shared low-k charge/chi0 term.")
        for model_index, model in enumerate(model_labels):
            label = MODEL_LABELS[model]
            color = colors[model]
            plot_options = {
                "color": color,
                "label": label,
                "marker": "o",
                "markevery": [0],
                "ms": 4.0,
            }
            low_k_axes[0, 0].plot(
                cold_k[low_k_mask],
                cold_chi[model_index, low_k_mask],
                **plot_options,
            )
            low_k_axes[0, 1].plot(
                cold_k[low_k_mask],
                100.0
                * (
                    cold_chi[model_index, low_k_mask]
                    / cold_chi[reference_index, low_k_mask]
                    - 1.0
                ),
                **plot_options,
            )
            low_k_axes[1, 0].plot(
                cold_k[low_k_mask],
                cold_low_k["lfc"][model_index, low_k_mask],
                **plot_options,
            )
            low_k_axes[1, 1].plot(
                cold_k[low_k_mask],
                cold_vii[model_index, low_k_mask],
                **plot_options,
            )
        low_k_axes[0, 0].set(
            ylabel=r"$\chi_{ee}$ [Bohr$^{-3}$ Ha$^{-1}$]",
            title=r"Interacting response $\chi_{ee}(k)$",
        )
        low_k_axes[0, 1].set(
            ylabel=r"relative $\chi_{ee}$ difference [%]",
            title="Relative difference from Chabrier-1990",
        )
        low_k_axes[1, 0].set(
            xlabel=r"$k$ [Bohr$^{-1}$]",
            ylabel=r"$V_{\rm LFC}$ [Ha Bohr$^3$]",
            title=r"LFC term in $V_{ii}(k)$",
        )
        low_k_axes[1, 1].set(
            xlabel=r"$k$ [Bohr$^{-1}$]",
            ylabel=r"$V_{ii}$ [Ha Bohr$^3$]",
            title=r"Total $V_{ii}(k)$",
        )
        for axis in low_k_axes.flat:
            axis.set_xlim(0.0, k_zoom)
        low_k_axes[0, 1].axhline(0.0, color="0.55", lw=0.8, ls=":")
        handles, labels = low_k_axes[1, 1].get_legend_handles_labels()
        fig_low_k.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=3,
            frameon=False,
        )
        fig_low_k.suptitle(
            rf"{symbol}, $\rho={rho:g}$ g cm$^{{-3}}$, "
            rf"$T_e={float(cold_state['temperature_ev']):g}$ eV: "
            r"small-$k$ LFC decomposition",
            y=0.99,
        )
        fig_low_k.tight_layout(rect=(0.0, 0.0, 1.0, 0.85))
        save_figure(
            fig_low_k,
            FIGURE_DIR / "carbon_lfc_low_k_audit",
            close=False,
        )


    with style_context("thesis", palette="bing"):
        colors = dict(
            zip(model_labels, plt.rcParams["axes.prop_cycle"].by_key()["color"])
        )
        fig_ionic, ionic_axes = plt.subplots(
            len(states),
            2,
            figsize=grid_figsize(len(states), 2),
            squeeze=False,
        )
        for row, state in enumerate(states):
            r = np.asarray(state["r_bohr"], dtype=float)
            k = np.asarray(state["k_bohr_inv"], dtype=float)
            for model_index, model in enumerate(model_labels):
                label = MODEL_LABELS[model]
                color = colors[model]
                ionic_axes[row, 0].plot(
                    r,
                    np.asarray(state["gii_r"], dtype=float)[model_index],
                    color=color,
                    label=label,
                )
                ionic_axes[row, 1].plot(
                    k,
                    np.asarray(state["sii_k"], dtype=float)[model_index],
                    color=color,
                    label=label,
                )
            temperature = float(state["temperature_ev"])
            ti = float(state.get("ion_temperature_ev", temperature))
            ionic_axes[row, 0].set_ylabel(
                rf"$T_e={temperature:g},\ T_i={ti:g}$ eV" + "\n" + r"$g_{ii}(r)$"
            )
            ionic_axes[row, 0].set_xlim(-0.5, 12.0)
            ionic_axes[row, 1].set_xlim(0.0, 6.0)
            ionic_axes[row, 1].axhline(1.0, color="0.55", lw=0.8, ls=":")
        ionic_axes[0, 0].set_title(r"$g_{ii}(r)$")
        ionic_axes[0, 1].set_title(r"$S_{ii}(k)$")
        ionic_axes[-1, 0].set_xlabel(r"$r$ [Bohr]")
        ionic_axes[-1, 1].set_xlabel(r"$k$ [Bohr$^{-1}$]")
        handles, labels = ionic_axes[0, 0].get_legend_handles_labels()
        fig_ionic.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=5,
            frameon=False,
        )
        fig_ionic.suptitle(
            rf"{symbol}, $\rho={rho:g}$ g cm$^{{-3}}$: ionic LFC sensitivity",
            y=0.985,
        )
        fig_ionic.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
        save_figure(
            fig_ionic,
            FIGURE_DIR / "carbon_lfc_ionic_structure",
            close=False,
        )

    plt.show()


def _validate_electronic(electronic: dict[str, Any]) -> None:
    """Refuse to propagate an unreliable average atom into QOZ/HNC."""
    if electronic.get("stage2_converged") is not True:
        raise RuntimeError("The full carbon average atom did not converge.")
    if dict(electronic.get("ext_status", {})).get("converged") is not True:
        raise RuntimeError("The external carbon average atom did not converge.")
    status = str(electronic.get("threshold_state_status", "")).lower()
    if status == "unresolved":
        raise RuntimeError("The carbon threshold-state representation is unresolved.")


def low_k_decomposition(
    state: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Decompose the finite low-k potential for every LFC branch."""
    k = np.asarray(state["k_bohr_inv"], dtype=float)
    q = np.asarray(state["n_scr_k"], dtype=float)
    chi0 = np.asarray(state["chi0_k"], dtype=float)
    gee = np.asarray(state["gee_k"], dtype=float)
    zbar = np.asarray(state["zbar_qoz"], dtype=float)
    state_models = tuple(str(value) for value in state["model_labels"])
    if zbar.ndim == 0:
        zbar = np.full(len(state_models), float(zbar))
    if zbar.shape != (len(state_models),):
        raise ValueError("zbar_qoz must contain one value per LFC branch.")

    charge_terms: list[np.ndarray] = []
    lfc_terms: list[np.ndarray] = []
    chi0_terms: list[np.ndarray] = []
    for model_index in range(len(state_models)):
        charge, lfc, chi0_term = decompose_effective_pair_potential_k(
            n_scr_k=q[np.newaxis, :],
            zbar=np.asarray([zbar[model_index]], dtype=float),
            k=k,
            chi0_k=chi0,
            gee_k=gee[model_index],
        )
        charge_terms.append(charge[0, 0])
        lfc_terms.append(lfc[0, 0])
        chi0_terms.append(chi0_term[0, 0])

    charge_array = np.asarray(charge_terms)
    lfc_array = np.asarray(lfc_terms)
    chi0_array = np.asarray(chi0_terms)
    reconstructed = charge_array + lfc_array + chi0_array
    stored = np.asarray(state["vii_k_ha_bohr3"], dtype=float)
    if not np.allclose(reconstructed, stored, rtol=2.0e-11, atol=2.0e-9):
        raise RuntimeError("Stable low-k decomposition does not reproduce V_ii(k).")
    return {
        "g_over_k2": gee / k[np.newaxis, :] ** 2,
        "charge": charge_array,
        "lfc": lfc_array,
        "chi0": chi0_array,
        "shared_non_lfc": charge_array + chi0_array,
    }


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_carbon_lfc_sensitivity/thumbnail.png"
