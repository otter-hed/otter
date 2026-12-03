"""Aluminium KS-DFT and Thomas--Fermi comparison"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from otter import PlasmaWorkflowConfig, solve_plasma_workflow
from otter.io import save_npz_atomic
from otter.plotting import grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "Al"
RHO_G_CC = 8.1
TE_VALUES_EV = (1.0, 15.0, 50.0, 100.0)
TI_VALUES_EV = TE_VALUES_EV
ELECTRONIC_MODELS = ("qm", "tf")
over_write = {
    "hnc_tol": 1e-06,
    "hnc_closure_transform_tol": 0.001,
}
# =============================================================================


def main() -> None:
    states = solve_all_states()
    plot_results(states)


OUTPUT_DIR = (
    Path.cwd() / "benchmarks" / "outputs" / "al_qm_tf" / "gallery_recomputed"
)
FIGURE_DIR = Path.cwd() / "benchmarks" / "outputs" / "al_qm_tf" / "figures"


def solve_model(temperature_ev: float, model: str, *, ion_temperature_ev=None) -> dict[str, object]:
    """Run AA -> external pseudoatom -> QOZ/HNC for one electronic model."""
    config = PlasmaWorkflowConfig(
        elements=[ELEMENT], rho_g_cc=RHO_G_CC, temperature_ev=temperature_ev,
        ion_temperature_ev=temperature_ev if ion_temperature_ev is None else ion_temperature_ev,
        electronic_model=model, **over_write,
    )
    workflow = solve_plasma_workflow(config)
    electronic = workflow["electronic"]["species"][0]["result"]
    ion = workflow["ion"]
    ext_status = dict(electronic.get("ext_status", {}))
    if electronic.get("stage2_converged") is not True:
        raise RuntimeError(f"{model}: full average atom did not converge.")
    if ext_status.get("converged") is not True:
        raise RuntimeError(f"{model}: external average atom did not converge.")
    if ion.get("hnc_converged") is not True:
        raise RuntimeError(f"{model}: HNC did not reach a physical root.")
    return workflow


def solve_all_states() -> list[dict[str, np.ndarray]]:
    """Run all eight independent workflows and save compact gallery results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    states: list[dict[str, np.ndarray]] = []
    for temperature, ti in zip(TE_VALUES_EV, TI_VALUES_EV, strict=True):
        state = combine_live_models(
            float(temperature),
            {model: solve_model(temperature, model, ion_temperature_ev=ti) for model in ELECTRONIC_MODELS},
            electronic_models=ELECTRONIC_MODELS,
            element=ELEMENT,
            rho_g_cc=RHO_G_CC,
        )
        token = (f"{temperature:g}" if ti == temperature else f"{temperature:g}_Ti{ti:g}").replace(".", "p")
        rho = f"{RHO_G_CC:g}".replace(".", "p")
        path = OUTPUT_DIR / f"{ELEMENT}_rho{rho}gcc_T{token}eV_qm_tf.npz"
        save_npz_atomic(path, state)
        print(f"[saved] {path}")
        states.append(state)
    return states


def plot_results(states):
    print(f"{'rho':>6s} {'T[eV]':>7s} {'dZ(TF-KS)':>11s} {'RMSE(g)':>11s} {'RMSE(S)':>11s}")
    for state in states:
        dz = float(np.diff(np.asarray(state["zbar_partition"], dtype=float))[0])
        dg = np.diff(np.asarray(state["gii_r"], dtype=float), axis=0)[0]
        ds = np.diff(np.asarray(state["sii_k"], dtype=float), axis=0)[0]
        r_metric = np.asarray(state["r_ion_bohr"], dtype=float) <= 12.0
        k_metric = np.asarray(state["k_bohr_inv"], dtype=float) <= 6.0
        print(
            f"{float(state['rho_g_cc']):6.2f} "
            f"{float(state['temperature_ev']):7.1f} "
            f"{dz:11.5f} "
            f"{np.sqrt(np.mean(dg[r_metric]**2)):11.5f} "
            f"{np.sqrt(np.mean(ds[k_metric]**2)):11.5f}"
        )


    models = ELECTRONIC_MODELS
    labels = {"qm": "KS-DFT", "tf": "Thomas–Fermi"}

    with style_context("thesis", palette="bing"):
        colors = dict(
            zip(models, plt.rcParams["axes.prop_cycle"].by_key()["color"])
        )
        styles = {"qm": "-", "tf": "--"}
        fig_density, density_axes = plt.subplots(
            len(states),
            2,
            figsize=grid_figsize(len(states), 2),
            squeeze=False,
        )
        for row, state in enumerate(states):
            for model_index, model in enumerate(models):
                r_e = np.asarray(state[f"r_{model}_bohr"], dtype=float)
                shell_weight = 4.0 * np.pi * r_e**2
                n0 = float(np.asarray(state["n0_bohr3"])[model_index])
                density_mask = r_e <= 8.0
                screening_mask = r_e <= 12.0
                density_axes[row, 0].plot(
                    r_e[density_mask],
                    (
                        shell_weight
                        * (
                            np.asarray(
                                state[f"n_full_{model}_bohr3"],
                                dtype=float,
                            )
                            - n0
                        )
                    )[density_mask],
                    styles[model],
                    color=colors[model],
                    label=f"{labels[model]}: full-$n_0$",
                )
                density_axes[row, 1].plot(
                    r_e[screening_mask],
                    (
                        shell_weight
                        * np.asarray(state[f"n_scr_{model}_bohr3"], dtype=float)
                    )[screening_mask],
                    styles[model],
                    color=colors[model],
                    label=labels[model],
                )

            rho = float(state["rho_g_cc"])
            temperature = float(state["temperature_ev"])
            density_axes[row, 0].set_ylabel(
                rf"{rho:g} g cm$^{{-3}}$, {temperature:g} eV"
                + "\n"
                + r"$4\pi r^2 n(r)$ [Bohr$^{-1}$]"
            )
            density_axes[row, 0].set_xlim(-0.2, 4.0)
            density_axes[row, 1].set_xlim(-0.5, 12.0)

        density_titles = (r"$n_{\rm full}-n_0$", "screening density")
        for axis, title in zip(density_axes[0], density_titles, strict=True):
            axis.set_title(title)
            axis.legend(frameon=False)
        for axis in density_axes[-1]:
            axis.set_xlabel(r"$r$ [Bohr]")
        density_axes[0, 1].set_ylabel(
            r"$4\pi r^2 n_{\rm scr}$ [Bohr$^{-1}$]"
        )
        fig_density.suptitle(
            f"{states[0].get('element', 'Al')} electronic structure: "
            "KS-DFT versus Thomas–Fermi",
            y=0.985,
        )
        fig_density.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))


        fig_ionic, ionic_axes = plt.subplots(
            len(states),
            2,
            figsize=grid_figsize(len(states), 2),
            squeeze=False,
        )
        for row, state in enumerate(states):
            r_ion = np.asarray(state["r_ion_bohr"], dtype=float)
            k = np.asarray(state["k_bohr_inv"], dtype=float)
            for model_index, model in enumerate(models):
                ionic_axes[row, 0].plot(
                    r_ion,
                    np.asarray(state["gii_r"], dtype=float)[model_index],
                    styles[model],
                    color=colors[model],
                    label=labels[model],
                )
                ionic_axes[row, 1].plot(
                    k,
                    np.asarray(state["sii_k"], dtype=float)[model_index],
                    styles[model],
                    color=colors[model],
                    label=labels[model],
                )
            rho = float(state["rho_g_cc"])
            temperature = float(state["temperature_ev"])
            ti = float(state.get("ion_temperature_ev", temperature))
            ionic_axes[row, 0].set_ylabel(
                rf"{rho:g} g cm$^{{-3}}$, $T_e={temperature:g},\ T_i={ti:g}$ eV"
                + "\n" + r"$g_{ii}(r)$"
            )
            ionic_axes[row, 0].set_xlim(-0.5, 12.0)
            ionic_axes[row, 1].set_xlim(0.0, 6.0)
            ionic_axes[row, 1].axhline(1.0, color="0.45", lw=0.8, ls=":")
        ionic_axes[0, 0].set_title(r"$g_{ii}(r)$")
        ionic_axes[0, 1].set_title(r"$S_{ii}(k)$")
        ionic_axes[0, 0].legend(frameon=False)
        ionic_axes[0, 1].legend(frameon=False)
        ionic_axes[-1, 0].set_xlabel(r"$r$ [Bohr]")
        ionic_axes[-1, 1].set_xlabel(r"$k$ [Bohr$^{-1}$]")
        ionic_axes[0, 1].set_ylabel(r"$S_{ii}$")
        fig_ionic.suptitle(
            f"{states[0].get('element', 'Al')} ionic structure: KS-DFT versus Thomas–Fermi",
            y=0.985,
        )
        fig_ionic.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

        save_figure(
            fig_density,
            FIGURE_DIR / "al_qm_tf_electronic_structure",
            close=False,
        )
        save_figure(
            fig_ionic,
            FIGURE_DIR / "al_qm_tf_ionic_structure",
            close=False,
        )

    plt.show()


def trim_grid(
    coordinate: np.ndarray,
    values: np.ndarray,
    maximum: float,
) -> tuple[np.ndarray, np.ndarray]:
    coordinate = np.asarray(coordinate, dtype=float)
    values = np.asarray(values, dtype=float)
    mask = coordinate <= maximum
    return coordinate[mask], values[..., mask]


def combine_live_models(
    temperature_ev: float,
    solved: dict[str, dict[str, object]],
    *,
    electronic_models,
    element,
    rho_g_cc,
) -> dict[str, np.ndarray]:
    """Convert two live workflows to the same compact arrays used by plotting."""
    config = solved["qm"]["configuration"]
    qm_ion = solved["qm"]["ion"]
    r_ion, _ = trim_grid(qm_ion["r"], qm_ion["gij_r"][0, 0], config["state_r_max_bohr"])
    k, _ = trim_grid(qm_ion["k"], qm_ion["sij_k"][0, 0], config["state_k_max_bohr_inv"])
    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray("otter_gallery_al_qm_tf_v1"),
        "rho_g_cc": np.asarray(rho_g_cc),
        "element": np.asarray(element),
        "temperature_ev": np.asarray(temperature_ev),
        "ion_temperature_ev": np.asarray(config["ion_temperature_ev"]),
        "model_labels": np.asarray(electronic_models),
        "r_ion_bohr": r_ion,
        "k_bohr_inv": k,
    }
    gii: list[np.ndarray] = []
    sii: list[np.ndarray] = []
    zbar: list[float] = []
    elapsed: list[float] = []
    n0: list[float] = []
    for model in electronic_models:
        entry = solved[model]
        electronic = entry["electronic"]["species"][0]["result"]
        ion = dict(entry["ion"])
        source_r = np.asarray(ion["r"], dtype=float)
        source_k = np.asarray(ion["k"], dtype=float)
        gii.append(np.interp(r_ion, source_r, ion["gij_r"][0, 0]))
        sii.append(np.interp(k, source_k, ion["sij_k"][0, 0]))
        zbar.append(np.asarray(ion["zbar_partition"]).item())
        elapsed.append(float(entry["runtime_s"]))
        n0.append(float(electronic["n0"]))
        r_e, n_full = trim_grid(
            electronic["r"], electronic["n_full"], config["state_r_max_bohr"]
        )
        _, n_scr = trim_grid(electronic["r"], electronic["n_scr"], config["state_r_max_bohr"])
        payload[f"r_{model}_bohr"] = r_e
        payload[f"n_full_{model}_bohr3"] = n_full
        payload[f"n_scr_{model}_bohr3"] = n_scr
    payload["gii_r"] = np.asarray(gii)
    payload["sii_k"] = np.asarray(sii)
    payload["zbar_partition"] = np.asarray(zbar)
    payload["producer_elapsed_s"] = np.asarray(elapsed)
    payload["n0_bohr3"] = np.asarray(n0)
    return payload


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_al_qm_tf/thumbnail.png"
