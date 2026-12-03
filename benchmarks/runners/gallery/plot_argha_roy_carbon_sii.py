"""Carbon structure factors: Otter PA-HNC and DFT-MD"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from otter import PlasmaWorkflowConfig, solve_plasma_workflow
from otter.data import REFERENCE_DATA
from otter.io import save_npz_atomic
from otter.ionic.validation import validated_single_species
from otter.numerics.constants import BOHR_TO_ANGSTROM
from otter.plotting import grid_figsize, save_figure, set_style

# =============================================================================
# User input
# =============================================================================
ELEMENT = "C"
RHO_G_CC = 3.51538
TE_VALUES_EV = (20.0, 30.0, 40.0, 50.0, 100.0)
TI_VALUES_EV = TE_VALUES_EV
over_write = {
    "hnc_closure_transform_tol": 0.0025,
}
# =============================================================================


def main() -> None:
    states = solve_all_states()
    plot_results(states)


REFERENCE_DIR = REFERENCE_DATA / "argha_roy_carbon_sii"
OUTPUT_DIR = Path.cwd() / "benchmarks/outputs/argha_roy_carbon_sii"
FIGURE_DIR = OUTPUT_DIR / "figures"


def state_id(te, ti=None):
    ti = te if ti is None else ti
    return f"{ELEMENT.lower()}_rho{RHO_G_CC:g}_te{te:03g}_ti{ti:03g}".replace(".", "p")


STATES = tuple(
    dict(state_id=state_id(te, ti), element=ELEMENT, rho_g_cc=RHO_G_CC, te_ev=te, ti_ev=ti)
    for te, ti in zip(TE_VALUES_EV, TI_VALUES_EV, strict=True)
)


def solve_state(state):
    started = time.perf_counter()
    config = PlasmaWorkflowConfig(
        elements=[state["element"]], temperature_ev=state["te_ev"], ion_temperature_ev=state["ti_ev"],
        rho_g_cc=state["rho_g_cc"], **over_write,
    )
    workflow = solve_plasma_workflow(config)
    elapsed_s = time.perf_counter() - started
    return workflow, elapsed_s


def solve_all_states():
    states = {}
    for state in STATES:
        workflow, _ = solve_state(state)
        _, ion = validated_single_species(workflow)
        inside = ion["k"] <= workflow["configuration"]["state_k_max_bohr_inv"]
        key = state["state_id"]
        curves = {**state, "k_bohr_inv": ion["k"][inside], "sii_k": ion["sij_k"][0, 0, inside],
                  "hnc_output_residual": ion["hnc_output_residual"]}
        save_npz_atomic(OUTPUT_DIR / "states" / f"{key}.npz", curves)
        states[key] = curves
    return states


def plot_results(current_otter_states):
    print(
        f"{'T [eV]':>8s} {'curve':>15s} {'RMSE':>12s} {'MAE':>12s} "
        f"{'max|delta|':>12s} {'HNC residual':>14s}"
    )
    paper = json.loads((REFERENCE_DIR / "manifest.json").read_text())["state"]
    references = {}
    for state in current_otter_states.values():
        temperature = float(state["te_ev"])
        if (str(state["element"]) != paper["element"] or float(state["rho_g_cc"]) != paper["rho_g_cc"]
                or temperature != float(state["ti_ev"]) or temperature not in paper["electron_temperature_ev"]):
            continue
        key = str(state["state_id"])
        references[key] = load_reference(temperature)
        k_ref, sii_ref, _ = references[key]
        k_otter, sii_otter = state["k_bohr_inv"] / BOHR_TO_ANGSTROM, state["sii_k"]
        mask = (k_ref >= k_otter[0]) & (k_ref <= k_otter[-1])
        delta = np.interp(k_ref[mask], k_otter, sii_otter) - sii_ref[mask]
        print(
            f"{temperature:8.1f} {'current Otter':>15s} "
            f"{np.sqrt(np.mean(delta**2)):12.4e} "
            f"{np.mean(np.abs(delta)):12.4e} {np.max(np.abs(delta)):12.4e} "
            f"{float(state['hnc_output_residual']):14.4e}"
        )


    # Static ion structure factors.

    stack_offset = 0.3
    set_style("thesis", palette="bing")
    fig, axis = plt.subplots(
        figsize=grid_figsize(1, 1, cell_width=5.2, cell_height=5.8)
    )
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    otter_color = colors[0]
    dft_md_color = colors[2]
    for index in range(len(TE_VALUES_EV)):
        axis.axhline(
            1.0 + index * stack_offset,
            color="0.3",
            ls=":",
            lw=0.7,
            zorder=1,
        )

    for index, definition in enumerate(STATES):
        temperature, ti = definition["te_ev"], definition["ti_ev"]
        key = definition["state_id"]
        offset = index * stack_offset
        state = current_otter_states[key]
        k_otter, sii_otter = state["k_bohr_inv"] / BOHR_TO_ANGSTROM, state["sii_k"]
        axis.plot(
            k_otter,
            sii_otter + offset,
            color=otter_color,
            lw=2.2,
            label="Otter PA-HNC" if index == 0 else None,
            zorder=4,
        )
        if key in references:
            k_ref, sii_ref, uncertainty = references[key]
            axis.fill_between(
                k_ref,
                sii_ref + offset - uncertainty,
                sii_ref + offset + uncertainty,
                color=dft_md_color,
                alpha=0.60,
                linewidth=0.0,
                zorder=3,
            )
            axis.plot(
                k_ref,
                sii_ref + offset,
                color=dft_md_color,
                lw=1.5,
                label="DFT-MD" if key == next(iter(references)) else None,
                zorder=5,
            )
        axis.text(
            7.5,
            offset + 0.85,
            (rf"$T_e=T_i={temperature:g}\ \mathrm{{eV}}$" if temperature == ti
             else rf"$T_e={temperature:g},\ T_i={ti:g}\ \mathrm{{eV}}$"),
            ha="right",
            va="center",
            fontsize=9,
        )

    axis.set_xlabel(r"$k\ (\mathrm{\AA}^{-1})$")
    axis.set_ylabel(r"$S_{ii}(k)$")
    axis.set_xlim(0.1, 12.0)
    axis.set_ylim(0.45, 2.35)
    axis.set_title(rf"{ELEMENT}: $\rho = {RHO_G_CC:.5g}\ \mathrm{{g\,cc^{{-1}}}}$", pad=4.0)
    axis.legend(loc="lower right")
    if references:
        fig.text(
            0.5,
            0.008,
            "DFT-MD data: Dr. Argha Roy (private communication).",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0), pad=0.45)
    saved_paths = save_figure(
        fig,
        FIGURE_DIR / "argha_roy_carbon_sii",
        formats=("png", "pdf"),
    )
    print(
        "Saved slide/web figures: "
        + ", ".join(str(path) for path in saved_paths.values())
    )
    plt.show()


def load_reference(temperature_ev: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one author-provided three-column DFT-MD file."""
    path = REFERENCE_DIR / f"avg_S_ii_{int(temperature_ev)}eV.dat"
    values = np.asarray(np.genfromtxt(path, comments="#"), dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"Expected three columns in {path}.")
    mask = np.all(np.isfinite(values), axis=1)
    return values[mask, 0], values[mask, 1], values[mask, 2]


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_argha_roy_carbon_sii/thumbnail.png"
