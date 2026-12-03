"""CH₂: HNC and molecular dynamics"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.constants import physical_constants

from otter import (
    PlasmaWorkflowConfig,
    continue_plasma_workflow_from_electronic_result,
    parse_formula_composition,
    prepare_multicomponent_ion_structure_from_electronic_result,
    solve_plasma_workflow,
)
from otter.data import atomic_weight
from otter.io import save_npz_atomic
from otter.ionic import md
from otter.plotting import (
    PAIR_COLORS,
    PALETTES,
    grid_figsize,
    save_figure,
    set_style,
)

# =============================================================================
# User input
# =============================================================================
FORMULA = "CH2"  # Binary mixture
TE_VALUES_EV = (9., 29., 99.)
RHO_G_CC = 0.946
TI_OVER_TE = (0.2, 0.5, 1.0)

over_write = {}

# Molecular dynamics
RUN_MD = os.environ.get("OTTER_CH2_RUN_MD", "1") == "1"
MD_SETTINGS = {
    "formula_units": 1024,
    "mpi_processes": int(os.environ.get("OTTER_MD_MPI_PROCESSES", 8)),
    "timestep_fs": 0.01,
    "equilibration_omega_p_inv": 50.0,
    "production_omega_p_inv": 500.0,
}
# =============================================================================


def main(*, md=None, **overrides) -> None:
    overrides = over_write | overrides
    controls = MD_SETTINGS | (md or {})
    calculate_cases(controls, **overrides)
    if RUN_MD:
        data = collect_results(controls)
        save_npz_atomic(CASE_DIR / "comparison.npz", data)
        plot_results(data)


BENCHMARK_ID = "ch2_hnc_md"
ELEMENTS, COUNTS = parse_formula_composition(FORMULA)
if len(ELEMENTS) != 2:
    raise ValueError("This pair-distribution comparison requires two elements.")
PAIR_INDICES = ((0, 0), (0, 1), (1, 1))
PAIR_LABELS = tuple(ELEMENTS[i] + ELEMENTS[j] for i, j in PAIR_INDICES)
MASSES_U = np.array([atomic_weight(symbol) for symbol in ELEMENTS])
R_RANGE_BOHR = (0.0, 10.0)
K_RANGE_BOHR_INV = (0.0, 4.0)
MIN_VECTORS_PER_K_BIN = 12
UNCERTAINTY_SIGMA = 2.0
UNCERTAINTY_ALPHA = 0.22


OUTPUT_DIR = Path.cwd() / "benchmarks" / "outputs" / BENCHMARK_ID
FIGURE_DIR = OUTPUT_DIR / "figures"


def plot_results(data):
    def alpha_handles() -> list[object]:
        """Return shared temperature-ratio legend handles."""
        return [
            Line2D(
                [], [], color=ALPHA_COLORS[alpha], lw=2.2,
                label=rf"$T_i/T_e={alpha:g}$",
            )
            for alpha in ALPHA_VALUES
        ]


    def comparison_handles() -> list[object]:
        """Return the common method and uncertainty legend."""
        return alpha_handles() + [
            Line2D([], [], color="0.15", lw=2.0, ls="-", label="HNC"),
            Line2D(
                [], [], color="0.15", lw=1.6, ls="--", marker="o", ms=3.,
                label=("MD (old potential)"
                       if bool(data.get("md_is_historical", False)) else "MD"),
            ),
            Patch(
                facecolor="0.35", alpha=UNCERTAINTY_ALPHA, edgecolor="none",
                label=r"MD $\pm2$ SEM",
            ),
        ]


    def estimator_handles() -> list[object]:
        """Return the RDF-transform and direct-density estimator legend."""
        return alpha_handles() + [
            Line2D([], [], color="0.15", lw=2.0, label="RDF transform"),
            Line2D(
                [], [], color="0.15", lw=0.0, marker="o", ms=4.0,
                label="density modes",
            ),
            Patch(
                facecolor="0.35", alpha=UNCERTAINTY_ALPHA, edgecolor="none",
                label=r"RDF transform $\pm2$ SEM",
            ),
        ]


    def finish_grid(fig: object, title: str, handles: list[object]) -> None:
        """Apply the shared compact title and top legend layout."""
        fig.suptitle(title, y=0.99)
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925),
            ncol=len(handles), frameon=False,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90), h_pad=0.8, w_pad=1.2)


    TE_VALUES = tuple(float(value) for value in np.unique(data["te_ev"]))
    ALPHA_VALUES = tuple(np.unique(data["alpha"]))
    ALPHA_COLORS = {alpha: PALETTES["bing"][1 + i % (len(PALETTES["bing"]) - 1)]
                    for i, alpha in enumerate(ALPHA_VALUES)}
    set_style("thesis", palette="bing")


    # Pair distributions.

    fig_g, axes = plt.subplots(
        3, len(TE_VALUES), figsize=grid_figsize(3, len(TE_VALUES)), squeeze=False, sharex=True, sharey=True
    )
    for column, te_ev in enumerate(TE_VALUES):
        axes[0, column].set_title(rf"$T_e={te_ev:g}$ eV")
        for state in np.flatnonzero(np.isclose(data["te_ev"], te_ev)):
            alpha = float(data["alpha"][state])
            color = ALPHA_COLORS[alpha]
            for pair, label in enumerate(PAIR_LABELS):
                axes[pair, column].plot(
                    data["hnc_r_bohr"], data["hnc_gij_r"][state, pair],
                    color=color, lw=2.0, alpha=0.88,
                )
                g_md = data["md_gij_r"][state, pair]
                sem = data["md_gij_sem"][state, pair]
                axes[pair, column].plot(
                    data["md_r_bohr"], g_md, color=color, lw=1.6,
                    ls="--", marker="o", ms=2.5, markevery=10, alpha=0.76,
                )
                axes[pair, column].fill_between(
                    data["md_r_bohr"],
                    g_md - UNCERTAINTY_SIGMA * sem,
                    g_md + UNCERTAINTY_SIGMA * sem,
                    color=color, alpha=UNCERTAINTY_ALPHA, linewidth=0.0,
                )
    for row, label in enumerate(PAIR_LABELS):
        axes[row, 0].set_ylabel(rf"$g_{{{label}}}(r)$")
    for axis in axes[-1]:
        axis.set_xlabel(r"$r$ [Bohr]")
    for axis in axes.flat:
        axis.set(xlim=R_RANGE_BOHR, ylim=(-0.04, 1.25))
    finish_grid(fig_g, r"CH$_2$: HNC vs MD $g_{ab}(r)$", comparison_handles())
    _ = save_figure(fig_g, FIGURE_DIR / "ch2_hnc_md_gab")


    # Pair-distribution residuals.

    fig_gd, axes = plt.subplots(
        3, len(TE_VALUES), figsize=grid_figsize(3, len(TE_VALUES)), squeeze=False, sharex=True, sharey="row"
    )
    g_residual_extent: list[list[np.ndarray]] = [[], [], []]
    g_visible = data["md_r_bohr"] <= R_RANGE_BOHR[1]
    for column, te_ev in enumerate(TE_VALUES):
        axes[0, column].set_title(rf"$T_e={te_ev:g}$ eV")
        for state in np.flatnonzero(np.isclose(data["te_ev"], te_ev)):
            alpha = float(data["alpha"][state])
            color = ALPHA_COLORS[alpha]
            for pair, label in enumerate(PAIR_LABELS):
                hnc = np.interp(
                    data["md_r_bohr"], data["hnc_r_bohr"],
                    data["hnc_gij_r"][state, pair],
                )
                delta = data["md_gij_r"][state, pair] - hnc
                sem = data["md_gij_sem"][state, pair]
                g_residual_extent[pair].append(
                    np.abs(delta[g_visible]) + UNCERTAINTY_SIGMA * sem[g_visible]
                )
                axes[pair, column].plot(
                    data["md_r_bohr"], delta, color=color, lw=1.5, alpha=0.78,
                )
                axes[pair, column].fill_between(
                    data["md_r_bohr"],
                    delta - UNCERTAINTY_SIGMA * sem,
                    delta + UNCERTAINTY_SIGMA * sem,
                    color=color, alpha=UNCERTAINTY_ALPHA, linewidth=0.0,
                )
    for row, label in enumerate(PAIR_LABELS):
        axes[row, 0].set_ylabel(
            r"$g_{%s}^{\mathrm{MD}}-g_{%s}^{\mathrm{HNC}}$" % (label, label)
        )
        row_limit = 1.08 * max(
            float(np.max(values)) for values in g_residual_extent[row]
        )
        for axis in axes[row]:
            axis.set_ylim(-row_limit, row_limit)
    for axis in axes[-1]:
        axis.set_xlabel(r"$r$ [Bohr]")
    for axis in axes.flat:
        axis.axhline(0.0, color="0.35", lw=0.8, alpha=0.65)
        axis.set_xlim(*R_RANGE_BOHR)
    finish_grid(
        fig_gd,
        r"CH$_2$: MD $-$ HNC $\Delta g_{ab}(r)$",
        alpha_handles() + [
            Line2D([], [], color="0.15", lw=1.6, label="MD $-$ HNC"),
            Patch(
                facecolor="0.35", alpha=UNCERTAINTY_ALPHA, edgecolor="none",
                label=r"MD $\pm2$ SEM",
            ),
        ],
    )
    _ = save_figure(
        fig_gd, FIGURE_DIR / "ch2_hnc_md_gab_residual"
    )


    # Partial structure factors.

    fig_s, axes = plt.subplots(
        3, len(TE_VALUES), figsize=grid_figsize(3, len(TE_VALUES)), squeeze=False, sharex=True, sharey="row"
    )
    reliable = data["md_vectors_per_k_bin"] >= MIN_VECTORS_PER_K_BIN
    for column, te_ev in enumerate(TE_VALUES):
        axes[0, column].set_title(rf"$T_e={te_ev:g}$ eV")
        for state in np.flatnonzero(np.isclose(data["te_ev"], te_ev)):
            alpha = float(data["alpha"][state])
            color = ALPHA_COLORS[alpha]
            for pair, label in enumerate(PAIR_LABELS):
                axes[pair, column].plot(
                    data["hnc_k_bohr_inv"],
                    data["hnc_sij_k"][state, pair],
                    color=color, lw=2.0, alpha=0.88,
                )
                s_md = data["md_sij_k"][state, pair, reliable]
                sem = data["md_sij_sem"][state, pair, reliable]
                k_md = data["md_k_bohr_inv"][reliable]
                axes[pair, column].plot(
                    k_md, s_md, color=color, lw=1.4, ls="--", marker="o",
                    ms=2.3, markevery=3, alpha=0.72,
                )
                axes[pair, column].fill_between(
                    k_md,
                    s_md - UNCERTAINTY_SIGMA * sem,
                    s_md + UNCERTAINTY_SIGMA * sem,
                    color=color, alpha=UNCERTAINTY_ALPHA, linewidth=0.0,
                )
    for row, label in enumerate(PAIR_LABELS):
        axes[row, 0].set_ylabel(rf"$S_{{{label}}}(k)$")
    for axis in axes[-1]:
        axis.set_xlabel(r"$k$ [Bohr$^{-1}$]")
    for axis in axes.flat:
        axis.set_xlim(*K_RANGE_BOHR_INV)
        axis.margins(y=0.08)
    finish_grid(fig_s, r"CH$_2$: HNC vs MD $S_{ab}(k)$", comparison_handles())
    _ = save_figure(fig_s, FIGURE_DIR / "ch2_hnc_md_sab")


    # Structure-factor residuals.

    fig_d, axes = plt.subplots(
        3, len(TE_VALUES), figsize=grid_figsize(3, len(TE_VALUES)), squeeze=False, sharex=True, sharey=True
    )
    residual_extent: list[np.ndarray] = []
    visible = reliable & (data["md_k_bohr_inv"] <= K_RANGE_BOHR_INV[1])
    for column, te_ev in enumerate(TE_VALUES):
        axes[0, column].set_title(rf"$T_e={te_ev:g}$ eV")
        for state in np.flatnonzero(np.isclose(data["te_ev"], te_ev)):
            alpha = float(data["alpha"][state])
            color = ALPHA_COLORS[alpha]
            for pair, label in enumerate(PAIR_LABELS):
                hnc = np.interp(
                    data["md_k_bohr_inv"], data["hnc_k_bohr_inv"],
                    data["hnc_sij_k"][state, pair],
                )
                delta = data["md_sij_k"][state, pair] - hnc
                sem = data["md_sij_sem"][state, pair]
                residual_extent.append(
                    np.abs(delta[visible]) + UNCERTAINTY_SIGMA * sem[visible]
                )
                axes[pair, column].plot(
                    data["md_k_bohr_inv"][reliable], delta[reliable],
                    color=color, lw=1.5, alpha=0.78,
                )
                axes[pair, column].fill_between(
                    data["md_k_bohr_inv"][reliable],
                    delta[reliable] - UNCERTAINTY_SIGMA * sem[reliable],
                    delta[reliable] + UNCERTAINTY_SIGMA * sem[reliable],
                    color=color, alpha=UNCERTAINTY_ALPHA, linewidth=0.0,
                )
    limit = 1.08 * max(float(np.max(values)) for values in residual_extent)
    for row, label in enumerate(PAIR_LABELS):
        axes[row, 0].set_ylabel(
            r"$S_{%s}^{\mathrm{MD}}-S_{%s}^{\mathrm{HNC}}$" % (label, label)
        )
    for axis in axes[-1]:
        axis.set_xlabel(r"$k$ [Bohr$^{-1}$]")
    for axis in axes.flat:
        axis.axhline(0.0, color="0.35", lw=0.8, alpha=0.65)
        axis.set(xlim=K_RANGE_BOHR_INV, ylim=(-limit, limit))
    finish_grid(
        fig_d,
        r"CH$_2$: MD $-$ HNC $\Delta S_{ab}(k)$",
        alpha_handles() + [
            Line2D([], [], color="0.15", lw=1.6, label="MD $-$ HNC"),
            Patch(
                facecolor="0.35", alpha=UNCERTAINTY_ALPHA, edgecolor="none",
                label=r"MD $\pm2$ SEM",
            ),
        ],
    )
    _ = save_figure(fig_d, FIGURE_DIR / "ch2_hnc_md_sab_residual")


    # MD structure-factor estimators.

    fig_e, axes = plt.subplots(
        3, len(TE_VALUES), figsize=grid_figsize(3, len(TE_VALUES)), squeeze=False, sharex=True, sharey="row"
    )
    rdf_visible = data["md_rdf_k_bohr_inv"] <= K_RANGE_BOHR_INV[1]
    for column, te_ev in enumerate(TE_VALUES):
        axes[0, column].set_title(rf"$T_e={te_ev:g}$ eV")
        for state in np.flatnonzero(np.isclose(data["te_ev"], te_ev)):
            alpha = float(data["alpha"][state])
            color = ALPHA_COLORS[alpha]
            for pair, label in enumerate(PAIR_LABELS):
                s_rdf = data["md_sij_from_rdf"][state, pair]
                sem_rdf = data["md_sij_from_rdf_sem"][state, pair]
                axes[pair, column].plot(
                    data["md_rdf_k_bohr_inv"][rdf_visible],
                    s_rdf[rdf_visible], color=color, lw=1.8, alpha=0.82,
                )
                axes[pair, column].fill_between(
                    data["md_rdf_k_bohr_inv"][rdf_visible],
                    s_rdf[rdf_visible] - UNCERTAINTY_SIGMA * sem_rdf[rdf_visible],
                    s_rdf[rdf_visible] + UNCERTAINTY_SIGMA * sem_rdf[rdf_visible],
                    color=color, alpha=UNCERTAINTY_ALPHA, linewidth=0.0,
                )
                axes[pair, column].plot(
                    data["md_k_bohr_inv"][reliable],
                    data["md_sij_k"][state, pair, reliable],
                    color=color, lw=0.0, marker="o", ms=2.5,
                    markevery=2, alpha=0.66,
                )
    for row, label in enumerate(PAIR_LABELS):
        axes[row, 0].set_ylabel(rf"$S_{{{label}}}(k)$")
    for axis in axes[-1]:
        axis.set_xlabel(r"$k$ [Bohr$^{-1}$]")
    for axis in axes.flat:
        axis.set_xlim(*K_RANGE_BOHR_INV)
        axis.margins(y=0.08)
    finish_grid(
        fig_e,
        r"CH$_2$ MD: $S_{ab}(k)$ from RDF and density modes",
        estimator_handles(),
    )
    _ = save_figure(
        fig_e, FIGURE_DIR / "ch2_md_sab_rdf_vs_density"
    )


    # Difference between the MD estimators.

    fig_ed, axes = plt.subplots(
        3, len(TE_VALUES), figsize=grid_figsize(3, len(TE_VALUES)), squeeze=False, sharex=True, sharey="row"
    )
    estimator_extent: list[list[np.ndarray]] = [[], [], []]
    estimator_visible = (
        reliable
        & (data["md_k_bohr_inv"] >= data["md_rdf_k_bohr_inv"][0])
        & (data["md_k_bohr_inv"] <= K_RANGE_BOHR_INV[1])
    )
    for column, te_ev in enumerate(TE_VALUES):
        axes[0, column].set_title(rf"$T_e={te_ev:g}$ eV")
        for state in np.flatnonzero(np.isclose(data["te_ev"], te_ev)):
            alpha = float(data["alpha"][state])
            color = ALPHA_COLORS[alpha]
            k_compare = data["md_k_bohr_inv"][estimator_visible]
            for pair, label in enumerate(PAIR_LABELS):
                s_rdf = np.interp(
                    k_compare,
                    data["md_rdf_k_bohr_inv"],
                    data["md_sij_from_rdf"][state, pair],
                )
                difference = (
                    s_rdf - data["md_sij_k"][state, pair, estimator_visible]
                )
                estimator_extent[pair].append(np.abs(difference))
                axes[pair, column].plot(
                    k_compare, difference, color=color, lw=1.4, marker="o",
                    ms=2.2, markevery=3, alpha=0.76,
                )
    for row, label in enumerate(PAIR_LABELS):
        axes[row, 0].set_ylabel(
            r"$S_{%s}^{g}-S_{%s}^{\rho}$" % (label, label)
        )
        row_limit = 1.08 * max(
            float(np.max(values)) for values in estimator_extent[row]
        )
        for axis in axes[row]:
            axis.set_ylim(-row_limit, row_limit)
    for axis in axes[-1]:
        axis.set_xlabel(r"$k$ [Bohr$^{-1}$]")
    for axis in axes.flat:
        axis.axhline(0.0, color="0.35", lw=0.8, alpha=0.65)
        axis.set_xlim(*K_RANGE_BOHR_INV)
    finish_grid(
        fig_ed,
        r"CH$_2$ MD: RDF-transform minus density-mode $S_{ab}(k)$",
        alpha_handles(),
    )
    _ = save_figure(
        fig_ed, FIGURE_DIR / "ch2_md_sab_rdf_minus_density"
    )


    print(
        "HNC seconds: "
        f"{np.min(data['hnc_elapsed_s']):.3f}--{np.max(data['hnc_elapsed_s']):.3f}; "
        "MD minutes: "
        f"{np.min(data['md_elapsed_s']) / 60.0:.2f}--"
        f"{np.max(data['md_elapsed_s']) / 60.0:.2f}."
    )
    print(
        "Pairwise RMSE ranges: "
        f"g={np.min(data['g_rmse']):.5f}--{np.max(data['g_rmse']):.5f}; "
        f"S={np.min(data['s_rmse']):.5f}--{np.max(data['s_rmse']):.5f}."
    )
    print(
        "RDF-transform versus density-mode S(k): "
        f"RMSE={np.min(data['md_sij_estimator_rmse']):.5f}--"
        f"{np.max(data['md_sij_estimator_rmse']):.5f}; "
        "aggregate signed mean="
        f"{np.mean(data['md_sij_estimator_signed_mean']):+.3e}; "
        f"max abs={np.max(data['md_sij_estimator_max_abs']):.5f}."
    )

    plt.show()


CASE_DIR = Path(os.environ.get("OTTER_CH2_OUTPUT_DIR", OUTPUT_DIR / "recomputed"))
CLOSE_ENCOUNTER_MIN_TI_EV = 40.0
DEFAULT_MD_R_MIN_BOHR = 0.1
HOT_MD_R_MIN_BOHR = 1.0e-5
MAX_NVE_RELATIVE_ENERGY_DRIFT = 2.0e-3
# A finite-k DST representation rings around the exact Zbar_i Zbar_j/r core.
# Hot MD states reach that otherwise irrelevant region, so replace only the
# core and blend back to the unchanged QOZ potential before the first shell.
COULOMB_CORE_BOHR = 0.3
COULOMB_BLEND_END_BOHR = 0.5
MD_TABLE_POINTS = 8192
MD_RDF_BINS = 500
MD_STATISTICAL_BLOCKS = 20
MD_RDF_REPEAT = 50
MD_K_MAX_ANGSTROM_INV = 8.3
MD_K_BIN_WIDTH_ANGSTROM_INV = 0.1

PROGRESS_INTERVAL_S = 30.0
RECOMPUTE_ELECTRONIC = True
REQUIRE_ALL_CASES = True
# ============================================================================


BRIDGE_STATUS = "not_implemented_for_multicomponent_ch2"


def workflow_config(te_ev: float, ti_ev: float | None, **over_write) -> PlasmaWorkflowConfig:
    """Use production defaults; Ti=None selects the electronic-only workflow."""
    return PlasmaWorkflowConfig(
        elements=list(ELEMENTS),
        counts=list(COUNTS),
        temperature_ev=float(te_ev),
        ion_temperature_ev=None if ti_ev is None else float(ti_ev),
        rho_g_cc=RHO_G_CC,
        **({"show_progress": False} | over_write),
    )


def calculate_electronic(te_ev: float, **over_write) -> tuple[str, dict[str, Any]]:
    """Calculate the full and external electronic states at a common chemical potential."""
    print(f"\nTe = {te_ev:g} eV: full and external average atoms at a common chemical potential", flush=True)
    cfg = workflow_config(te_ev, None, **({"show_progress": True} | over_write))
    workflow = solve_plasma_workflow(cfg)
    kind = workflow["electronic"]["kind"]
    result = workflow["electronic"]["result"]
    if not result["meta"]["final_electronic_eligible"]:
        raise RuntimeError("The mixture electronic solution did not satisfy the QOZ input criteria")
    _atomic_json(CASE_DIR / f"electronic_Te{te_ev:g}.json", {
        "configuration": asdict(cfg), "runtime_s": workflow["runtime_s"],
        "final_electronic_eligible": True,
    })
    return kind, result


def plasma_clock(prepared: Any, timestep_fs: float) -> tuple[float, float, float]:
    """Return omega_max [a.u.], MD timestep [ps], and thermostat damping [ps]."""
    mass_ratio = (
        physical_constants["atomic mass constant"][0]
        / physical_constants["electron mass"][0]
    )
    omega = np.sqrt(
        4.0
        * np.pi
        * np.asarray(prepared.n_i, dtype=float)
        * np.asarray(prepared.zbar, dtype=float) ** 2
        / (MASSES_U * mass_ratio)
    )
    omega_max = float(np.max(omega))
    atomic_time_ps = physical_constants["atomic unit of time"][0] * 1.0e12
    return (
        omega_max,
        timestep_fs * 1.0e-3,
        0.5 / omega_max * atomic_time_ps,
    )


def md_controls(prepared: Any, ti_ev: float, timestep_fs: float) -> dict[str, float | bool]:
    """Use a fixed physical timestep and resolve the hot Coulomb core."""
    omega_max, timestep_ps, thermostat_damp_ps = plasma_clock(prepared, timestep_fs)
    mass_ratio = (
        physical_constants["atomic mass constant"][0]
        / physical_constants["electron mass"][0]
    )
    temperature_ha = ti_ev / physical_constants["Hartree energy in eV"][0]
    fastest_rms_speed_au = float(
        np.max(np.sqrt(3.0 * temperature_ha / (MASSES_U * mass_ratio)))
    )
    atomic_time_ps = physical_constants["atomic unit of time"][0] * 1.0e12
    timestep_au = timestep_ps / atomic_time_ps
    resolve_core = ti_ev >= CLOSE_ENCOUNTER_MIN_TI_EV
    return {
        "omega_max_au": omega_max,
        "timestep_ps": timestep_ps,
        "thermostat_damp_ps": thermostat_damp_ps,
        "timestep_omega_p_inv": timestep_au * omega_max,
        "thermal_step_bohr": fastest_rms_speed_au * timestep_au,
        "resolve_coulomb_core": resolve_core,
        "r_min_bohr": HOT_MD_R_MIN_BOHR if resolve_core else DEFAULT_MD_R_MIN_BOHR,
    }


def regularize_coulomb_core(
    r_bohr: np.ndarray,
    potential_matrix_ha: np.ndarray,
    zbar: np.ndarray,
) -> np.ndarray:
    """Restore the exact Coulomb core without changing resolved separations."""
    r = np.asarray(r_bohr, dtype=float)
    matrix = np.asarray(potential_matrix_ha, dtype=float)
    charges = np.asarray(zbar, dtype=float)
    if matrix.shape != (charges.size, charges.size, r.size):
        raise ValueError("Potential matrix, zbar, and radius shapes do not match.")
    fit = (r >= COULOMB_CORE_BOHR) & (r <= COULOMB_BLEND_END_BOHR)
    if np.count_nonzero(fit) < 4:
        raise ValueError("The QOZ grid does not resolve the Coulomb blend window.")

    result = matrix.copy()
    blend_x = np.clip(
        (r - COULOMB_CORE_BOHR) / (COULOMB_BLEND_END_BOHR - COULOMB_CORE_BOHR),
        0.0,
        1.0,
    )
    blend = blend_x**3 * (10.0 + blend_x * (-15.0 + 6.0 * blend_x))
    for left in range(charges.size):
        for right in range(left, charges.size):
            coefficient = charges[left] * charges[right]
            raw = 0.5 * (matrix[left, right] + matrix[right, left])
            regular_remainder = raw - coefficient / r
            offset = float(np.median(regular_remainder[fit]))
            analytic = coefficient / r + offset
            repaired = (1.0 - blend) * analytic + blend * raw
            result[left, right] = repaired
            result[right, left] = repaired
    return result


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _case_signature(
    te_ev: float, ti_ev: float, controls: dict[str, float | bool], settings, over_write
) -> str:
    payload = {
        "schema": "ch2_hnc_md_comparison_v1",
        "run_md": RUN_MD,
        "rho_g_cc": RHO_G_CC,
        "formula": FORMULA,
        "over_write": over_write,
        "te_ev": te_ev,
        "ti_ev": ti_ev,
        **settings,
        "table_points": MD_TABLE_POINTS,
        "rdf_bins": MD_RDF_BINS,
        "k_max_angstrom_inv": MD_K_MAX_ANGSTROM_INV,
        "k_bin_width_angstrom_inv": MD_K_BIN_WIDTH_ANGSTROM_INV,
    }
    # Include the close-encounter treatment independently of the timestep.
    if bool(controls["resolve_coulomb_core"]):
        payload["coulomb_core"] = {
            "minimum_ti_ev": CLOSE_ENCOUNTER_MIN_TI_EV,
            "timestep_omega_p_inv": controls["timestep_omega_p_inv"],
            "r_min_bohr": controls["r_min_bohr"],
            "coulomb_core_bohr": COULOMB_CORE_BOHR,
            "coulomb_blend_end_bohr": COULOMB_BLEND_END_BOHR,
            "analytic_coulomb_overlay": True,
            "statistical_blocks": MD_STATISTICAL_BLOCKS,
            "rdf_repeat": MD_RDF_REPEAT,
        }
    if "hh_core_min_bohr" in controls:
        payload["hh_core_min_bohr"] = controls["hh_core_min_bohr"]
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _lammps_progress(
    screen: Path, equilibration_steps: int, production_steps: int
) -> tuple[str, float]:
    if not screen.is_file():
        return "waiting for LAMMPS output", 0.0
    text = screen.read_text(encoding="utf-8", errors="replace")
    if "Total wall time:" in text:
        return "LAMMPS complete; analysing RDF and S(k)", 1.0
    phase = -1
    steps = [0.0, 0.0]
    for line in text.splitlines():
        tokens = line.split()
        if tokens[:5] == ["Step", "Temp", "PotEng", "KinEng", "TotEng"]:
            phase += 1
        elif phase in (0, 1) and tokens:
            try:
                steps[phase] = max(steps[phase], float(tokens[0]))
            except ValueError:
                pass
    completed = min(steps[0], equilibration_steps) + min(steps[1], production_steps)
    total = equilibration_steps + production_steps
    label = "NVT equilibration" if phase <= 0 else "NVE production"
    return f"{label}, step={steps[max(phase, 0)]:.0f}", completed / total


def _monitor_md(
    case_dir: Path, config: Any, stop: threading.Event, started: float
) -> None:
    while not stop.wait(PROGRESS_INTERVAL_S):
        label, fraction = _lammps_progress(
            case_dir / "md/screen.log",
            int(config.equilibration_steps),
            int(config.production_steps),
        )
        elapsed = time.perf_counter() - started
        eta = "unknown"
        if 0.0 < fraction < 1.0:
            eta = f"{elapsed * (1.0 - fraction) / fraction / 60.0:.1f} min"
        print(
            f"      MD progress: {100.0 * fraction:5.1f}% | {label} | "
            f"elapsed={elapsed / 60.0:.1f} min | case ETA={eta}",
            flush=True,
        )


def save_hnc(case_dir: Path, te_ev: float, ti_ev: float, ion: dict[str, Any]) -> None:
    """Save only the HNC quantities used by the comparison and XRTS analysis."""
    np.savez_compressed(
        case_dir / "hnc_results.npz",
        schema_version=np.asarray("ch2_hnc_result_v2"),
        storage_profile=np.asarray("ion_structure"),
        te_ev=np.asarray(te_ev),
        ti_ev=np.asarray(ti_ev),
        bridge_status=np.asarray(BRIDGE_STATUS),
        species=np.asarray(ELEMENTS),
        r_bohr=np.asarray(ion["r"], dtype=float),
        k_bohr_inv=np.asarray(ion["k"], dtype=float),
        gij_r=np.asarray(ion["gij_r"], dtype=float),
        sij_k=np.asarray(ion["sij_k"], dtype=float),
        f_k=np.asarray(ion["f_k"], dtype=float),
        q_k=np.asarray(ion["q_k"], dtype=float),
        n_i_bohr3=np.asarray(ion["n_i"], dtype=float),
        zbar=np.asarray(ion["zbar"], dtype=float),
        hnc_output_residual=np.asarray(ion["hnc_output_residual"]),
        closure_transform_max_abs=np.asarray(ion["closure_transform_max_abs"]),
        hnc_solve_s=np.asarray(ion["hnc_solve_s"]),
    )


def plot_comparison(
    case_dir: Path,
    hnc: dict[str, Any],
    md_result: dict[str, np.ndarray],
    te_ev: float,
    ti_ev: float,
) -> None:
    set_style("thesis", palette="bing")
    fig, axes = plt.subplots(2, 3, figsize=grid_figsize(2, 3), sharex="row")
    r_hnc = np.asarray(hnc["r"], dtype=float)
    k_hnc = np.asarray(hnc["k"], dtype=float)
    r_md = np.asarray(md_result["md_r_bohr"], dtype=float)
    k_md = np.asarray(md_result["md_k_bohr_inv"], dtype=float)
    reliable_k = np.asarray(md_result["md_vectors_per_k_bin"]) >= MIN_VECTORS_PER_K_BIN

    for pair_index, ((left, right), label) in enumerate(
        zip(PAIR_INDICES, PAIR_LABELS, strict=True)
    ):
        color = PAIR_COLORS[("CC", "CH", "HH")[pair_index]]
        axes[0, pair_index].plot(
            r_hnc, hnc["gij_r"][left, right], color=color, label="HNC"
        )
        g_md = np.asarray(md_result["md_gij_r"])[:, pair_index]
        g_sem = np.asarray(md_result["md_gij_block_sem"])[:, pair_index]
        axes[0, pair_index].plot(
            r_md, g_md, color=color, ls="--", alpha=0.85, label="MD"
        )
        axes[0, pair_index].fill_between(
            r_md,
            g_md - g_sem,
            g_md + g_sem,
            color=color,
            alpha=0.16,
            linewidth=0,
        )

        axes[1, pair_index].plot(
            k_hnc, hnc["sij_k"][left, right], color=color, label="HNC"
        )
        s_md = np.asarray(md_result["md_sij_k"])[:, pair_index]
        s_sem = np.asarray(md_result["md_sij_frame_sem"])[:, pair_index]
        axes[1, pair_index].errorbar(
            k_md[reliable_k],
            s_md[reliable_k],
            yerr=s_sem[reliable_k],
            color=color,
            ls="none",
            marker="o",
            ms=3.0,
            alpha=0.72,
            label="MD",
        )
        axes[0, pair_index].set_title(label)
        axes[0, pair_index].set_xlabel(r"$r$ [Bohr]")
        axes[1, pair_index].set_xlabel(r"$k$ [Bohr$^{-1}$]")
    axes[0, 0].set_ylabel(r"$g_{ab}(r)$")
    axes[1, 0].set_ylabel(r"$S_{ab}(k)$")
    axes[0, 0].legend(loc="best")
    fig.suptitle(
        rf"CH$_2$: $T_e={te_ev:g}$ eV, $T_i={ti_ev:g}$ eV; "
        "binary bridge not implemented",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, case_dir / "hnc_md_comparison", close=True)


def _write_summary(records: list[dict[str, Any]], selected: list[float]) -> None:
    payload = {
        "schema_version": "ch2_hnc_md_scan_v1",
        "md_enabled": RUN_MD,
        "electronic_recomputed": RECOMPUTE_ELECTRONIC,
        "selected_te_ev": selected,
        "ti_over_te": list(TI_OVER_TE),
        "bridge_status": BRIDGE_STATUS,
        "cases": records,
    }
    _atomic_json(CASE_DIR / "summary.json", payload)
    if records:
        fields = sorted({key for record in records for key in record})
        temporary = CASE_DIR / "summary.csv.tmp"
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(CASE_DIR / "summary.csv")


def calculate_cases(settings, **over_write) -> None:
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    selected = list(TE_VALUES_EV)
    print(f"Electron temperatures (eV): {selected}")
    if RUN_MD:
        counts = np.asarray(COUNTS) * settings["formula_units"]
        particle_counts = np.rint(counts).astype(int)
        if np.any(particle_counts < 1) or not np.allclose(counts, particle_counts, rtol=0, atol=1e-10):
            raise ValueError("Choose formula_units that gives a positive integer count for each element.")
        print(
            f"Cases: {len(selected) * len(TI_OVER_TE)} sequential MD runs; "
            f"atoms={sum(particle_counts)}, MPI ranks={settings['mpi_processes']}"
        )
    else:
        print(f"Cases: {len(selected) * len(TI_OVER_TE)} Otter HNC runs; MD disabled")
    print(f"Bridge: {BRIDGE_STATUS}")

    records: list[dict[str, Any]] = []
    total_cases = len(selected) * len(TI_OVER_TE)
    completed = 0
    scan_started = time.perf_counter()

    for te_ev in selected:
        try:
            electronic_kind, electronic_result = calculate_electronic(te_ev, **over_write)
        except Exception as exc:
            print(f"    Electronic FAILED: {type(exc).__name__}: {exc}", flush=True)
            for alpha in TI_OVER_TE:
                records.append(dict(te_ev=te_ev, ti_ev=alpha * te_ev,
                                    status="failed", electronic_error=str(exc),
                                    hnc_status="not_run", md_status="not_run"))
            completed += len(TI_OVER_TE)
            _write_summary(records, selected)
            continue
        prep_started = time.perf_counter()
        prepared = prepare_multicomponent_ion_structure_from_electronic_result(
            workflow_config(te_ev, None, **over_write),
            electronic_kind=electronic_kind,
            electronic_result=electronic_result,
        )
        preparation_s = time.perf_counter() - prep_started
        print(f"\nTe={te_ev:g} eV: shared QOZ prepared in {preparation_s:.2f} s")

        for alpha in TI_OVER_TE:
            ti_ev = float(alpha * te_ev)
            controls = md_controls(prepared, ti_ev, settings["timestep_fs"])
            if FORMULA == "CH2" and RHO_G_CC == 0.946 and te_ev == ti_ev == 29.0:
                controls["hh_core_min_bohr"] = 0.01
            completed += 1
            case_dir = CASE_DIR / f"Te{te_ev:07.3f}_Ti{ti_ev:07.3f}"
            case_dir.mkdir(parents=True, exist_ok=True)
            signature = _case_signature(te_ev, ti_ev, controls, settings, over_write)
            print(
                f"[{completed}/{total_cases}] Te={te_ev:g} eV, "
                f"Ti={ti_ev:g} eV (alpha={alpha:g})"
            )
            if RUN_MD and bool(controls["resolve_coulomb_core"]):
                print(
                    "    hot Coulomb core: "
                    f"dt*omega_p={controls['timestep_omega_p_inv']:.3e}, "
                    f"thermal step={controls['thermal_step_bohr']:.3e} Bohr, "
                    f"table r_min={controls['r_min_bohr']:.3e} Bohr"
                )
            case_started = time.perf_counter()
            record: dict[str, Any] = {
                "signature": signature,
                "te_ev": te_ev,
                "ti_ev": ti_ev,
                "alpha": alpha,
                "bridge_status": BRIDGE_STATUS,
                "qoz_preparation_s": preparation_s,
                "status": "running",
            }
            ion: dict[str, Any] | None = None
            try:
                hnc_started = time.perf_counter()
                workflow = continue_plasma_workflow_from_electronic_result(
                    workflow_config(te_ev, ti_ev, **over_write),
                    electronic_kind=electronic_kind,
                    electronic_result=electronic_result,
                    multicomponent_preparation=prepared,
                )
                hnc_elapsed = time.perf_counter() - hnc_started
                ion = dict(workflow["ion"])
                save_hnc(case_dir, te_ev, ti_ev, ion)
                record.update(
                    hnc_status="success",
                    hnc_elapsed_s=hnc_elapsed,
                    hnc_output_residual=float(ion["hnc_output_residual"]),
                    hnc_closure_mismatch=float(ion["closure_transform_max_abs"]),
                )
                print(f"    HNC success in {hnc_elapsed:.2f} s")
            except Exception as exc:
                record.update(
                    hnc_status="failed",
                    hnc_error_type=type(exc).__name__,
                    hnc_error=" ".join(str(exc).split()),
                )
                print(f"    HNC FAILED: {type(exc).__name__}: {exc}")

            if not RUN_MD:
                record.update(
                    md_status="not_requested",
                    status="success" if ion is not None else "failed",
                    case_elapsed_s=time.perf_counter() - case_started,
                )
                records.append(record)
                _atomic_json(case_dir / "case_summary.json", record)
                _write_summary(records, selected)
                elapsed = time.perf_counter() - scan_started
                eta = elapsed / completed * (total_cases - completed)
                print(
                    f"    Overall: {completed}/{total_cases}, "
                    f"elapsed={elapsed / 60.0:.2f} min, "
                    f"ETA={eta / 60.0:.2f} min"
                )
                continue

            md_result: dict[str, np.ndarray] | None = None
            try:
                equilibration_steps = int(
                    round(
                        settings['equilibration_omega_p_inv']
                        / float(controls["timestep_omega_p_inv"])
                    )
                )
                production_steps = int(
                    round(
                        settings['production_omega_p_inv'] / float(controls["timestep_omega_p_inv"])
                    )
                )
                rdf_every = max(
                    1,
                    production_steps // (MD_STATISTICAL_BLOCKS * MD_RDF_REPEAT),
                )
                trajectory_every = max(1, production_steps // MD_STATISTICAL_BLOCKS)
                md_config = md.MDConfig(
                    output_dir=case_dir / "md",
                    species=tuple(
                        md.MDSpecies(symbol, float(mass), int(count), float(charge))
                        for symbol, mass, count, charge in
                        zip(ELEMENTS, MASSES_U, particle_counts, prepared.zbar, strict=True)
                    ),
                    ion_density_bohr3=float(np.sum(prepared.n_i)),
                    ion_temperature_ev=ti_ev,
                    timestep_ps=float(controls["timestep_ps"]),
                    thermostat_damp_ps=float(controls["thermostat_damp_ps"]),
                    equilibration_steps=equilibration_steps,
                    production_steps=production_steps,
                    rdf_bins=MD_RDF_BINS,
                    rdf_every=rdf_every,
                    rdf_repeat=MD_RDF_REPEAT,
                    trajectory_every=trajectory_every,
                    table_points=MD_TABLE_POINTS,
                    r_min_bohr=float(controls["r_min_bohr"]),
                    k_max_angstrom_inv=MD_K_MAX_ANGSTROM_INV,
                    k_bin_width_angstrom_inv=MD_K_BIN_WIDTH_ANGSTROM_INV,
                    structure_factor_workers=settings['mpi_processes'],
                    random_seed=20_260_825 + int(round(100.0 * te_ev + 1000.0 * alpha)),
                    mpi_processes=settings['mpi_processes'],
                    reuse_completed=False,
                )
                md_potential_matrix = (
                    regularize_coulomb_core(
                        prepared.r,
                        prepared.qoz.vij_r,
                        prepared.zbar,
                    )
                    if bool(controls["resolve_coulomb_core"])
                    else np.asarray(prepared.qoz.vij_r, dtype=float)
                )
                potentials = md.pair_potentials_from_otter(
                    prepared,
                    potential_matrix_ha=md_potential_matrix,
                )
                if "hh_core_min_bohr" in controls:
                    potentials = [
                        replace(pair, screened_core_min_bohr=controls["hh_core_min_bohr"])
                        if pair.left == pair.right == "H" else pair
                        for pair in potentials
                    ]
                md_started = time.perf_counter()
                stop = threading.Event()
                monitor = threading.Thread(
                    target=_monitor_md,
                    args=(case_dir, md_config, stop, md_started),
                    daemon=True,
                )
                monitor.start()
                try:
                    md_result = md.run_otter_lammps_md(md_config, potentials)
                finally:
                    stop.set()
                    monitor.join()
                md_elapsed = time.perf_counter() - md_started
                record.update(
                    md_status="success",
                    md_elapsed_s=md_elapsed,
                    md_lammps_elapsed_s=float(md_result["md_lammps_elapsed_s"]),
                    md_analysis_elapsed_s=float(md_result["md_analysis_elapsed_s"]),
                    md_nve_relative_energy_drift=float(
                        md_result["md_nve_relative_energy_drift"]
                    ),
                    md_nve_elapsed_ps=float(md_result["md_nve_elapsed_ps"]),
                    md_sampled_min_timestep_ps=float(
                        md_result["md_thermo_sampled_min_timestep_ps"]
                    ),
                    md_sampled_max_timestep_ps=float(
                        md_result["md_thermo_sampled_max_timestep_ps"]
                    ),
                    md_reused_existing_run=bool(md_result["md_reused_existing_run"]),
                    omega_max_au=float(controls["omega_max_au"]),
                    timestep_ps=float(controls["timestep_ps"]),
                    timestep_omega_p_inv=float(controls["timestep_omega_p_inv"]),
                    thermal_step_bohr=float(controls["thermal_step_bohr"]),
                    resolve_coulomb_core=bool(controls["resolve_coulomb_core"]),
                    md_r_min_bohr=float(controls["r_min_bohr"]),
                    md_rdf_every=rdf_every,
                    md_trajectory_every=trajectory_every,
                    md_coulomb_core_regularized=bool(controls["resolve_coulomb_core"]),
                )
                drift = abs(float(record["md_nve_relative_energy_drift"]))
                if "hh_core_min_bohr" in controls:
                    record["md_hh_core_min_bohr"] = controls["hh_core_min_bohr"]
                record["md_energy_quality"] = (
                    "passed" if drift <= MAX_NVE_RELATIVE_ENERGY_DRIFT else "warning"
                )
                record["status"] = "success" if ion is not None and drift <= MAX_NVE_RELATIVE_ENERGY_DRIFT else "failed"
                print(
                    f"    MD + analysis success in {md_elapsed / 60.0:.1f} min; "
                    f"NVE drift={record['md_nve_relative_energy_drift']:.3e} "
                    f"({record['md_energy_quality']})"
                )
            except Exception as exc:
                record.update(
                    status="failed",
                    md_status="failed",
                    md_error_type=type(exc).__name__,
                    md_error=" ".join(str(exc).split()),
                )
                print(f"    MD FAILED: {type(exc).__name__}: {exc}")
            if md_result is not None and ion is not None:
                try:
                    plot_comparison(case_dir, ion, md_result, te_ev, ti_ev)
                    record["plot_status"] = "success"
                except Exception as exc:
                    record.update(
                        status="partial",
                        plot_status="failed",
                        plot_error_type=type(exc).__name__,
                        plot_error=" ".join(str(exc).split()),
                    )
                    print(f"    PLOT FAILED: {type(exc).__name__}: {exc}")
            record["case_elapsed_s"] = time.perf_counter() - case_started
            records.append(record)
            _atomic_json(case_dir / "case_summary.json", record)
            _write_summary(records, selected)

            elapsed = time.perf_counter() - scan_started
            eta = elapsed / completed * (total_cases - completed)
            print(
                f"    Overall: {completed}/{total_cases}, "
                f"elapsed={elapsed / 3600.0:.2f} h, "
                f"ETA={eta / 3600.0:.2f} h"
            )

    _write_summary(records, selected)
    failures = sum(record.get("status") != "success" for record in records)
    successes = len(records) - failures
    print(f"\nFinished: {successes}/{len(records)} successful")
    print(f"Results: {CASE_DIR}")
    if REQUIRE_ALL_CASES and successes != total_cases:
        raise RuntimeError(
            "Full CH2 benchmark recomputation requires every case to succeed; "
            f"got {successes}/{total_cases}. Inspect summary.json and the "
            "per-case md/screen.log files."
        )


def rdf_structure_factors(
    case_dir: Path,
    md: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform every RDF block, then average the resulting partial S(k)."""
    from otter.numerics.transforms import (
        precompute_dst_lattice_transform_like,
        radial_forward,
    )
    md_reader = globals()["md"]
    rdf_path = case_dir / "md/rdf_blocks.dat"
    r_rdf, g_blocks = md_reader._read_rdf(rdf_path, len(PAIR_INDICES))

    # LAMMPS reports RDF values at bin centres.  Interpolate h=g-1 onto the
    # strict r_i=i*dr DST-I lattice used by Otter and close the unresolved tail
    # to h=0 at the next lattice point.
    dr = float(np.mean(np.diff(r_rdf)))
    r_lattice = dr * np.arange(1, r_rdf.size + 1, dtype=float)
    transform = precompute_dst_lattice_transform_like(
        r_lattice,
        n_grid=r_rdf.size + 1,
    )
    h_lattice = np.empty(
        (g_blocks.shape[0], len(PAIR_INDICES), transform.r.size),
        dtype=float,
    )
    for block in range(g_blocks.shape[0]):
        for pair in range(len(PAIR_INDICES)):
            h_rdf = g_blocks[block, :, pair] - 1.0
            h_lattice[block, pair] = np.interp(
                transform.r,
                r_rdf,
                h_rdf,
                left=float(h_rdf[0]),
                right=0.0,
            )

    h_k = radial_forward(h_lattice, transform)
    counts = np.asarray(md["md_particle_counts"], dtype=float)
    box_length = float(md["md_box_length_bohr"])
    partial_density = counts / box_length**3
    pair_scale = np.asarray(
        [
            np.sqrt(partial_density[left] * partial_density[right])
            for left, right in PAIR_INDICES
        ]
    )
    diagonal = np.asarray([1.0 if left == right else 0.0
                           for left, right in PAIR_INDICES])
    s_blocks = (
        diagonal[None, :, None]
        + pair_scale[None, :, None] * h_k
    )
    s_mean = np.mean(s_blocks, axis=0).T
    s_sem = np.std(s_blocks, axis=0, ddof=1).T / np.sqrt(s_blocks.shape[0])
    return np.asarray(transform.k), s_mean, s_sem


def collect_results(settings) -> dict[str, np.ndarray]:
    """Assemble only the outputs of the just-completed public calculation.

    No accepted archive or private application directory is used. All nine
    cases must pass their convergence and MD energy checks before plotting.
    """
    summary = json.loads((CASE_DIR / "summary.json").read_text())
    records = summary["cases"]
    expected = {(te, alpha) for te in TE_VALUES_EV for alpha in TI_OVER_TE}
    actual = {(row["te_ev"], row["alpha"]) for row in records}
    if len(records) != len(expected) or actual != expected or any(
        item.get("status") != "success" or item.get("md_energy_quality") != "passed"
        or not np.isclose(item["ti_ev"], item["te_ev"] * item["alpha"])
        for item in records
    ):
        raise RuntimeError("Incomplete or failed CH2 run; inspect summary.json")
    r_hnc = np.linspace(0.0, 10.0, 2001)
    k_hnc = np.linspace(0.0, 4.5, 1801)
    data = {"hnc_r_bohr": r_hnc, "hnc_k_bohr_inv": k_hnc}
    arrays = {key: [] for key in (
        "te_ev", "ti_ev", "alpha", "hnc_gij_r", "hnc_sij_k",
        "md_gij_r", "md_gij_sem", "md_sij_k", "md_sij_sem",
        "md_sij_from_rdf", "md_sij_from_rdf_sem", "hnc_elapsed_s", "md_elapsed_s",
        "g_rmse", "s_rmse", "md_sij_estimator_rmse", "md_sij_estimator_signed_mean",
        "md_sij_estimator_max_abs", "md_nve_relative_energy_drift",
        "md_nve_mean_temperature_k",
    )}
    for record in sorted(records, key=lambda row: (row["te_ev"], row["ti_ev"])):
        te, ti = record["te_ev"], record["ti_ev"]
        directory = CASE_DIR / f"Te{te:07.3f}_Ti{ti:07.3f}"
        with np.load(directory / "hnc_results.npz", allow_pickle=False) as archive:
            hnc = dict(archive)
        with np.load(directory / "md/md_results.npz", allow_pickle=False) as archive:
            result = dict(archive)
        drift = float(result["md_nve_relative_energy_drift"])
        if not abs(drift) <= MAX_NVE_RELATIVE_ENERGY_DRIFT:
            raise RuntimeError(f"CH2 NVE energy drift at Te={te:g}, Ti={ti:g}: {drift:g}")
        k_rdf, s_rdf, sem_rdf = rdf_structure_factors(directory, result)
        grids = {
            "md_r_bohr": result["md_r_bohr"], "md_k_bohr_inv": result["md_k_bohr_inv"],
            "md_vectors_per_k_bin": result["md_vectors_per_k_bin"], "md_rdf_k_bohr_inv": k_rdf,
        }
        for key, value in grids.items():
            if key in data and (data[key].shape != value.shape or not np.allclose(data[key], value)):
                raise ValueError(f"CH2 comparison requires matching grids: {key}")
            data[key] = value
        g = np.asarray([np.interp(r_hnc, hnc["r_bohr"], hnc["gij_r"][a,b]) for a,b in PAIR_INDICES])
        s = np.asarray([np.interp(k_hnc, hnc["k_bohr_inv"], hnc["sij_k"][a,b]) for a,b in PAIR_INDICES])
        values = dict(te_ev=te, ti_ev=ti, alpha=ti/te, hnc_gij_r=g, hnc_sij_k=s,
            md_gij_r=result["md_gij_r"].T, md_gij_sem=result["md_gij_block_sem"].T,
            md_sij_k=result["md_sij_k"].T, md_sij_sem=result["md_sij_frame_sem"].T,
            md_sij_from_rdf=s_rdf.T, md_sij_from_rdf_sem=sem_rdf.T,
            md_nve_relative_energy_drift=drift,
            md_nve_mean_temperature_k=result["md_nve_mean_temperature_k"].item(),
            hnc_elapsed_s=record["hnc_elapsed_s"], md_elapsed_s=record["md_elapsed_s"])
        k = data["md_k_bohr_inv"]
        reliable = (data["md_vectors_per_k_bin"] >= MIN_VECTORS_PER_K_BIN) & (k <= 4.0)
        overlap = reliable & (k >= k_rdf[0]) & (k <= k_rdf[-1])
        if not np.any(overlap):
            raise ValueError("No reliable common structure-factor bins")
        r = data["md_r_bohr"]
        visible_r = (r >= R_RANGE_BOHR[0]) & (r <= R_RANGE_BOHR[1])
        g_delta = result["md_gij_r"][visible_r].T - np.asarray(
            [np.interp(r[visible_r], r_hnc, y) for y in g]
        )
        s_delta = result["md_sij_k"].T - np.asarray([np.interp(k, k_hnc, y) for y in s])
        estimator_delta = np.asarray([np.interp(k[overlap], k_rdf, y) for y in s_rdf.T]) - result["md_sij_k"][overlap].T
        values.update(g_rmse=np.sqrt(np.mean(g_delta**2, axis=1)),
            s_rmse=np.sqrt(np.mean(s_delta[:,reliable]**2, axis=1)),
            md_sij_estimator_rmse=np.sqrt(np.mean(estimator_delta**2, axis=1)),
            md_sij_estimator_signed_mean=np.mean(estimator_delta, axis=1),
            md_sij_estimator_max_abs=np.max(np.abs(estimator_delta), axis=1))
        for key in arrays:
            arrays[key].append(values[key])
        print(f"Te={te:g}, Ti={ti:g}: HNC={record['hnc_elapsed_s']:.3f} s, "
              f"MD={record['md_elapsed_s']/60:.2f} min; "
              f"dt={record['timestep_ps']:.6g} ps, MPI={settings['mpi_processes']}, "
              f"L={float(result['md_box_length_bohr']):.6g} Bohr", flush=True)
    data.update({key: np.asarray(value) for key, value in arrays.items()})
    return data


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_ch2_hnc_md/thumbnail.png"
