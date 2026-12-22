"""Carbon ionization and electronic structure versus density"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FuncFormatter
import numpy as np

from otter.electronic import FullExternalConfig, solve_full_only
from otter.numerics.constants import HA_TO_EV
from otter.plotting import PALETTES, grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "C"
TE_EV = 100.0
RHO_VALUES_G_CC = (
    0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
    0.8, 0.9, 1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2,
    2.1, 2.2, 2.3, 2.35, 2.4, 2.5, 2.55, 2.6, 2.7, 2.8, 2.9, 3, 3.2, 3.5, 3.8, 4,
    4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5, 5.2, 5.4, 5.5, 5.6, 5.8, 6, 8,
    10, 15, 20, 30, 50, 75, 100, 116, 136, 150, 185, 200, 216, 250, 270, 300, 320,
    350, 370, 400, 450,
)
over_write = {}
# =============================================================================


FIGURE_DIR = Path.cwd() / "benchmarks/outputs/carbon_ionization_levels/figures"
FIGURE_WIDTH_IN = 5.1
SINGLE_PANEL_SIZE = grid_figsize(1, 1, cell_width=FIGURE_WIDTH_IN, cell_height=3.25)
LEVELS_SIZE = grid_figsize(2, 1, cell_width=FIGURE_WIDTH_IN, cell_height=2.1)
DOS_Y_MIN = 1e-4
DISPLAYED_SHELLS = ("1s", "2s", "2p", "3s", "3p", "3d")
DOS_DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "bing_density", [PALETTES["bing"][index] for index in (1, 5, 2)],
)


def main(**overrides):
    overrides = over_write | overrides
    state = {"rho_g_cc": RHO_VALUES_G_CC, "zbar": [], "zstar": [], "mu_ha": []}
    energy_ev = np.full((len(RHO_VALUES_G_CC), len(DISPLAYED_SHELLS)), np.nan)
    shell_charge = np.full_like(energy_ev, np.nan)
    spectra = {}
    for i, rho in enumerate(RHO_VALUES_G_CC):
        aa = solve_full_only(configuration(rho, **overrides))
        if not aa["stage2_converged"]:
            raise RuntimeError(f"{ELEMENT}: full SCF failed at {TE_EV:g} eV, {rho:g} g/cm³.")
        if not np.isfinite([aa["zbar"], aa["zstar"], aa["mu"]]).all():
            raise ValueError(f"Non-finite ionization or chemical potential at {rho:g} g/cm³.")
        state["zbar"].append(aa["zbar"])
        state["zstar"].append(aa["zstar"])
        state["mu_ha"].append(aa["mu"])
        edge = aa["bound_energy_cut_ha"]
        resolved = aa["threshold_state_status"] not in {"marginal", "unresolved"}
        for row, ell in enumerate(np.asarray(aa["bound_l_list"], dtype=int)):
            if ell > 2:
                continue
            for radial, energy in enumerate(aa["bound_energy_ha"][row][:3 - ell]):
                shell = f"{radial + ell + 1}{'spd'[ell]}"
                j = DISPLAYED_SHELLS.index(shell)
                if np.isfinite(energy) and energy < edge and (resolved or shell == "1s"):
                    energy_ev[i, j] = (energy - edge) * HA_TO_EV
                shell_charge[i, j] = aa["bound_q_ion_ws"][row, radial]
        spectra[rho] = (
            aa["dos_cont_ws_energy_ha"], aa["dos_cont_ws"],
        )
    plot_ionization(state)
    state.update(level_labels=DISPLAYED_SHELLS, level_energy_relative_edge_ev=energy_ev,
                 level_q_ion_ws=shell_charge)
    plot_bound_levels(state, FIGURE_DIR / "carbon_bound_levels")
    plot_density_dos(spectra)
    plt.show()


def plot_ionization(state):
    with style_context("thesis", palette="bing"):
        fig, axis = plt.subplots(figsize=SINGLE_PANEL_SIZE, layout="constrained")
        zbar, = axis.plot(
            state["rho_g_cc"], state["zbar"], "o-", ms=3, label=r"$\overline{Z}$",
        )
        zstar, = axis.plot(state["rho_g_cc"], state["zstar"], "s--", ms=3, label=r"$Z^*$")
        axis.set(xscale="log", xlabel=r"$\rho$ [g cm$^{-3}$]", ylabel="Mean ionization",
                 title=rf"{ELEMENT} ionization and $\mu$ at $T_e={TE_EV:g}$ eV")
        axis.yaxis.set_ticks_position("left")

        mu_axis = axis.twinx()
        mu = draw_chemical_potential(mu_axis, state)
        mu_axis.yaxis.set_ticks_position("right")
        mu_axis.tick_params(axis="y", colors=mu.get_color())
        mu_axis.yaxis.label.set_color(mu.get_color())
        mu_axis.legend(handles=[zbar, zstar, mu], loc="upper center", ncol=3)
        save_figure(fig, FIGURE_DIR / "carbon_ionization", tight=False)


def plot_bound_levels(state, output):
    """Plot bound energies relative to the continuum and ionic charge per shell."""
    rho = state["rho_g_cc"]
    energy_ev = np.where(state.get("level_is_bound", True),
                         state["level_energy_relative_edge_ev"], np.nan)
    shell_charge = np.where(state.get("level_q_ion_ws_is_available", True),
                            state["level_q_ion_ws"], np.nan)
    with style_context("thesis", palette="bing"):
        fig, axes = plt.subplots(
            2, 1, figsize=LEVELS_SIZE, sharex=True, layout="constrained",
        )
        for axis, core in zip(axes, (True, False)):
            charge_axis = axis.twinx()
            charge_axis.patch.set_visible(False)
            for column, shell in enumerate(state["level_labels"]):
                if shell not in DISPLAYED_SHELLS or (shell == "1s") != core:
                    continue
                color = PALETTES["bing"][DISPLAYED_SHELLS.index(shell)]
                if np.any(np.isfinite(energy_ev[:, column])):
                    axis.plot(rho, energy_ev[:, column], "o-", color=color,
                              ms=3.8, alpha=0.65, label=shell)
                if np.any(np.isfinite(shell_charge[:, column])):
                    charge_axis.plot(rho, shell_charge[:, column], "x--", color=color,
                                     ms=4.2)
            axis.axhline(0, color="0.25", ls=":", lw=1)
            axis.set(xscale="log", ylabel="Energy [eV]",
                     title="Core level" if core else "Outer levels")
            handles, _ = axis.get_legend_handles_labels()
            if charge_axis.lines:
                charge_axis.set(ylabel=r"$Q^{\rm ion}_{nl}$ [e]", ylim=(0, None))
                handles.append(Line2D([], [], color="0.25", ls="--", marker="x",
                                      ms=4.2, label=r"$Q^{\rm ion}_{nl}$"))
            else:
                charge_axis.set_visible(False)
            if handles:
                axis.legend(handles=handles, ncol=2, fontsize=9, loc="best")
        axes[-1].set_xlabel(r"$\rho$ [g cm$^{-3}$]")
        fig.suptitle(rf"{ELEMENT} orbital levels at $T_e={TE_EV:g}$ eV")
        save_figure(fig, output, tight=False)


def draw_chemical_potential(axis, state):
    line, = axis.plot(state["rho_g_cc"], state["mu_ha"], "o-", color=PALETTES["bing"][2],
                      lw=2.3, ms=3.8, alpha=0.65, label=r"$\mu$")
    axis.axhline(0, color="0.35", ls=":", lw=0.9)
    axis.set_ylabel(r"$\mu$ [Ha]")
    return line


def plot_density_dos(spectra):
    """Overlay every continuum spectrum on a shared logarithmic DOS axis."""
    densities = np.asarray(sorted(spectra))
    e_min, e_max = 1e-4, 100
    curves = {}
    for rho, (energy, dos) in spectra.items():
        last_energy = min(e_max, energy[-1])
        stop = np.searchsorted(energy, last_energy)
        curves[rho] = (np.r_[energy[:stop], last_energy],
                       np.r_[dos[:stop], np.interp(last_energy, energy, dos)])
    density_scale = LogNorm(densities[0], densities[-1] if densities.size > 1 else 2 * densities[0])
    density_colors = ScalarMappable(norm=density_scale, cmap=DOS_DENSITY_CMAP)
    density_label = r"Density [g cm$^{-3}$]"
    dos_label = "DOS [states/Ha per WS sphere]"
    title = rf"Continuum DOS: {ELEMENT} at $T_e={TE_EV:g}$ eV"
    density_ticks = [rho for rho in (0.1, 0.3, 1, 3, 10, 30, 100, 300) if rho in spectra]
    if densities[-1] not in density_ticks:
        density_ticks.append(densities[-1])

    with style_context("thesis", palette="bing"):
        fig, axis = plt.subplots(figsize=SINGLE_PANEL_SIZE, layout="constrained")
        for rho in densities:
            energy, dos = curves[rho]
            guide = rho in density_ticks
            axis.plot(energy, dos, color=density_colors.to_rgba(rho),
                      lw=1.35 if guide else 0.65, alpha=1 if guide else 0.62,
                      zorder=3 if guide else 2)
        axis.set(
            xscale="log", xlim=(e_min, e_max),
            yscale="log", ylim=(DOS_Y_MIN, None),
            xlabel="Energy [Ha]", ylabel=dos_label, title=title,
        )
        bar = fig.colorbar(density_colors, ax=axis, label=density_label, ticks=density_ticks)
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        save_figure(fig, FIGURE_DIR / "dos_vs_density", tight=False)


def configuration(rho, **over_write):
    return FullExternalConfig(
        element=ELEMENT, rho_g_cc=rho, temperature_ev=TE_EV,
        run_mode="full", **over_write,
    )


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_carbon_ionization_levels/thumbnail.png"
