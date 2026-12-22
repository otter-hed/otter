"""Mixture screening, effective pair potentials, and ionic structure."""

from itertools import combinations_with_replacement, cycle
from pathlib import Path

import matplotlib.pyplot as plt

import otter
from otter.numerics.constants import EV_TO_HA
from otter.plotting import grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
FORMULA = "C10H8O4"
RHO_G_CC = 1.3
TE_EV = 8.617333262  # 100 kK
TI_EV = TE_EV

# Choose "qm" (Kohn–Sham, default) or "tf" (Thomas–Fermi).
over_write = {"electronic_model": "tf"}

SAVE_NPZ = False
SAVE_FIGURES = False
# =============================================================================


def main() -> None:
    options = {
        "save_state_npz": SAVE_NPZ,
        "save_state_path": Path("outputs/mixture_state.npz"),
    }
    plasma = otter.Plasma(
        formula=FORMULA,
        rho_g_cc=RHO_G_CC,
        Te_ev=TE_EV,
        Ti_ev=TI_EV,
        **(options | over_write),
    )
    result = plasma.solve()

    with style_context("thesis", palette="bing"):
        fig = plot_ionic_structure(result)
        if SAVE_FIGURES:
            paths = save_figure(fig, Path("outputs/mixture_structure"))
            print("Saved figures", *paths.values())
    if path := result.get("saved_paths", {}).get("state_npz"):
        print("Saved", path)
    plt.show()


def plot_ionic_structure(result):
    ion = result["ion"]
    r, k, species = ion["r"], ion["k"], ion["species"]
    ion_temperature_ha = result["ion_temperature_ev"] * EV_TO_HA
    r_visible, k_visible = r <= 9.0, k <= 8.0
    r, k = r[r_visible], k[k_visible]
    reduced_potentials = ion["vij_r"][:, :, r_visible] / ion_temperature_ha
    fig, ((ax_v, ax_scr), (ax_g, ax_s)) = plt.subplots(
        2, 2, figsize=grid_figsize(2, 2), sharex="col", layout="constrained"
    )

    pairs = []
    species_colors = {}
    unlike_linestyles = cycle(("--", "-.", ":"))
    for i, j in combinations_with_replacement(range(len(species)), 2):
        label = f"{species[i]}–{species[j]}"
        linestyle = "-" if i == j else next(unlike_linestyles)
        line, = ax_g.plot(
            r, ion["gij_r"][i, j, r_visible], linestyle=linestyle, label=label
        )
        pairs.append(line)
        if i == j:
            species_colors[i] = line.get_color()
        style = {"color": line.get_color(), "linestyle": linestyle}
        ax_v.plot(r, reduced_potentials[i, j], **style)
        ax_s.plot(k, ion["sij_k"][i, j, k_visible], **style)

    for i, symbol in enumerate(species):
        ax_scr.plot(
            k, ion["n_scr_k"][i, k_visible], color=species_colors[i], label=symbol
        )

    reference = {"color": "0.55", "linestyle": ":", "linewidth": 0.8, "zorder": 0}
    ax_v.axhline(0, **reference)
    ax_v.axhline(1, **reference)
    ax_g.axhline(1, **reference)
    ax_s.axhline(0, **reference)
    ax_s.axhline(1, **reference)
    ax_v.set_ylabel(r"$V_{ij}(r)/(k_{\mathrm{B}}T_{\mathrm{ion}})$")
    ax_v.set_yscale("symlog", linthresh=1.0)
    ax_v.set_ylim(bottom=min(-1.0, 1.1 * reduced_potentials.min()))
    ax_scr.set(ylabel=r"$\tilde{n}^{\mathrm{scr}}_i(k)$")
    ax_g.set(xlabel=r"$r$ [$a_0$]", ylabel=r"$g_{ij}(r)$", xlim=(0, 9))
    ax_s.set(
        xlabel=r"$k$ [$a_0^{-1}$]", ylabel=r"$S_{ij}^{\mathrm{AL}}(k)$",
        xlim=(0, 8),
    )
    ax_scr.legend(loc="upper right", frameon=False)
    fig.legend(handles=pairs, loc="outside lower center", ncols=min(len(pairs), 6))
    fig.suptitle(
        f"{result['formula']}  |  {result['rho_g_cc']:g} g/cm³  |  "
        f"$T_e$ = {result['temperature_ev']:g} eV  |  "
        f"$T_i$ = {result['ion_temperature_ev']:g} eV"
    )
    return fig


if __name__ == "__main__":
    main()
