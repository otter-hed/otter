"""Al: elastic Rayleigh weight versus density"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import otter
from otter import rayleigh_weight
from otter.plotting import grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "Al"
RHO_VALUES_G_CC = (2.7, 8.1, 15.0)
TE_EV = 10.0
TI_EV = 10.0
over_write = {
    "hnc_tol": 1e-06,
    "hnc_closure_transform_tol": 0.001,
}
# =============================================================================


def main() -> None:
    states = []
    for rho in RHO_VALUES_G_CC:
        path = OUTPUT_DIR / f"{ELEMENT}_rho{rho:g}_Te{TE_EV:g}_Ti{TI_EV:g}.npz"
        options = {
            "save_state_npz": True,
            "save_state_path": path,
            "state_export_profile": "ion_structure",
        }
        plasma = otter.Plasma(
            formula=ELEMENT,
            rho_g_cc=rho,
            Te_ev=TE_EV,
            Ti_ev=TI_EV,
            **(options | over_write),
        )
        result = plasma.solve()
        states.append((rho, result["ion"]))
    plot(states)
    plt.show()


OUTPUT_DIR = Path.cwd() / "benchmarks/outputs/al_rayleigh_weight_10ev"


def plot(states) -> None:
    with style_context("thesis", palette="bing"):
        fig, axes = plt.subplots(
            2,
            2,
            figsize=grid_figsize(2, 2),
            squeeze=False,
        )
        palette = ("#2E5EAA", "#E76F51", "#23BB62")
        colours = [palette[i % len(palette)] for i in range(len(states))]
        for (rho, ion), colour in zip(states, colours, strict=True):
            label = rf"$\rho={rho:g}\ \mathrm{{g\,cm^{{-3}}}}$"
            k = ion["k"]
            f, q, sii = ion["f_k"][0], ion["q_k"][0], ion["sij_k"][0, 0]
            axes[0, 0].plot(k, q, color=colour, label=label + r", $q$")
            axes[0, 0].plot(k, f, color=colour, ls="--", label=label + r", $f$")
            axes[0, 1].plot(k, sii, color=colour, label=label)
            axes[1, 0].plot(k, q + f, color=colour, label=label)
            axes[1, 1].plot(k, rayleigh_weight(f, q, sii), color=colour, label=label)

        axes[0, 0].set(title=r"Form-factor components", ylabel=r"$q(k),\ f(k)$")
        axes[0, 1].set(title=r"Ionic structure", ylabel=r"$S_{ii}(k)$")
        axes[1, 0].set(title=r"Total form factor", ylabel=r"$q(k)+f(k)$")
        axes[1, 1].set(title=r"Rayleigh weight", ylabel=r"$W(k)$")
        for axis in axes.flat:
            axis.set_xlabel(r"$k$ [Bohr$^{-1}$]")
            axis.set_xlim(-0.05, 12.0)

        density_handles = [
            Line2D(
                [0.0],
                [0.0],
                color=colour,
                label=rf"${rho:g}\ \mathrm{{g\,cm^{{-3}}}}$",
            )
            for (rho, _), colour in zip(states, colours, strict=True)
        ]
        component_handles = [
            Line2D([0.0], [0.0], color="0.25", ls="-", label=r"$q(k)$"),
            Line2D([0.0], [0.0], color="0.25", ls="--", label=r"$f(k)$"),
        ]
        fig.legend(
            handles=density_handles + component_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=5,
            frameon=False,
        )
        fig.suptitle(
            rf"{ELEMENT}: static Rayleigh weight, $T_e={TE_EV:g}$ eV, $T_i={TI_EV:g}$ eV",
            y=0.99,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
        save_figure(fig, OUTPUT_DIR / "figures" / "al_rayleigh_weight_10ev", close=False)


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_al_rayleigh_weight/thumbnail.png"
