"""Minimal multicomponent workflow for g_ij(r) and S_ij(k)."""

from itertools import combinations_with_replacement
from pathlib import Path

import matplotlib.pyplot as plt

from otter import run_formula_workflow
from otter.plotting import grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
FORMULA = "C10H8O4"
RHO_G_CC = 1.3
TE_EV = 8.617333262  # 100 kK
TI_EV = TE_EV
over_write = {"electronic_model": "tf"}  # Thomas–Fermi electrons for this mixture.
SAVE_NPZ = False
SAVE_FIGURES = False
# =============================================================================

def main() -> None:
    options = {
        "save_state_npz": SAVE_NPZ,
        "save_state_path": Path("outputs/mixture_state.npz"),
    }
    result = run_formula_workflow(
        FORMULA, TE_EV, RHO_G_CC, ion_temperature_ev=TI_EV, **(options | over_write)
    )
    ion = result["ion"]
    species = ion["species"]
    with style_context("thesis", palette="bing"):
        fig, (ax_g, ax_s) = plt.subplots(
            1, 2, figsize=grid_figsize(1, 2), layout="constrained"
        )
        for i, j in combinations_with_replacement(range(len(species)), 2):
            label = f"{species[i]}-{species[j]}"
            ax_g.plot(ion["r"], ion["gij_r"][i, j], label=label)
            ax_s.plot(ion["k"], ion["sij_k"][i, j], label=label)
        ax_g.set(xlabel=r"$r\,[a_B]$", ylabel=r"$g_{ij}(r)$", xlim=(-0.5, 20.0))
        ax_s.set(xlabel=r"$k\,[a_B^{-1}]$", ylabel=r"$S_{ij}(k)$", xlim=(0.0, 20.0))
        for ax in (ax_g, ax_s):
            ax.legend()
        if SAVE_FIGURES:
            paths = save_figure(fig, Path("outputs/mixture_gij_sij"))
            print("Saved figures", *paths.values())
    if path := result.get("saved_paths", {}).get("state_npz"):
        print("Saved", path)
    plt.show()


if __name__ == "__main__":
    main()
