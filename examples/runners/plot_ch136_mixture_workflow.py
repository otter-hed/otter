"""CH1.36: multicomponent electronic-to-ionic workflow"""

from itertools import combinations_with_replacement
from pathlib import Path

import matplotlib.pyplot as plt

import otter
from otter import save_plasma_state
from otter.numerics.constants import KELVIN_TO_EV
from otter.plotting import PAIR_COLORS, grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
FORMULA = "CH1.36"
RHO_G_CC = 5.0
TE_EV = 100_000 * KELVIN_TO_EV
TI_EV = TE_EV
over_write = {}
# =============================================================================


def main(**overrides):
    plasma = otter.Plasma(
        formula=FORMULA,
        rho_g_cc=RHO_G_CC,
        Te_ev=TE_EV,
        Ti_ev=TI_EV,
        **(over_write | overrides),
    )
    result = plasma.solve()
    ion = result["ion"]
    symbols = result["species_symbols"]
    output = Path.cwd() / "benchmarks/outputs/mixtures"
    name = f"{FORMULA}_rho{plasma.rho_g_cc:g}_Te{plasma.Te_ev:g}_Ti{plasma.Ti_ev:g}"
    save_plasma_state(output / f"{name}.npz", result)
    title = (f"{FORMULA}, {plasma.rho_g_cc:g} g/cm³, "
             f"Te={plasma.Te_ev:g} eV, Ti={plasma.Ti_ev:g} eV")

    r, k = ion["r"], ion["k"]
    with style_context("thesis", palette="bing"):
        fig, axes = plt.subplots(2, 2, figsize=grid_figsize(2, 2))
        for i, j in combinations_with_replacement(range(len(symbols)), 2):
            label = symbols[i] + symbols[j]
            color = PAIR_COLORS.get(label)
            axes[0, 0].plot(r, ion["gij_r"][i, j], color=color, label=label)
            axes[0, 1].plot(k, ion["sij_k"][i, j], color=color, label=label)
            axes[1, 1].plot(k, ion["vij_k"][i, j], color=color, label=label)
        for i, symbol in enumerate(symbols):
            axes[1, 0].plot(k, ion["n_scr_k"][i], label=symbol,
                            color=PAIR_COLORS.get(symbol * 2))

        axes[0, 0].set(
            title=r"$g_{ab}(r)$",
            xlabel=r"$r$ [Bohr]",
            ylabel=r"$g_{ab}(r)$",
            xlim=(-0.5, 8.0),
            ylim=(-0.05, None),
        )
        axes[0, 1].set(
            title=r"$S_{ab}(k)$",
            xlabel=r"$k$ [Bohr$^{-1}$]",
            ylabel=r"$S_{ab}(k)$",
            xlim=(0.0, 8.0),
        )
        axes[1, 0].set(
            title="Screening clouds",
            xlabel=r"$k$ [Bohr$^{-1}$]",
            ylabel=r"$n_a^{\rm scr}(k)$",
            xlim=(0.0, 8.0),
        )
        axes[1, 1].set(
            title=r"$V_{ab}(k)$",
            xlabel=r"$k$ [Bohr$^{-1}$]",
            ylabel=r"$V_{ab}(k)$ [Ha]",
            xlim=(0.0, 8.0),
        )
        for axis in axes.flat:
            axis.legend(frameon=False)

        fig.suptitle(title, y=0.985)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
        save_figure(fig, output / "figures" / name)
    plt.show()


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_ch136_mixture_workflow/thumbnail.png"
