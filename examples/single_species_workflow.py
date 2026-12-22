"""Aluminium electron densities, pair potentials and ion correlations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import otter
from otter.electronic.orbitals import finite_bound_levels
from otter.plotting import grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "Al"
RHO_G_CC = 8.1
TE_EV = 15.0
TI_EV = TE_EV
over_write = {}

SAVE_NPZ = True
SAVE_FIGURES = True
# =============================================================================

OUTPUT_DIR = Path.cwd() / "outputs"
FIGURE_STEM = OUTPUT_DIR / "single_species_aa_qoz_hnc"
DOS_FIGURE_STEM = OUTPUT_DIR / "single_species_dos"


def main(**overrides) -> None:
    rho = f"{RHO_G_CC:g}".replace(".", "p")
    temperature = f"T{TE_EV:g}" if TI_EV == TE_EV else f"Te{TE_EV:g}_Ti{TI_EV:g}"
    output = OUTPUT_DIR / f"{ELEMENT.lower()}_rho{rho}_{temperature}_state.npz"
    options = {"save_state_path": output, "save_state_npz": SAVE_NPZ}
    plasma = otter.Plasma(
        formula=ELEMENT,
        rho_g_cc=RHO_G_CC,
        Te_ev=TE_EV,
        Ti_ev=TI_EV,
        **(options | over_write | overrides),
    )
    result = plasma.solve()
    electronic = result["electronic"]["species"][0]["result"]
    with style_context("thesis", palette="bing"):
        figure = plot_structure(electronic, result["ion"])
        if SAVE_FIGURES:
            print("Saved figures", *save_figure(figure, FIGURE_STEM).values())
        energies = electronic.get("dos_cont_ws_energy_ha")
        if (energies is not None and len(energies)
                and electronic.get("dos_cont_ws") is not None):
            title = (
                rf"{ELEMENT}, $\rho={RHO_G_CC:g}$ g cm$^{{-3}}$, "
                rf"$T_e={TE_EV:g}$ eV, $\mu={electronic['mu']:.5f}$ Ha"
            )
            dos = plot_dos(electronic, title=title)
            if SAVE_FIGURES:
                paths = save_figure(dos, DOS_FIGURE_STEM, tight=False)
                print("Saved DOS", *paths.values())
    if path := result.get("saved_paths", {}).get("state_npz"):
        print("Saved", path)
    plt.show()


DENSITY_LABELS = {
    "n_full": r"$n_{\mathrm{full}}$",
    "n_bound": r"$n_{\mathrm{bound}}$",
    "n_cont": r"$n_{\mathrm{cont}}$",
    "n_ion": r"$n_{\mathrm{ion}}$",
    "n_ext": r"$n_{\mathrm{ext}}$",
    "n_pa": r"$n_{\mathrm{pa}}$",
    "n_scr": r"$n_{\mathrm{scr}}$",
}


def plot_dos(electronic, *, title):
    """Mark the bound energies and plot the continuum WS DOS on adjoining scales."""
    levels = finite_bound_levels(electronic)
    binding = -levels["bound_energy_ha"]
    e_cont = electronic["dos_cont_ws_energy_ha"]
    letters = "spdfghiklm"
    fig, (bound, cont) = plt.subplots(
        1,
        2,
        sharey=True,
        figsize=grid_figsize(1, 1, cell_width=7.8, cell_height=3.4),
        gridspec_kw={"width_ratios": (1.2, 1)},
    )
    fig.subplots_adjust(left=.14, right=.98, bottom=.26, top=.84, wspace=0)
    # Plot positive binding energies in reverse order and label them by E < 0.
    left_edge = 10 ** np.ceil(np.log10(1.1 * binding.max())) if binding.size else 1.
    right_edge = .25 * binding.min() if binding.size else .1
    bound.set_xscale("log")
    bound.set_xlim(left_edge, right_edge)
    bound.xaxis.set_major_formatter("−{x:g}")
    for energy, radial_index, ell in zip(
        binding, levels["bound_n_index"], levels["bound_l"], strict=True,
    ):
        n = radial_index + ell
        label = f"{n}{letters[ell]}" if ell < len(letters) else f"n={n}, l={ell}"
        bound.axvline(energy, color="black", lw=1.2)
        bound.annotate(label, (energy, .55), xycoords=("data", "axes fraction"),
                       xytext=(3, 0), textcoords="offset points",
                       ha="left", va="center", rotation=90)

    cont.plot(e_cont, electronic["dos_cont_ws"], color="black")
    cont.set(xlim=(0, e_cont[-1]), ylim=(0, None))
    cont.xaxis.set_major_locator(MaxNLocator(nbins=4))
    bound.spines["right"].set_visible(False)
    cont.spines["left"].set_visible(False)
    cont.axvline(0, color="0.5", ls=":", lw=1)
    # A break separates the finite log range from E = 0.
    bound.plot([.99], [0], marker=[(-.5, -1), (.5, 1)], markersize=6,
               color="black", ls="none", transform=bound.transAxes, clip_on=False)
    bound.tick_params(axis="y", which="both", right=False)
    cont.tick_params(axis="y", which="both", left=False)
    bound.set_ylabel("DOS (states/Ha)")
    fig.supxlabel("Energy (Ha)", y=.07, fontsize=plt.rcParams["axes.labelsize"])
    fig.suptitle(f"DOS: {title}")
    return fig


def plot_structure(electronic, ion):
    fig, axes = plt.subplots(
        2,
        3,
        figsize=grid_figsize(2, 3),
        constrained_layout=True,
    )
    ax_density, ax_potential, ax_vr, ax_gii, ax_sii, ax_vk = axes.ravel()

    r_e = np.asarray(electronic["r"], dtype=float)
    shell = 4 * np.pi * r_e**2
    for key, label in DENSITY_LABELS.items():
        values = electronic.get(key)
        if np.shape(values) == r_e.shape:
            ax_density.plot(r_e, shell * values, label=label)
    if "n0" in electronic:
        ax_density.plot(
            r_e, shell * electronic["n0"], color="black", ls="--", label=r"$n_0$"
        )
    r_ws = electronic.get("r_ws", (electronic.get("meta") or {}).get("r_ws_bohr"))
    if r_ws is not None:
        ax_density.axvline(
            r_ws,
            color="black",
            linestyle=":",
            linewidth=1.1,
            label=r"$R_{\mathrm{ws}}$",
        )
    ax_density.set(xlabel=r"$r\,[a_B]$", ylabel=r"$4\pi r^2 n(r)\,[a_B^{-1}]$",
                   xlim=(-0.5, 8), ylim=(-0.5, 15))
    ax_density.legend()

    if "v_full" in electronic:
        ax_potential.plot(
            r_e,
            np.asarray(electronic["v_full"], dtype=float),
            label=r"$V_{\mathrm{eff}}^{\mathrm{full}}$",
        )
    if "v_ext" in electronic:
        ax_potential.plot(
            r_e,
            np.asarray(electronic["v_ext"], dtype=float),
            label=r"$V_{\mathrm{eff}}^{\mathrm{ext}}$",
        )
    ax_potential.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    if r_ws is not None:
        ax_potential.axvline(
            r_ws,
            color="black",
            linestyle=":",
            linewidth=1.1,
            label=r"$R_{\mathrm{ws}}$",
        )
    ax_potential.set(
        xlabel=r"$r\,[a_B]$", ylabel=r"$V_{\mathrm{eff}}(r)\,[\mathrm{Ha}]$",
        xlim=(-0.5, 8.0), ylim=(-1.0, 1.0),
    )
    ax_potential.legend()

    r_ion = np.asarray(ion["r"], dtype=float)
    ax_gii.plot(r_ion, ion["gij_r"][0, 0], label=r"$g_{ii}(r)$")
    ax_gii.set(xlabel=r"$r\,[a_B]$", ylabel=r"$g_{ii}(r)$", xlim=(-0.5, 20.0))
    ax_gii.legend()

    k_ion = np.asarray(ion["k"], dtype=float)
    ax_sii.plot(k_ion, ion["sij_k"][0, 0], label=r"$S_{ii}(k)$")
    ax_sii.set(xlabel=r"$k\,[a_B^{-1}]$", ylabel=r"$S_{ii}(k)$", xlim=(0.0, 20.0))
    ax_sii.legend()

    for ax, coordinate, x, upper, unit, linear_range in (
        (ax_vr, "r", r_ion, 12.0, r"Ha", 1.0),
        (ax_vk, "k", k_ion, 8.0, r"Ha $a_B^3$", 10.0),
    ):
        mask = x <= upper
        ax.plot(x[mask], ion[f"vij_{coordinate}"][0, 0, mask], label=r"$V_{ii}$")
        ax.plot(x[mask], ion[f"v_ei_{coordinate}"][0, mask], ls="--", label=r"$V_{ei}$")
        ax.axhline(0.0, color="0.5", lw=0.8, ls=":")
        ax.set_yscale("symlog", linthresh=linear_range)
        ax.set(xlim=(0.0, upper), ylabel=unit,
               xlabel=r"$r$ [$a_B$]" if coordinate == "r" else r"$k$ [$a_B^{-1}$]",
               title=rf"$V_{{ii}}({coordinate}),\ V_{{ei}}({coordinate})$")
        ax.legend()
    return fig


if __name__ == "__main__":
    main()
