"""Al: complete electronic-to-ionic workflow"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from otter import (
    PlasmaWorkflowConfig,
    rayleigh_weight,
    solve_plasma_workflow,
)
from otter.io import build_state_arrays, save_npz_atomic
from otter.plotting import grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "Al"
RHO_G_CC = 8.1
TE_EV = 1.0
TI_EV = 1.0
over_write = {}
# =============================================================================


def main(*, export_slide_figures=False, **overrides) -> None:
    overrides = over_write | overrides
    config = PlasmaWorkflowConfig(
        elements=[ELEMENT],
        temperature_ev=TE_EV,
        ion_temperature_ev=TI_EV,
        rho_g_cc=RHO_G_CC,
        **overrides,
    )
    workflow = solve_plasma_workflow(config)
    symbol = workflow["species_symbols"][0]
    state_path = OUTPUT_DIR / f"{symbol}_orbitals_state.npz"
    state = build_state_arrays(workflow)
    save_npz_atomic(state_path, state)

    plot_results(state, config, symbol, export_slide_figures=export_slide_figures)
    print(f"Results: {OUTPUT_DIR.relative_to(Path.cwd())}/")
    plt.show()


OUTPUT_DIR = Path.cwd() / "benchmarks/outputs/al_full_workflow_1ev"
FIGURE_DIR = OUTPUT_DIR / "figures"
ORBITAL_LETTERS = "spdfghiklm"


def plot_results(state, config, symbol, *, export_slide_figures=False):
    electronic_title = (
        rf"{symbol}, $\rho={config.rho_g_cc:g}$ g cm$^{{-3}}$, "
        rf"$T_e={config.temperature_ev:g}$ eV, "
        rf"$\mu={state['mu_ha'][0]:.5f}$ Ha"
    )
    fig_orbitals = plot_bound_orbitals(state, title=electronic_title)
    save_figure(fig_orbitals, FIGURE_DIR / f"{symbol.lower()}_full_workflow_orbitals")

    # Electronic structure.

    with style_context("thesis", palette="bing"):
        r_e = np.asarray(state["species_0_r_bohr"], dtype=float)
        shell = 4.0 * np.pi * r_e**2
        r_ws = float(state["species_0_r_ws_bohr"])
        mask_e = r_e <= 8.0

        fig_electronic, (
            ax_density,
            ax_potential,
            ax_decomposition,
        ) = plt.subplots(
            1,
            3,
            figsize=grid_figsize(1, 3),
            layout="constrained",
        )
        density_curves = [
            (state["species_0_n_full_r"], r"$n^{\rm full}$"),
            (state["species_0_n_ext_r"], r"$n^{\rm ext}$"),
            (state["species_0_n_pa_r"], r"$n^{\rm PA}$"),
            (state["species_0_n_scr_r_native"], r"$n^{\rm scr}$"),
            (state["species_0_n0_bohr3"], r"$n_0$"),
        ]
        n_ion = state["species_0_ion_orbital_density_r"].sum(axis=0)
        density_curves.insert(1, (n_ion, r"$n^{\rm ion}$"))
        for density, label in density_curves:
            ax_density.plot(
                r_e[mask_e],
                (shell * density)[mask_e],
                label=label,
            )
        ax_density.axvline(r_ws, color="0.25", ls=":", lw=1.1, label=r"$R_{\rm WS}$")
        ax_density.set(
            xlabel=r"$r$ [$a_B$]",
            ylabel=r"$4\pi r^2n(r)$ [$a_B^{-1}$]",
            xlim=(-0.5, 8.0),
            ylim=(-1.0, 15.0),
            title="Electronic densities",
        )
        ax_density.legend(ncol=2)

        safe_r = np.maximum(r_e, np.finfo(float).tiny)
        effective_potentials = (
            ("species_0_v_full_r_ha", r"$V_{\rm eff}^{\rm full}$"),
            ("species_0_v_ext_r_ha", r"$V_{\rm eff}^{\rm ext}$"),
        )
        for key, label in effective_potentials:
            ax_potential.plot(
                r_e[mask_e],
                np.asarray(state[key], dtype=float)[mask_e],
                ls="-",
                lw=2.0,
                label=label,
            )
        ax_potential.axhline(0.0, color="0.5", ls=":", lw=0.9)
        ax_potential.axvline(r_ws, color="0.25", ls=":", lw=1.1, label=r"$R_{\rm WS}$")
        ax_potential.set(
            xlabel=r"$r$ [$a_B$]",
            ylabel=r"$V(r)$ [Ha]",
            xlim=(-0.5, 5.0),
            ylim=(-1.0, 1.0),
            title="Effective potentials",
        )
        ax_potential.legend()

        ax_decomposition.plot(
            r_e[mask_e],
            np.asarray(state["species_0_v_full_r_ha"], dtype=float)[mask_e],
            ls="-",
            lw=2.0,
            label=r"$V_{\rm eff}^{\rm full}$",
        )
        ax_decomposition.plot(
            r_e[mask_e],
            np.asarray(state["species_0_v_hartree_r_ha"], dtype=float)[mask_e],
            ls="--",
            lw=1.5,
            label=r"$V_{\rm H}$",
        )
        ax_decomposition.plot(
            r_e[mask_e],
            np.asarray(state["species_0_v_xc_r_ha"], dtype=float)[mask_e],
            ls="--",
            lw=1.5,
            label=r"$V_{\rm xc}$",
        )
        ax_decomposition.plot(
            r_e[mask_e],
            (-state["species_nuclear_charge"][0] / safe_r)[mask_e],
            ls="--",
            lw=1.5,
            label=r"$V_{\rm nuc}$",
        )
        ax_decomposition.axhline(0.0, color="0.5", ls=":", lw=0.9)
        ax_decomposition.axvline(r_ws, color="0.25", ls=":", lw=1.1, label=r"$R_{\rm WS}$")
        ax_decomposition.set(
            xlabel=r"$r$ [$a_B$]",
            ylabel=r"$V(r)$ [Ha]",
            xlim=(-0.5, 8.0),
            ylim=(-8.0, 8.0),
            title="Full-AA potential components",
        )
        ax_decomposition.legend(ncol=2)

        fig_electronic.suptitle(electronic_title)
        save_figure(
            fig_electronic,
            FIGURE_DIR / f"{symbol.lower()}_full_workflow_electronic",
            close=False,
        )


    # Bound and continuum density of states.

    fig_dos = plot_dos(state, title=electronic_title)
    save_figure(fig_dos, FIGURE_DIR / f"{symbol.lower()}_full_workflow_dos", tight=False)

    # Pseudoatom to ion structure.

    with style_context("thesis", palette="bing"):
        k = np.asarray(state["k_bohr_inv"], dtype=float)
        r = np.asarray(state["r_bohr"], dtype=float)
        k_mask = k <= 8.0
        r_mask = r <= 12.0
        fig_pipeline, (ax_q, ax_vk, ax_vr) = plt.subplots(
            1, 3, figsize=grid_figsize(1, 3), layout="constrained",
        )
        fig_ionic, (ax_g, ax_s, ax_w) = plt.subplots(
            1, 3, figsize=grid_figsize(1, 3), layout="constrained",
        )

        ax_q.plot(
            k[k_mask],
            np.asarray(state["q_k"][0])[k_mask],
        )
        ax_q.set(
            title=r"$q(k)=n_{\rm scr}(k)$",
            xlabel=r"$k$ [$a_B^{-1}$]",
            ylabel="electrons",
        )

        ax_vk.plot(k[k_mask], np.asarray(state["vij_k"][0, 0])[k_mask], label=r"$V_{ii}$")
        if "v_ei_k" in state:
            ax_vk.plot(
                k[k_mask],
                np.asarray(state["v_ei_k"][0])[k_mask],
                ls="--",
                label=r"$V_{ei}$",
            )
        ax_vk.set_yscale("symlog", linthresh=10.0)
        ax_vk.set(
            title=(
                r"$V_{ii}(k),\ V_{ei}(k)$"
                if "v_ei_k" in state
                else r"$V_{ii}(k)$"
            ),
            xlabel=r"$k$ [$a_B^{-1}$]",
            ylabel=r"Ha $a_B^3$",
        )

        ax_vr.plot(r[r_mask], np.asarray(state["vij_r"][0, 0])[r_mask], label=r"$V_{ii}$")
        if "v_ei_r" in state:
            ax_vr.plot(
                r[r_mask],
                np.asarray(state["v_ei_r"][0])[r_mask],
                ls="--",
                label=r"$V_{ei}$",
            )
        ax_vr.set_yscale("symlog", linthresh=1.0)
        ax_vr.set(
            title=r"$V_{ii}(r),\ V_{ei}(r)$" if "v_ei_r" in state else r"$V_{ii}(r)$",
            xlabel=r"$r$ [$a_B$]",
            ylabel="Ha",
            xlim=(-0.5, 12.0),
        )
        for ax in (ax_vk, ax_vr):
            ax.axhline(0.0, color="0.5", lw=0.8, ls=":")
            ax.legend()

        ax_g.plot(r[r_mask], np.asarray(state["gij_r"][0, 0])[r_mask])
        ax_g.axhline(1.0, color="0.5", lw=0.8, ls=":")
        ax_g.set(
            title=r"$g_{ii}(r)$",
            xlabel=r"$r$ [$a_B$]",
            ylabel=r"$g_{ii}(r)$",
            xlim=(-0.5, 12.0),
        )

        ax_s.plot(k[k_mask], np.asarray(state["sij_k"][0, 0])[k_mask])
        ax_s.axhline(1.0, color="0.5", lw=0.8, ls=":")
        ax_s.set(
            title=r"$S_{ii}(k)$",
            xlabel=r"$k$ [$a_B^{-1}$]",
            ylabel=r"$S_{ii}(k)$",
        )

        weight = rayleigh_weight(state["f_k"][0], state["q_k"][0], state["sij_k"][0, 0])
        ax_w.plot(k[k_mask], weight[k_mask])
        ax_w.set(
            title="Rayleigh weight",
            xlabel=r"$k$ [$a_B^{-1}$]",
            ylabel=r"$W_R(k)$",
        )

        ionic_title = (
            rf"{symbol} pseudoatom/QOZ/HNC, "
            rf"$\rho={config.rho_g_cc:g}$ g cm$^{{-3}}$, "
            rf"$T_e={config.temperature_ev:g}$ eV, "
            rf"$T_i={config.ion_temperature_ev:g}$ eV"
        )
        fig_pipeline.suptitle(ionic_title)
        fig_ionic.suptitle(ionic_title)
        save_figure(
            fig_pipeline,
            FIGURE_DIR / f"{symbol.lower()}_full_workflow_ionic_pipeline",
            close=False,
        )

        save_figure(
            fig_ionic,
            FIGURE_DIR / f"{symbol.lower()}_full_workflow_ionic_structure",
            close=False,
        )

        if export_slide_figures:
            slide_title = (
                rf"{symbol}, $\rho={config.rho_g_cc:g}$ g cm$^{{-3}}$, "
                rf"$T_e={config.temperature_ev:g}$ eV, "
                rf"$T_i={config.ion_temperature_ev:g}$ eV"
            )

            fig_density, ax_density_slide = plt.subplots(figsize=grid_figsize(1, 1))
            for density, label in density_curves:
                ax_density_slide.plot(
                    r_e[mask_e],
                    (shell * density)[mask_e],
                    label=label,
                )
            ax_density_slide.axvline(r_ws, color="0.25", ls=":", lw=1.1, label=r"$R_{\rm WS}$")
            ax_density_slide.set(
                xlabel=r"$r$ [$a_B$]",
                ylabel=r"$4\pi r^2 n(r)$ [$a_B^{-1}$]",
                xlim=(-0.5, 8.0),
                ylim=(-1.0, 15.0),
                title=electronic_title,
            )
            ax_density_slide.legend(ncol=2)
            fig_density.tight_layout()
            save_figure(
                fig_density,
                FIGURE_DIR / f"{symbol.lower()}_full_workflow_electronic_densities",
                close=True,
            )

            fig_gii, ax_gii_slide = plt.subplots(figsize=grid_figsize(1, 1))
            ax_gii_slide.plot(r[r_mask], np.asarray(state["gij_r"][0, 0])[r_mask])
            ax_gii_slide.axhline(1.0, color="0.5", lw=0.9, ls=":")
            ax_gii_slide.set(
                xlabel=r"$r$ [$a_B$]",
                ylabel=r"$g_{ii}(r)$",
                xlim=(-0.5, 12.0),
                title=slide_title + r", $g_{ii}(r)$",
            )
            fig_gii.tight_layout()
            save_figure(fig_gii, FIGURE_DIR / f"{symbol.lower()}_full_workflow_gii", close=True)

            fig_sii, ax_sii_slide = plt.subplots(figsize=grid_figsize(1, 1))
            ax_sii_slide.plot(k[k_mask], np.asarray(state["sij_k"][0, 0])[k_mask])
            ax_sii_slide.axhline(1.0, color="0.5", lw=0.9, ls=":")
            ax_sii_slide.set(
                xlabel=r"$k$ [$a_B^{-1}$]",
                ylabel=r"$S_{ii}(k)$",
                xlim=(0.0, 8.0),
                title=slide_title + r", $S_{ii}(k)$",
            )
            fig_sii.tight_layout()
            save_figure(fig_sii, FIGURE_DIR / f"{symbol.lower()}_full_workflow_sii", close=True)


def plot_bound_orbitals(state, *, title, r_max=5.0, k_max=10.0):
    """Plot the orbital arrays from this example's standard NPZ export."""
    r_wave = state["species_0_r_bound_bohr"]
    r = state["species_0_r_bohr"]
    k = state["species_0_orbital_k_bohr_inv"]
    wave = state["species_0_bound_wavefunction_r"]
    density = state["species_0_ion_orbital_density_r"]
    factors = state["species_0_ion_orbital_density_k"]
    angular = state["species_0_bound_l"]
    principal = state["species_0_bound_principal_n"]
    r_ws = float(state["species_0_r_ws_bohr"])
    total_density = density.sum(axis=0)
    wave_mask, r_mask, k_mask = r_wave <= r_max, r <= r_max, k <= k_max
    wave_shell, density_shell = 4 * np.pi * r_wave**2, 4 * np.pi * r**2
    with style_context("thesis", palette="bing"):
        fig, axes = plt.subplots(1, 3, figsize=grid_figsize(1, 3), layout="constrained")
        for i, (l, n) in enumerate(zip(angular, principal)):
            l, n = int(l), int(n)
            label = (f"{n}{ORBITAL_LETTERS[l]}"
                     if l < len(ORBITAL_LETTERS) else f"n={n}, l={l}")
            # Fix only the displayed sign of the largest radial lobe.
            profile = wave_shell * wave[i]
            if profile[np.argmax(np.abs(profile))] < 0:
                profile *= -1
            axes[0].plot(r_wave[wave_mask], profile[wave_mask], label=label)
            axes[1].plot(r[r_mask], (density_shell * density[i])[r_mask], label=label)
            axes[2].plot(k[k_mask], factors[i, k_mask], label=label)
        axes[1].plot(r[r_mask], (density_shell * total_density)[r_mask], color="black", ls="--", label="Total")
        axes[2].plot(k[k_mask], factors.sum(axis=0)[k_mask], color="black", ls="--", label="Total")
        axes[0].set(xlabel=r"$r$ [$a_B$]", xlim=(-0.25, r_max),
                    ylabel=r"$4\pi r^2 R_{nl}(r)$ [$a_B^{1/2}$]",
                    title="Unweighted wavefunctions")
        axes[1].set(xlabel=r"$r$ [$a_B$]", xlim=(-0.25, r_max),
                    ylabel=r"$4\pi r^2 n^{\rm ion}_{nl}(r)$ [$a_B^{-1}$]", title="Ion-orbital densities")
        axes[2].set(xlabel=r"$k$ [$a_B^{-1}$]", xlim=(0, k_max),
                    ylabel=r"$f_{nl}(k)=n^{\rm ion}_{nl}(k)$", title="Ion-orbital form factors")
        for ax in axes[:2]:
            ax.axvline(r_ws, color="0.6", ls="--", lw=1.0, label=r"$R_{\rm WS}$")
        for ax in axes:
            if ax.lines:
                ax.legend()
        fig.suptitle(title)
    return fig


def plot_dos(state, *, title):
    """Mark the bound energies and plot the continuum WS DOS on adjoining scales."""
    levels = state["species_0_bound_energy_ha"]
    e_cont = state["species_0_dos_cont_ws_energy_ha"]
    with style_context("thesis", palette="bing"):
        fig, (bound, cont) = plt.subplots(
            1,
            2,
            sharey=True,
            figsize=grid_figsize(1, 1, cell_width=7.8, cell_height=3.4),
            gridspec_kw={"width_ratios": (1.2, 1)},
        )
        fig.subplots_adjust(left=.14, right=.98, bottom=.26, top=.84, wspace=0)
        # Plot positive binding energies in reverse order and label them by E < 0.
        binding = -levels
        left_edge = 10 ** np.ceil(np.log10(1.1 * binding.max())) if binding.size else 1.
        right_edge = .25 * binding.min() if binding.size else .1
        bound.set_xscale("log")
        bound.set_xlim(left_edge, right_edge)
        bound.xaxis.set_major_formatter("−{x:g}")
        for energy, n, ell in zip(
            levels, state["species_0_bound_principal_n"], state["species_0_bound_l"],
            strict=True,
        ):
            n, ell = int(n), int(ell)
            label = (f"{n}{ORBITAL_LETTERS[ell]}"
                     if ell < len(ORBITAL_LETTERS) else f"n={n}, l={ell}")
            bound.axvline(-energy, color="black", lw=1.2)
            bound.annotate(label, (-energy, .55), xycoords=("data", "axes fraction"),
                           xytext=(3, 0), textcoords="offset points",
                           ha="left", va="center", rotation=90)

        cont.plot(e_cont, state["species_0_dos_cont_ws"], color="black")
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


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_al_full_workflow/thumbnail.png"
