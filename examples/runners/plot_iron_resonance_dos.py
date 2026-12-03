"""The iron l = 2 resonance and the continuum DOS"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from otter.electronic import FullExternalConfig, solve_resonance_spectrum
from otter.plotting import PALETTES, grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "Fe"
RHO_G_CC = 8.0
TE_EV = 1.0
over_write = {}
# =============================================================================


def main(**overrides):
    # Calculation
    overrides = over_write | overrides
    output = Path("benchmarks/outputs/iron_resonance_dos")
    config = FullExternalConfig(
        element=ELEMENT, rho_g_cc=RHO_G_CC, temperature_ev=TE_EV,
        **({"save_data": True, "save_output_dir": output} | overrides),
    )
    result = solve_resonance_spectrum(config)

    # Visualization
    state = result["state"]
    r, v, ws = state["r"], state["v_full"], state["r_ws"]
    energy, dos = result["energy_ha"], result["dos_per_ha"]
    # For a state with several resonances, zoom in on the lowest-energy one.
    peak = next(iter(result["resonances"]), None)
    title = rf"{ELEMENT}, {TE_EV:g} eV, {RHO_G_CC:g} g cm$^{{-3}}$"

    with style_context("thesis", palette="bing"):
        gray, blue, orange, *rest = PALETTES["bing"]
        colors = [gray, orange, blue, *rest]

        # Partial-wave potentials
        fig, ax = plt.subplots(figsize=grid_figsize(1, 1), layout="constrained")
        ax.plot(r, v, color=gray, lw=1.8, label=r"$V_{\rm eff}$")
        ax.axhline(0., color=gray, ls="--", lw=.9)
        xmax, depth = 1.8 * ws, 4 / ws**2
        selected_l = peak["l"] if peak else 1
        well = None
        if peak:
            er = peak["peak_ha"]
            turns = peak["turning_points_bohr"]
            if turns.size == 3 and v[0] + selected_l*(selected_l+1)/(2*r[0]**2) > er:
                inner = (turns[0] <= r) & (r <= turns[1])
                u = v[inner] + selected_l * (selected_l + 1) / (2*r[inner]**2)
                depth = max(depth, er - np.min(u))
                xmax = max(xmax, 1.25 * turns[2])
                well = turns[:2]
            depth = max(depth, 1.2 * er)
        l_max = max(5, selected_l)
        for ell in range(1, l_max + 1):
            centrifugal = ell * (ell + 1) / (2 * r**2)
            total = v + centrifugal
            color = colors[ell % len(colors)]
            ax.plot(r, total, color=color, lw=1.9 if ell == selected_l else 1.5,
                    label=r"Total potential $U_l$" if ell == selected_l else None)
            ax.plot(r, centrifugal, "--", color=color, lw=.9,
                    label=(r"Centrifugal $l(l+1)/(2r^2)$"
                           if ell == selected_l else None))
            start = ws * (.38 + .36 * (ell-1) / (l_max-1))
            visible = np.flatnonzero((r >= start) & (r < .94*xmax)
                                     & (np.abs(total) < .85*depth))
            if visible.size:
                i = visible[0]
                ax.annotate(rf"$l={ell}$", (r[i], total[i]), xytext=(3, 4),
                            textcoords="offset points", fontsize=9, color=color,
                            bbox=dict(facecolor="white", edgecolor="none",
                                      alpha=.88, pad=.4))
        if well is not None:
            ax.plot(well, [er, er], color="#C0392B", lw=1.8, zorder=3,
                    solid_capstyle="butt", label="resonance energy")
        ax.axvline(ws, color=gray, ls=":", lw=.9)
        ax.text(ws + .015*xmax, .045, r"$R_{\rm WS}$",
                transform=ax.get_xaxis_transform(), fontsize=9)
        ax.set(xlim=(-.2, xmax), ylim=(-1.1*depth, 1.05*depth),
               xlabel=r"Radius $r$ ($a_0$)", ylabel="Energy (Ha)",
               title=f"Partial-wave potentials  ·  {title}")
        ax.legend(loc="lower right", fontsize=9)
        save_figure(fig, output / "potential")

        # Continuum DOS, with a close-up of the selected resonance
        fig, ax = plt.subplots(figsize=grid_figsize(1, 1), layout="constrained")
        ax.plot(energy, dos, color=blue)
        ax.set(xlim=(0., energy[-1]), ylim=(0., 1.13*max(dos)), xlabel="Energy (Ha)",
               ylabel="DOS (states/Ha per atom)",
               title=f"Continuum density of states  ·  {title}")
        if peak:
            local = peak["spectrum"]
            e = local["energy_ha"]
            width = peak["fwhm_ha"]
            zoom = ax.inset_axes([.43, .47, .54, .39])
            zoom.plot(energy, dos, color=blue, label="Total")
            zoom.plot(e, peak["partial_dos"], "--", color=orange,
                      label=rf"$l={selected_l}$")
            mantissa, exponent = f"{width:.2e}".split("e")
            zoom.set(xlim=(max(e[0], er-2*width), min(e[-1], er+3*width)),
                     ylim=(0, 1.12*max(dos[np.abs(energy-er) < width])))
            zoom.set_title(rf"FWHM = ${mantissa}\times10^{{{int(exponent)}}}$ Ha",
                           fontsize=9)
            zoom.set_xlabel("Energy (Ha)", fontsize=8)
            zoom.set_ylabel("states/Ha", fontsize=8)
            zoom.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
            zoom.tick_params(labelsize=8)
            zoom.legend(loc="upper right", fontsize=7)
        save_figure(fig, output / "dos")

        # Scattering phases and energy derivatives across the resonance
        if peak:
            fig, (phase, slope) = plt.subplots(
                2, 1, sharex=True, layout="constrained",
                figsize=grid_figsize(2, 1, cell_height=2.25),
            )
            for ell in range(local["phase_shift_rad"].shape[1]):
                color = colors[ell % len(colors)]
                lw = 2.0 if ell == selected_l else 1.15
                phase.plot(e, local["phase_shift_rad"][:, ell], color=color, lw=lw,
                           label=rf"$l={ell}$")
                slope.plot(e, local["phase_derivative_rad_per_ha"][:, ell],
                           color=color, lw=lw)
            for axis in (phase, slope):
                axis.axvline(er, color=gray, ls=":", lw=.9)
            slope.text(er + min(.008, .02*(e[-1]-e[0])), .90, r"$E_{\rm res}$",
                       transform=slope.get_xaxis_transform(), fontsize=9)
            phase.legend(ncol=3, fontsize=9, loc="center right")
            phase.set(ylabel=r"$\delta_l$ (rad)",
                      title=f"Partial-wave scattering phases  ·  {title}")
            slope.set(xlabel="Energy (Ha)", ylabel=r"$d\delta_l/dE$ (rad/Ha)",
                      xlim=(e[0], e[-1]))
            save_figure(fig, output / "phase")
    plt.show()


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_iron_resonance_dos/thumbnail.png"
