"""Plot final KS wavefunctions, ion-orbital densities, and their form factors.

From a source checkout: poetry run python examples/bound_orbitals.py

For a positive-energy radial wave in the same energy normalization used
for continuum DOS, see examples/continuum_wave.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import otter
from otter.plotting import grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "Al"
RHO_G_CC = 8.1
TE_EV = 1.0
TI_EV = TE_EV
over_write = {}

MULTIPLY_WAVEFUNCTION_BY_FD = False
SAVE_FIGURES = False
# =============================================================================


def main():
    plasma = otter.Plasma(
        formula=ELEMENT,
        rho_g_cc=RHO_G_CC,
        Te_ev=TE_EV,
        Ti_ev=TI_EV,
        **over_write,
    )
    result = plasma.solve()
    aa = result["electronic"]["species"][0]["result"]
    fig = plot_orbitals(aa, result["ion"], multiply_fd=MULTIPLY_WAVEFUNCTION_BY_FD)
    if SAVE_FIGURES:
        save_figure(fig, Path("outputs/bound_orbitals"))
    plt.show()


def plot_orbitals(aa, ion, *, multiply_fd=False, r_max=5.0, k_max=10.0):
    """Display raw wavefunctions and ionic density/form-factor components."""
    energies = np.asarray(aa["bound_energy_ha"])
    valid = np.isfinite(energies) & (energies < aa["bound_energy_cut_ha"])
    li, ni = np.nonzero(valid)
    angular = np.asarray(aa["bound_l_list"], dtype=int)[li]
    principal = ni + angular + 1
    r_wave, r, k = np.asarray(aa["r_bound"]), np.asarray(aa["r"]), np.asarray(ion["k"])
    wave = otter.bound_wavefunctions(aa, multiply_fd=multiply_fd)[valid]
    density = np.asarray(aa["ion_orbital_density_r"])[valid]
    factors = otter.ion_orbital_form_factors(aa, r=ion["r"], k=ion["k"])[valid]
    total_density, r_ws = np.asarray(aa["n_ion"]), float(aa["r_ws"])
    wave_mask, r_mask, k_mask = r_wave <= r_max, r <= r_max, k <= k_max
    wave_shell, density_shell = 4 * np.pi * r_wave**2, 4 * np.pi * r**2
    shell_letters = "spdfghiklm"
    with style_context("thesis", palette="bing"):
        fig, axes = plt.subplots(1, 3, figsize=grid_figsize(1, 3), layout="constrained")
        for i, (ell, n) in enumerate(zip(angular, principal, strict=True)):
            label = (f"{n}{shell_letters[ell]}" if ell < len(shell_letters)
                     else f"n={n}, l={ell}")
            # Fix only the displayed sign of the largest radial lobe.
            profile = wave_shell * wave[i]
            if profile[np.argmax(np.abs(profile))] < 0:
                profile *= -1
            axes[0].plot(r_wave[wave_mask], profile[wave_mask], label=label)
            axes[1].plot(r[r_mask], (density_shell * density[i])[r_mask], label=label)
            axes[2].plot(k[k_mask], factors[i, k_mask], label=label)
        total_style = dict(color="black", ls="--", label="Total")
        axes[1].plot(r[r_mask], (density_shell * total_density)[r_mask], **total_style)
        axes[2].plot(k[k_mask], factors.sum(axis=0)[k_mask], **total_style)
        amplitude = r"f_{\rm FD}R_{nl}(r)" if multiply_fd else r"R_{nl}(r)"
        axes[0].set(xlabel=r"$r$ [$a_B$]", xlim=(-0.25, r_max),
                    ylabel=rf"$4\pi r^2 {amplitude}$" + r" [$a_B^{1/2}$]",
                    title=("FD-weighted wavefunctions" if multiply_fd
                           else "Unweighted wavefunctions"))
        axes[1].set(xlabel=r"$r$ [$a_B$]", xlim=(-0.25, r_max),
                    ylabel=r"$4\pi r^2 n^{\rm ion}_{nl}(r)$ [$a_B^{-1}$]",
                    title="Ion-orbital densities")
        axes[2].set(xlabel=r"$k$ [$a_B^{-1}$]", xlim=(0, k_max),
                    ylabel=r"$f_{nl}(k)=n^{\rm ion}_{nl}(k)$",
                    title="Ion-orbital form factors")
        for ax in axes[:2]:
            ax.axvline(r_ws, color="0.6", ls="--", lw=1.0, label=r"$R_{\rm WS}$")
        for ax in axes:
            if ax.lines:
                ax.legend()
    return fig


if __name__ == "__main__":
    main()
