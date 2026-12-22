"""Counting electrons in the narrow carbon p resonance"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, roots_legendre

from otter.electronic import FullExternalConfig, solve_full_only
from otter.electronic.continuum.spectrum import compute_continuum_spectrum
from otter.electronic.spectra import compute_resonance_window, spectrum_peak
from otter.io import save_resonance_window
from otter.numerics.constants import EV_TO_HA
from otter.plotting import PALETTES, grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "C"
RHO_G_CC = 1.0
TE_EV = 1.0
WINDOW = (0.0001, 0.0020)
over_write = {}
# =============================================================================


def main(**overrides):
    overrides = over_write | overrides
    config = FullExternalConfig(
        element=ELEMENT, rho_g_cc=RHO_G_CC, temperature_ev=TE_EV, **overrides
    )
    data, record = check_peak(config, WINDOW)
    print(f"Peak {data['peak_ha']:.8f} Ha, FWHM {data['fwhm_ha']:.3e} Ha")
    print(
        f"WS p electrons in {WINDOW} Ha: {data['electrons']:.6f} on the refined grid, "
        f"{data['three_point_electrons']:.6f} using three samples."
    )
    print(f"Independent momentum integral: {record['electrons_gauss_k']:.8f} electrons")
    output = Path.cwd() / "benchmarks/outputs/carbon_resonance_dos"
    save_resonance_window(output / "resonance.npz", data)
    with style_context("thesis", palette="bing"):
        fig = plot(data)
        save_figure(fig, output / "resonance")
    plt.show()


def plot(data):
    energy = data["spectrum"]["energy_ha"]
    center = data["peak_ha"]
    width = data["fwhm_ha"]
    gray, blue, orange = PALETTES["bing"][:3]
    fig, ax = plt.subplots(figsize=grid_figsize(1, 1), layout="constrained")
    ax.plot(energy, data["cumulative_electrons"], color=blue, label="Integrated p-electron count")
    ax.plot(
        energy[-1],
        data["three_point_electrons"],
        "o",
        mfc="white",
        mec=orange,
        ms=7,
        label="Three-point Simpson integral",
    )
    ax.axvline(center, color=gray, ls=":", lw=1, label="p DOS maximum")
    ax.text(.97, .55, f"FWHM = {width:.2e} Ha", transform=ax.transAxes,
            ha="right", fontsize=10)
    ax.set(
        xlabel="Energy (Ha)",
        ylabel="Cumulative WS p electrons",
        title=(
            rf"Occupied p resonance  ·  {ELEMENT}, {TE_EV:g} eV, "
            rf"{RHO_G_CC:g} g cm$^{{-3}}$"
        ),
    )
    ax.ticklabel_format(style="sci", axis="x", scilimits=(-3, -3), useMathText=True)
    ax.legend(loc="upper left", fontsize=9)
    return fig


def check_peak(config, window):
    """Compare energy and momentum quadrature on the same converged full potential."""
    state = solve_full_only(config)
    if not state["stage2_converged"] or state["threshold_state_status"] != "resolved":
        raise RuntimeError("The benchmark requires a converged, resolved full state.")
    data = compute_resonance_window(
        state, window, l=1, l_max=3, temperature_ha=config.temperature_ev * EV_TO_HA,
        max_energy_step_ha=1e-5,
    )
    # Fixed Gauss nodes in k, with the Jacobian dE = k dk. This grid is
    # independent of the DOS maximum and of the adaptive energy panels.
    edges = np.linspace(*np.sqrt(2*np.array(window)), 65)
    half = np.diff(edges) / 2
    x, w = roots_legendre(8)
    k = (edges[:-1, None] + half[:, None] * (1 + x)).ravel()
    energy = k*k/2
    weights = (half[:, None] * w).ravel() * k
    seeds = np.r_[window[0], energy, window[1]]
    spectrum = compute_continuum_spectrum(
        state["v_full"], state["r"], seeds, l_max=4, radii_bohr=(state["r_ws"],),
        max_energy_step_ha=5e-6, phase_tol_rad=5e-4, spectrum_tol=5e-4,
    )
    e = spectrum["energy_ha"]
    partial = spectrum["partial_spectrum_per_ha"][:,0,1]
    indices = np.searchsorted(e, energy)
    np.testing.assert_array_equal(e[indices], energy)
    occ = expit((state["mu"]-energy)/(config.temperature_ev*EV_TO_HA))
    reference = weights @ (occ * partial[indices])
    resolved = data["electrons"]
    peak, left, right = spectrum_peak(e, partial)
    center = data["peak_ha"]
    width = data["fwhm_ha"]
    # Two independent meshes must agree to 1% of the width, and to 1e-5
    # electrons over the window where the coarse rule loses over one electron.
    np.testing.assert_allclose([center, width], [e[peak], right-left],
                               rtol=0., atol=.01*width)
    np.testing.assert_allclose(resolved, reference, rtol=0., atol=1e-5)
    if not resolved-data["three_point_electrons"] > 1.:
        raise AssertionError("The three-point control no longer misses one electron.")
    record = dict(
        window_ha=window,
        channel_l=1,
        ws_bohr=state["r_ws"],
        peak_ha=center,
        fwhm_ha=width,
        electrons_simpson=resolved,
        electrons_gauss_k=reference,
        electrons_sparse=data["three_point_electrons"],
    )
    return data, record


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_carbon_resonance_dos/thumbnail.png"
