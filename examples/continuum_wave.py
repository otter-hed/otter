"""Compare a radial scattering wave at resonance and four peak widths above it."""

import numpy as np

from otter.electronic import FullExternalConfig, solve_full_only
from otter.electronic.continuum.spectrum import compute_continuum_spectrum

# =============================================================================
# User input
# =============================================================================
ELEMENT = "C"
RHO_G_CC = 1.0
TE_EV = 1.0
L = 1  # p channel
over_write = {}
# =============================================================================


def main():
    config = FullExternalConfig(
        element=ELEMENT, rho_g_cc=RHO_G_CC, temperature_ev=TE_EV, **over_write
    )
    aa = solve_full_only(config)
    if not aa["stage2_converged"]:
        raise RuntimeError(f"The full {ELEMENT} SCF did not converge.")
    peaks = [
        peak for peak in aa["full_resonance_peaks"]
        if peak["l"] == L
        and peak["fwhm_ha"] is not None
        and peak["peak_ha"] is not None
    ]
    if len(peaks) != 1:
        raise RuntimeError(f"Expected one resolved peak in l={L}, found {len(peaks)}.")
    energy, width = peaks[0]["peak_ha"], peaks[0]["fwhm_ha"]
    seeds = np.array([energy, energy + 4 * width])
    spectrum = compute_continuum_spectrum(
        aa["v_full"], aa["r"], seeds, radii_bohr=(aa["r_ws"],),
        max_energy_step_ha=width / 4, l_max=L, wave_l=L,
    )
    for label, e, wave in zip(
        ("At resonance", "Four FWHM above"),
        spectrum["wave_energy_ha"], spectrum["wave_u"],
        strict=True,
    ):
        peak_r = aa["r"][np.argmax(np.abs(wave))]
        print(f"{label}  E = {e:.8f} Ha, maximum |u| at r = {peak_r:.4f} Bohr")


if __name__ == "__main__":
    main()
