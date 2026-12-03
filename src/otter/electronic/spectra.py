"""Bound levels and independently sampled continuum spectra of an AA state."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.signal import find_peaks

from otter._workflow_results import electronic_result_diagnostics
from otter.data.elements import element
from otter.numerics.constants import EV_TO_HA
from otter.io.results import save_full_external_data

from .continuum._peak_summary import half_height_crossings
from .continuum.scattering import continuum_density_scattering_basis, fermi_dirac
from .continuum.spectrum import _free_reference_window, compute_continuum_spectrum
from .full_external import FullExternalConfig, solve_full_only
from .ks_dft import _electron_count
from .orbitals import bound_wavefunctions


def compute_electronic_spectrum(
    aa: Mapping[str, Any],
    energy_ha: np.ndarray,
    *,
    l_max: int,
    max_energy_step_ha: float,
    radii_bohr: tuple[float, ...] | None = None,
    **continuum_options,
) -> dict:
    r"""Calculate finite-radius bound weights and positive continuum DOS.

    Parameters
    ----------
    aa : mapping
        One converged QM species result, with resolved bound states or no
        bound states, ``v_full``, ``r`` and retained orbital arrays. No SCF is run.
    energy_ha : ndarray
        Positive increasing continuum seed energies in Ha.
    l_max : int
        Highest continuum angular channel. Check angular convergence separately.
    max_energy_step_ha : float
        Maximum independent continuum sampling interval in Ha.
    radii_bohr : tuple of float
        Optional. Integration radii in Bohr, defaulting to the WS radius. Each must lie
        within both the potential grid and retained bound-wavefunction grid.
    **continuum_options
        Additional controls for
        :func:`otter.electronic.continuum.spectrum.compute_continuum_spectrum`.

    Returns
    -------
    dict
        Independent continuum fields, including ``spectrum_per_ha`` with
        axes (energy, radius), plus one-dimensional ``bound_energy_ha``,
        ``bound_l``, ``bound_labels`` and ``bound_fd``. ``bound_weights`` has
        axes (level, radius) and units states; it omits occupation factors.
        Bound delta peaks and continuum states/Ha must use separate vertical
        scales in a combined plot. Metadata retains the input SCF integration
        status and recorded matching/bound-search diagnostics, which an
        independently resolved spectrum does not repair. A saturated input
        remains a partial bound-level list; missing capacity evidence is None.

    Notes
    -----
    The continuum is the finite-radius probability integral of
    :cite:`StarrettSaumon2014`, Eq. (A3), without occupations. Bound weights are
    :math:`2(2l+1)\int_0^R |R_{nl}|^2r^2dr`, from Eq. (A2) of the same paper.
    No cutoff occupation, ionic partition or artificial line broadening is
    applied. A free-reference window must be valid on the supplied potential.
    The reference-relative phase derivative is returned separately;
    it is not added to an ideal-gas DOS. Legacy SCF DOS caches are not read.
    """
    if not aa.get("converged", False):
        raise ValueError("Electronic spectra require a converged full QM state.")
    threshold_status = aa.get("threshold_state_status")
    if threshold_status not in ("resolved", "none"):
        raise ValueError(
            "Electronic spectra require resolved bound states or no bound states.")
    radii = np.asarray((aa["r_ws"],) if radii_bohr is None else radii_bohr,
                       dtype=float)
    r = np.asarray(aa["r_bound"], dtype=float)
    wave = bound_wavefunctions(aa)
    levels = np.asarray(aa["bound_energy_ha"], dtype=float)
    ell = np.asarray(aa["bound_l_list"])
    fd = np.asarray(aa["bound_fd"], dtype=float)
    if (r.ndim != 1 or r.size < 3 or not np.all(np.isfinite(r))
            or r[0] < 0 or np.any(np.diff(r) <= 0)):
        raise ValueError("r_bound must be finite, nonnegative and increasing.")
    if (radii.ndim != 1 or radii.size == 0 or not np.all(np.isfinite(radii))
            or np.any(radii < r[0]) or np.any(radii > r[-1])):
        raise ValueError("Integration radii must lie within the bound-wave grid.")
    if (ell.shape != (levels.shape[0],) or not np.all(np.isfinite(ell))
            or np.any(ell < 0) or np.any(ell != np.floor(ell))):
        raise ValueError("bound_l_list must align with bound angular channels.")
    valid = np.isfinite(levels) & (levels < 0)
    if threshold_status == "none" and np.any(valid):
        raise ValueError("Threshold status 'none' contradicts retained bound levels.")
    if (fd.shape != levels.shape or not np.all(np.isfinite(fd[valid]))
            or np.any((fd[valid] < 0) | (fd[valid] > 1))
            or not np.all(np.isfinite(wave[valid]))):
        raise ValueError("Bound waves and FD occupations must be finite and aligned.")
    channels, radial_indices = np.nonzero(valid)
    angular = ell[channels].astype(int)
    profiles = wave[valid]**2*r*r
    weights = np.empty((len(angular), len(radii)))
    if angular.size:
        for j, radius in enumerate(radii):
            inside = (r > 0) & (r < radius)
            endpoint = [np.interp(radius, r, row) for row in profiles]
            weights[:, j] = 2*(2*angular+1)*simpson(
                np.column_stack((np.zeros(len(angular)),
                                 profiles[:, inside], endpoint)),
                x=np.r_[0., r[inside], radius], axis=1)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise RuntimeError("Bound weights are unresolved; check the radial grid.")
    symbols = "spdfghiklmnoqrtuvwxyz"
    labels = [f"{n+l+1}{symbols[l]}" if l < len(symbols) else f"n={n+l+1},l={l}"
              for n, l in zip(radial_indices, angular)]
    result = compute_continuum_spectrum(
        aa["v_full"], aa["r"], energy_ha, l_max=l_max,
        max_energy_step_ha=max_energy_step_ha, radii_bohr=tuple(radii),
        **continuum_options)
    result.update(bound_energy_ha=levels[valid].copy(), bound_l=angular,
                  bound_labels=np.asarray(labels, dtype=str),
                  bound_fd=fd[valid].copy(), bound_weights=weights)
    result["meta"]["input_scf"] = {
        **electronic_result_diagnostics(aa),
        "full_converged": bool(aa["converged"]),
        "threshold_state_status": aa["threshold_state_status"],
        "continuum_refinement": deepcopy(
            aa.get("continuum_refinement_diagnostics", {})),
        "certified_by_spectral_postprocessing": False,
    }
    result["meta"]["legacy_scf_phase_cache"] = "not_used"
    result["meta"]["bound_weight_definition"] = "2(2l+1) integral_0^R |R_nl|^2 r^2 dr"
    return result


def spectrum_peak(energy_ha, dos):
    """Measure the tallest sampled DOS peak in a window.

    Parameters
    ----------
    energy_ha, dos : array_like
        Increasing energies (Ha) and nonnegative DOS (states/Ha), both 1-D.

    Returns
    -------
    tuple
        Peak index and the lower and upper half-height energies in Ha.
        The FWHM is their difference. Half height is relative to zero.

    Raises
    ------
    ValueError
        Invalid samples, missing half-height crossings or overlapping peaks.
    """
    e, d = np.asarray(energy_ha, dtype=float), np.asarray(dos, dtype=float)
    if (e.ndim != 1 or len(e) < 3 or d.shape != e.shape
            or not np.all(np.isfinite(e)) or not np.all(np.isfinite(d))
            or np.any(np.diff(e) <= 0) or np.any(d < 0) or np.max(d) <= 0):
        raise ValueError(
            "Expected increasing energies and finite, positive peak height."
        )
    peak = int(np.argmax(d))
    bounds = half_height_crossings(e, d, peak, find_peaks(d)[0])
    if bounds is None:
        raise ValueError("The window must contain both crossings of an isolated peak.")
    return peak, *bounds


def continuum_dos_in_sphere(v_eff, r, energy_ha, radius_bohr, *, l_pad=8):
    """Calculate the continuum DOS in a sphere for a fixed potential, before occupation weighting.

    Parameters
    ----------
    v_eff, r : array_like
        Potential (Ha) and increasing positive square-root radial grid (Bohr).
    energy_ha : array_like
        Positive, increasing energies in Ha, on axis 0.
    radius_bohr : float
        Integration radius within the supplied grid.
    l_pad : int
        Extra partial waves beyond ceil(k R_box). The analytic free remainder
        completes the angular sum.

    Returns
    -------
    ndarray
        States/Ha at each input energy, including spin and magnetic degeneracy.
        Uses the same spherical density integral as the SCF.

    Raises
    ------
    ValueError
        Invalid mesh, padding or radius, or no valid free-reference matching window.
    """
    e = np.asarray(energy_ha, dtype=float)
    r = np.asarray(r, dtype=float)
    if (r.ndim != 1 or len(r) < 3 or not np.all(np.isfinite(r)) or r[0] <= 0
            or np.any(np.diff(r) <= 0) or not 0 < radius_bohr <= r[-1]
            or np.shape(v_eff) != r.shape or not np.all(np.isfinite(v_eff))):
        raise ValueError("The potential and grid must cover the requested sphere.")
    steps = np.diff(np.sqrt(r))
    if not np.allclose(steps, steps[0], rtol=1e-9, atol=1e-14):
        raise ValueError("Continuum DOS requires a square-root radial grid.")
    if (e.ndim != 1 or not e.size or not np.all(np.isfinite(e)) or e[0] <= 0
            or np.any(np.diff(e) <= 0)):
        raise ValueError("Continuum energies must be positive and increasing.")
    if isinstance(l_pad, bool) or not isinstance(l_pad, (int, np.integer)) or l_pad < 0:
        raise ValueError("l_pad must be a nonnegative integer.")
    l_max = int(np.ceil(np.sqrt(2 * e[-1]) * r[-1])) + l_pad
    window = _free_reference_window(r, np.asarray(v_eff))
    basis = continuum_density_scattering_basis(
        v_eff, r, e, l_max, l_cap_strategy="rmax", l_pad=l_pad, free_completion=True,
        match_kr_min=None, match_asymptotic="free", match_allow_shift=False,
        match_slice=window, match_v_tol=None, match_fallback="raise",
    )
    return np.array([_electron_count(r, row, radius_bohr) for row in basis])


def compute_resonance_window(aa, window_ha, *, l, l_max, temperature_ha,
                             max_energy_step_ha, phase_tol_rad=5e-4, spectrum_tol=5e-4):
    """Resolve an isolated partial-wave peak and its occupied WS electron count.

    Parameters
    ----------
    aa : mapping
        Full state containing r (Bohr), v_full (Ha), r_ws (Bohr) and mu (Ha).
    window_ha : tuple of float
        Positive lower and upper energy limits enclosing a peak.
    l, l_max : int
        Partial wave to measure and highest channel used in phase sampling.
    temperature_ha : float
        Positive electron temperature in Ha.
    max_energy_step_ha, phase_tol_rad, spectrum_tol : float
        Energy spacing (Ha), phase curvature (rad) and relative DOS curvature
        controls passed to compute_continuum_spectrum.

    Returns
    -------
    dict
        Spectrum from compute_continuum_spectrum, selected partial DOS
        (states/Ha on the energy axis), peak and half-height energies (Ha),
        FWHM (Ha), cumulative occupied electrons on that axis, and the
        integrated electrons in the window. three_point_electrons uses only
        the endpoints and midpoint of the same occupied spectrum.

    Raises
    ------
    ValueError
        Invalid channel, energy window or temperature, or unresolved peak.
    """
    if not isinstance(l, (int, np.integer)) or not 0 <= l <= l_max:
        raise ValueError("The selected channel must be in [0, l_max].")
    if not np.isfinite(temperature_ha) or temperature_ha <= 0:
        raise ValueError("The electron temperature must be finite and positive.")
    lo, hi = window_ha
    seeds = np.linspace(lo, hi, 3)
    spectrum = compute_continuum_spectrum(
        aa["v_full"], aa["r"], seeds, l_max=l_max, radii_bohr=(aa["r_ws"],),
        max_energy_step_ha=max_energy_step_ha, phase_tol_rad=phase_tol_rad,
        spectrum_tol=spectrum_tol,
    )
    e = spectrum["energy_ha"]
    partial = spectrum["partial_spectrum_per_ha"][:, 0, l]
    peak, left, right = spectrum_peak(e, partial)
    occupied = fermi_dirac(e, aa["mu"], temperature_ha) * partial
    return dict(l=int(l), r_ws_bohr=float(aa["r_ws"]), mu_ha=float(aa["mu"]),
                temperature_ha=float(temperature_ha), spectrum=spectrum,
                partial_dos=partial, peak_ha=e[peak],
                half_height_ha=(left, right), fwhm_ha=right-left,
                cumulative_electrons=cumulative_simpson(occupied, x=e, initial=0.),
                electrons=simpson(occupied, x=e),
                three_point_electrons=simpson(occupied[np.searchsorted(e, seeds)],
                                              x=seeds))


def solve_resonance_spectrum(config: FullExternalConfig) -> dict:
    """Calculate the full quantum state, WS continuum DOS and resolved resonances.

    Parameters
    ----------
    config : FullExternalConfig
        Element, electron temperature (eV), mass density (g/cm³) and optional
        SCF settings. Set save_data=True to save the full state and its DOS
        together under ``save_output_dir/dos/``.

    Returns
    -------
    dict
        ``state`` holds the converged electronic result. ``energy_ha`` and
        ``dos_per_ha`` give the continuum DOS per atom before occupation weighting over the SCF
        energy range. ``resonances`` lists the measured windows in energy order,
        each with its angular momentum ``l``, radial turning points
        ``turning_points_bohr`` at its measured peak energy and the fields from
        ``compute_resonance_window``. An empty list means no peak was measured.
        ``state["full_resonance_undersampled_l"]`` lists trapping channels
        with too few samples for a search when the pocket detector ran.
        With saving enabled, ``saved_paths["data_npz"]`` gives the archive path.

    Raises
    ------
    ValueError
        The configuration does not specify a quantum calculation.
    RuntimeError
        The SCF, peak search or width measurement is unresolved.
    """
    if config.electronic_model != "qm":
        raise ValueError("Resonance spectra require the quantum electronic model.")
    # Save the SCF state and its independently sampled DOS in one atomic write.
    state = solve_full_only(
        replace(config, save_data=False) if config.save_data else config
    )
    if (not state["stage2_converged"]
            or state["threshold_state_status"] not in ("resolved", "none")):
        raise RuntimeError("The full SCF must converge with a resolved threshold.")
    peaks = state.get("full_resonance_peaks")
    if peaks is None:
        raise RuntimeError("The full SCF did not return resonance-search results.")
    for peak in peaks:
        if peak["peak_ha"] is None or not peak["fwhm_ha"]:
            raise RuntimeError(f"Unresolved resonance in channel l={peak['l']}.")

    lo = state.get("meta", {}).get("cont_e_min", config.cont_e_min)
    hi = state["stage2_cont_e_max_final"]
    peaks = sorted(peaks, key=lambda peak: peak["peak_ha"])
    meshes = [np.linspace(lo, hi, 181)]
    windows = []
    for i, peak in enumerate(peaks):
        ell, center, width = peak["l"], peak["peak_ha"], peak["fwhm_ha"]
        # Split neighbouring peaks of the same partial DOS at their midpoint.
        lower = max([lo, center - 4 * width] +
                    [(p["peak_ha"] + center) / 2 for p in peaks[:i] if p["l"] == ell])
        upper = min([hi, center + 6 * width] +
                    [(p["peak_ha"] + center) / 2 for p in peaks[i+1:] if p["l"] == ell])
        window = compute_resonance_window(
            state, (lower, upper), l=ell, l_max=max(5, ell),
            temperature_ha=config.temperature_ev * EV_TO_HA,
            max_energy_step_ha=width / 24,
        )
        # Interpolate U_l(r) = E_peak between radial samples.
        r = state["r"]
        delta = state["v_full"] + ell * (ell + 1) / (2 * r**2) - window["peak_ha"]
        i = np.flatnonzero((delta[1:] < 0) != (delta[:-1] < 0))
        window["turning_points_bohr"] = np.unique(
            r[i] - delta[i] * (r[i+1] - r[i]) / (delta[i+1] - delta[i])
        )
        window["l"] = ell
        windows.append(window)
        meshes.extend((np.linspace(lower, upper, 151), [window["peak_ha"]],
                       window["half_height_ha"]))
    near_zero_end = min((w["spectrum"]["energy_ha"][0] for w in windows), default=hi)
    energies = np.unique(np.concatenate([*meshes, np.geomspace(lo, near_zero_end, 45)]))
    total = continuum_dos_in_sphere(
        state["v_full"], state["r"], energies, state["r_ws"]
    )
    species = element(config.element)
    result = dict(state=state, energy_ha=energies, dos_per_ha=total, resonances=windows,
                  element=species.symbol, temperature_ev=config.temperature_ev,
                  rho_g_cc=config.rho_g_cc)
    if config.save_data:
        paths = save_full_external_data(
            output_dir=config.save_output_dir,
            element_symbol=species.symbol,
            z=species.z,
            temperature_ev=config.temperature_ev,
            rho_g_cc=config.rho_g_cc,
            suffix=config.save_suffix,
            result=state,
            metadata=state["meta"],
            resonance_spectrum=result,
        )
        state["saved_paths"] = result["saved_paths"] = paths
    return result
