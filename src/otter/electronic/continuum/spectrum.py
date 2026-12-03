"""Continuum spectra on a fixed potential, independent of SCF quadrature.

The radial spectrum follows Starrett and Saumon (2014), Eq. (A3), without
occupation factors. The free-reference spectral shift follows the
Friedel relation; it is not a finite-volume density of states.
"""

from collections.abc import Callable

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator

from . import scattering as sc


def _free_reference_window(r, potential, fraction=0.2, tolerance=1e-4):
    """Select one potential-valid outer window shared by all energies and channels."""
    window, selection = sc._select_match_window(
        r, potential, 1.0, 0, None, fraction, None, None, "r", None, tolerance, 12,
    )
    if selection["fallback"]:
        raise ValueError("No free-reference matching window satisfies match_v_tol.")
    return window


def _validate_sampling(energy_ha, max_energy_step_ha, phase_tol_rad, max_nodes):
    """Check sampling controls before any boundary or radial propagation."""
    energy = np.asarray(energy_ha, dtype=float)
    if (
        energy.ndim != 1 or energy.size < 2
        or not np.all(np.isfinite(energy))
        or energy[0] <= 0 or np.any(np.diff(energy) <= 0)
    ):
        raise ValueError("energy_ha must be finite, positive and strictly increasing.")
    if not np.isfinite(max_energy_step_ha) or max_energy_step_ha <= 0:
        raise ValueError("max_energy_step_ha must be finite and positive.")
    if not np.isfinite(phase_tol_rad) or not 0 < phase_tol_rad < np.pi / 4:
        raise ValueError("phase_tol_rad must lie between zero and pi/4.")
    if isinstance(max_nodes, bool) or int(max_nodes) != max_nodes or max_nodes < 3:
        raise ValueError("max_nodes must be an integer of at least three.")
    if energy.size > max_nodes:
        raise RuntimeError("Phase seed grid exceeds max_nodes; spectrum unresolved.")
    return energy


def _refine_phase_grid(
    evaluate: Callable[[float], np.ndarray],
    energy_ha: np.ndarray,
    *,
    max_energy_step_ha: float,
    phase_tol_rad: float,
    max_nodes: int,
    evaluate_spectrum: Callable[[float], np.ndarray] | None = None,
    spectrum_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve modulo-pi phases to an explicit energy-spacing limit.

    Midpoint curvature and phase increments control local refinement. The
    mandatory spacing limit is necessary: phase samples alone cannot exclude
    a narrow resonance entirely between nodes. This is a numerical sampling
    rule, not a resonance classifier. An optional positive finite-radius
    spectrum check also bounds its midpoint curvature relative to each
    radius's sampled scale, reusing the same propagated waves.
    """
    energy = _validate_sampling(
        energy_ha, max_energy_step_ha, phase_tol_rad, max_nodes)
    if evaluate_spectrum is not None and (
        spectrum_tol is None or not np.isfinite(spectrum_tol)
        or not 0 < spectrum_tol < 1
    ):
        raise ValueError("spectrum_tol must lie between zero and one.")
    cache = {}
    shape = None

    def sample(e):
        nonlocal shape
        if e not in cache:
            if len(cache) >= max_nodes:
                raise RuntimeError(
                    f"Continuum sampling exhausted max_nodes={max_nodes}; "
                    "the spectrum is unresolved."
                )
            value = np.asarray(evaluate(e), dtype=float)
            if value.ndim != 1 or value.size == 0 or not np.all(np.isfinite(value)):
                raise ValueError(f"Invalid phase channels at E={e:.12g} Ha.")
            if shape is not None and value.shape != shape:
                raise ValueError(
                    "All energies must contain the same evaluated channels.")
            shape = value.shape
            cache[e] = value.copy()
        return cache[e]

    pending = list(zip(energy[:-1], energy[1:]))
    while pending:
        left, right = pending.pop()
        middle = left + (right - left) / 2
        if not left < middle < right:
            raise RuntimeError("Phase refinement reached floating-point resolution.")
        dl, dm, dr = sample(float(left)), sample(float(middle)), sample(float(right))
        first = 0.5 * np.angle(np.exp(2j * (dm - dl)))
        second = 0.5 * np.angle(np.exp(2j * (dr - dm)))
        spectrum_unresolved = False
        if evaluate_spectrum is not None:
            values = np.asarray([evaluate_spectrum(float(e))
                                 for e in (left, middle, right)])
            if (values.ndim != 2 or values.shape[1] == 0
                    or not np.all(np.isfinite(values)) or np.any(values < 0)):
                raise ValueError(
                    "Finite-radius spectra must be finite and nonnegative.")
            # A smooth phase can accompany a curved threshold DOS. Check
            # each requested radius separately, reusing the computed waves.
            spectrum_unresolved = np.any(
                abs(values[1]-(values[0]+values[2])/2)
                > spectrum_tol*np.max(values, axis=0))
        if (
            right - left > max_energy_step_ha
            or np.max(np.abs(np.r_[first, second])) > np.pi / 8
            or np.max(np.abs(second - first)) / 2 > phase_tol_rad
            or spectrum_unresolved
        ):
            pending.extend(((left, middle), (middle, right)))
    energies = np.array(sorted(cache))
    phases = sc.unwrap_scattering_phases(np.array([cache[e] for e in energies]))
    return energies, phases


def compute_continuum_spectrum(
    v_eff: np.ndarray,
    r: np.ndarray,
    energy_ha: np.ndarray,
    *,
    l_max: int,
    max_energy_step_ha: float,
    radii_bohr: tuple[float, ...] = (),
    phase_tol_rad: float = 1e-4,
    max_nodes: int = 16385,
    match_fraction: float = 0.2,
    match_v_tol: float = 1e-4,
    match_fit_tol: float = 1e-4,
    spectrum_tol: float | None = 1e-3,
    wave_l: int | None = None,
) -> dict:
    """Calculate free-reference phases and finite-radius continuum spectra.

    Parameters
    ----------
    v_eff, r : ndarray
        Fixed potential in Ha and positive square-root radial grid in Bohr.
        The potential must approach zero in the selected outer window.
    energy_ha : ndarray
        Strictly increasing positive seed energies in Ha.
    l_max : int
        All channels from zero through this angular momentum are evaluated
        at every energy. Angular convergence is a separate check.
    max_energy_step_ha : float
        Required maximum sampling interval in Ha. Repeat with a smaller
        value to check unresolved narrow features.
    radii_bohr : tuple of float
        Optional. Integration radii within the supplied grid, including radii beyond
        the WS sphere. No B3 spectral tail is constructed.
    phase_tol_rad : float
        Optional. Midpoint phase-curvature tolerance in radians.
    max_nodes : int
        Optional. Maximum energy evaluations; exhaustion raises RuntimeError.
    match_fraction, match_v_tol : float
        Optional. Outer fraction of the radial domain and maximum absolute potential
        in the fitting window. These do not certify tail convergence.
    match_fit_tol : float
        Optional. Maximum relative L2 residual of the free-reference fit. An unmet
        tolerance raises RuntimeError; no fallback changes the reference.
    spectrum_tol : float or None
        Optional. Relative midpoint curvature tolerance for each finite-radius DOS.
        None disables this check. It bounds sampled interpolation curvature,
        not the integrated spectral error or the number of unseen resonances.
    wave_l : int
        Optional. Retain the real, energy-normalized reduced radial wave for this
        partial wave at each input seed energy. Adaptive nodes add no waves
        to the returned array.

    Returns
    -------
    dict
        ``phase_shift_rad`` and ``phase_excess_dos_per_ha`` have axes
        (energy, l). The latter includes spin, 2(2l+1)/pi times the derivative
        of a shape-preserving cubic phase interpolant. ``spectrum_per_ha``
        has axes (energy, radius) and integrates the positive radial spectrum.
        ``partial_spectrum_per_ha`` stores its contributions with axes
        (energy, radius, l), including spin and magnetic degeneracy.
        ``interval_excess_states`` stores endpoint phase increments times
        2(2l+1)/pi, without differentiation. Metadata records the reference,
        evaluated channels, sampling resolution and matching window.
        ``phase_derivative_rad_per_ha`` has axes (energy, l). When requested,
        ``wave_u`` has axes (wave_energy_ha, input radius) and units
        (Ha Bohr)^(-1/2). Its overall sign is arbitrary.

    Notes
    -----
    This postprocessor does not alter the potential, SCF energy mesh or
    density. It requires free-reference matching without fallback. Coulomb
    and shifted-reference phases cannot be substituted into the free DOS
    formula. A small matching residual alone does not certify a residual
    potential tail.

    The finite-radius spectrum is ``2 sum_l (2l+1) integral_0^R |u_El|^2 dr``,
    using energy-normalized waves (:cite:`StarrettSaumon2014`, Eq. A3).
    The phase derivative measures the infinite-volume spectral excess over
    a free reference (:cite:t:`Texier2002`, Sec. 2, Eq. (15)).
    """
    energy_ha = _validate_sampling(
        energy_ha, max_energy_step_ha, phase_tol_rad, max_nodes)
    if spectrum_tol is not None and (
        not np.isfinite(spectrum_tol) or not 0 < spectrum_tol < 1
    ):
        raise ValueError("spectrum_tol must lie between zero and one, or be None.")
    if not np.isfinite(match_fit_tol) or not 0 < match_fit_tol <= 1:
        raise ValueError("match_fit_tol must lie between zero and one.")
    r = np.asarray(r, dtype=float)
    potential = np.asarray(v_eff, dtype=float)
    if (
        r.ndim != 1 or r.size < 16 or potential.shape != r.shape
        or not np.all(np.isfinite(r)) or not np.all(np.isfinite(potential))
        or r[0] <= 0 or np.any(np.diff(r) <= 0)
    ):
        raise ValueError("r and v_eff must be finite, matching radial arrays.")
    steps = np.diff(np.sqrt(r))
    if not np.allclose(steps, steps[0], rtol=1e-9, atol=1e-14):
        raise ValueError("Continuum spectra require a square-root radial grid.")
    if isinstance(l_max, bool) or int(l_max) != l_max or l_max < 0:
        raise ValueError("l_max must be a nonnegative integer.")
    l_max = int(l_max)
    if wave_l is not None and (
        isinstance(wave_l, (bool, np.bool_))
        or not isinstance(wave_l, (int, np.integer)) or not 0 <= wave_l <= l_max
    ):
        raise ValueError("wave_l must be an integer between zero and l_max.")
    seeds = set(energy_ha) if wave_l is not None else set()
    waves = {}
    if not np.isfinite(match_fraction) or not 0 < match_fraction < 1:
        raise ValueError("match_fraction must lie between zero and one.")
    if not np.isfinite(match_v_tol) or match_v_tol < 0:
        raise ValueError("match_v_tol must be finite and nonnegative.")
    radii = np.asarray(radii_bohr, dtype=float)
    if (
        radii.ndim != 1 or not np.all(np.isfinite(radii))
        or np.any(radii < r[0]) or np.any(radii > r[-1])
    ):
        raise ValueError("Integration radii must lie within the supplied grid.")
    window = _free_reference_window(r, potential, match_fraction, match_v_tol)
    i0, i1 = window
    spectra = {}
    maximum_residual = 0.0

    def evaluate(energy):
        nonlocal maximum_residual
        phases = np.empty(l_max + 1)
        radial = np.empty((l_max + 1, r.size))
        k = np.sqrt(2 * energy)
        for ell in range(l_max + 1):
            raw = sc._numerov_propagate_sqrt_compensated(
                r, potential, energy, ell, float(steps[0]),
            )
            wave, phase, target, meta = sc._match_scattering_u(
                raw, r, potential, energy, ell,
                match_slice=window, match_kr_min=None, match_v_tol=None,
                match_asymptotic="free", match_fallback="raise",
            )
            if meta["status"] != "ok":
                raise RuntimeError(
                    f"Continuum match failed at E={energy:.12g} Ha, "
                    f"l={ell}: {meta['status']}."
                )
            f, g = sc._build_asymptotic_basis_from_meta(
                r[i0:i1], energy, ell, {"kind": "free", "k_use": k},
            )
            # Refitting scaled columns avoids reconstructing a tiny irregular
            # coefficient from sin(delta) when delta rounds to a multiple of pi.
            matrix = np.column_stack((f, g))
            scales = np.max(np.abs(matrix), axis=0)
            raw_scale = np.max(np.abs(raw[i0:i1]))
            if (not np.all(np.isfinite(raw)) or raw_scale <= 0
                    or not np.all(np.isfinite(scales)) or np.any(scales <= 0)):
                raise RuntimeError(
                    f"Continuum reference unresolved at E={energy:.12g} Ha, "
                    f"l={ell}: invalid wave or reference scale.")
            matrix /= scales
            observed = raw[i0:i1] / raw_scale
            coefficients = np.linalg.lstsq(matrix, observed, rcond=None)[0]
            residual = np.linalg.norm(observed - matrix @ coefficients)
            residual /= np.linalg.norm(observed)
            maximum_residual = max(maximum_residual, float(residual))
            if residual > match_fit_tol:
                raise RuntimeError(
                    f"Free-reference fit unresolved "
                    f"at E={energy:.12g} Ha, l={ell}: "
                    f"relative residual {residual:.6g} exceeds {match_fit_tol:.6g}. "
                    "Check the radial resolution and potential tail."
                )
            phases[ell] = phase
            if ell == wave_l and energy in seeds:
                waves[energy] = wave.copy()
            radial[ell] = 2 * (2 * ell + 1) * wave**2
        # The regular solution vanishes at the origin. Interpolate only the
        # requested integration endpoint, retaining each native radial node.
        values = np.empty((radii.size, l_max + 1))
        for index, radius in enumerate(radii):
            inside = r < radius
            endpoint = [np.interp(radius, r, row) for row in radial]
            values[index] = simpson(
                np.column_stack((np.zeros(l_max + 1), radial[:, inside], endpoint)),
                x=np.r_[0.0, r[inside], radius],
                axis=1,
            )
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise RuntimeError(
                f"Radial spectrum unresolved at E={energy:.12g} Ha; "
                "refine the radial grid."
            )
        spectra[energy] = values
        return phases

    check_spectrum = radii.size > 0 and spectrum_tol is not None
    energies, phases = _refine_phase_grid(
        evaluate, energy_ha, max_energy_step_ha=max_energy_step_ha,
        phase_tol_rad=phase_tol_rad, max_nodes=max_nodes,
        evaluate_spectrum=((lambda e: spectra[e].sum(axis=1))
                           if check_spectrum else None),
        spectrum_tol=spectrum_tol,
    )
    degeneracy = 2 * (2 * np.arange(l_max + 1) + 1) / np.pi
    derivative = PchipInterpolator(energies, phases, axis=0).derivative()(energies)
    partial = np.array([spectra[e] for e in energies])
    result = {
        "energy_ha": energies,
        "phase_shift_rad": phases,
        "phase_derivative_rad_per_ha": derivative,
        "phase_excess_dos_per_ha": derivative * degeneracy,
        "interval_excess_states": np.diff(phases, axis=0) * degeneracy,
        "radii_bohr": radii,
        "spectrum_per_ha": partial.sum(axis=2),
        "partial_spectrum_per_ha": partial,
        "meta": {
            "reference": "free", "phase_convention": "sin(kr-l*pi/2+delta)",
            "evaluated_l": list(range(l_max + 1)),
            "matching_window_bohr": [float(r[i0]), float(r[i1 - 1])],
            "maximum_fit_relative_residual": maximum_residual,
            "match_fit_tol": float(match_fit_tol),
            "propagation": "compensated_difference_numerov",
            "spectrum_tol": None if spectrum_tol is None else float(spectrum_tol),
            "spectrum_sampling_status": (
                "curvature_checks_satisfied" if check_spectrum else "not_checked"),
            "resonance_completeness": "not_checked",
            "maximum_tail_potential_ha": float(np.max(np.abs(potential[i0:i1]))),
            "max_energy_step_ha": float(max_energy_step_ha),
            "achieved_max_spacing_ha": float(np.max(np.diff(energies))),
            "phase_tol_rad": float(phase_tol_rad),
            "energy_evaluations": len(energies),
            "angular_and_tail_convergence": "not_checked",
        },
    }
    if wave_l is not None:
        result.update(wave_l=int(wave_l), wave_energy_ha=energy_ha.copy(),
                      wave_u=np.stack([waves[e] for e in energy_ha]))
    return result
