"""
otter/electronic/mixture.py

General multicomponent AA electronic structure.

The common-chemical-potential calculation supports any number of ionic
species. Its physical constraints follow Starrett et al. (2014):

  (1) all average atoms share one electron chemical potential
  (2) the per-species ion-sphere volumes satisfy the mixture volume sum rule

The outer loop solves for positive per-species volume weights and calls
the single-species `FullExternalConfig` solver for each component.

Reference
---------
C. E. Starrett, D. Saumon, J. Daligault, and S. Hamel, Physical Review E
90, 033110 (2014), DOI 10.1103/PhysRevE.90.033110.  The shared chemical
potential and mixture-volume closure are given in Sec. V, Eqs. (26)
and (25), respectively. Softmax coordinates, interpolation-based warm starts,
threshold-state retries and bracketed/surrogate root searches are Otter methods.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.optimize import brentq, least_squares

from otter.numerics.grids import create_sqrt_grid
from otter._workflow_results import electronic_result_diagnostics
from otter.data.elements import element as element_info
from otter.data.helpers import ion_density_bohr3
from otter.electronic._aa_progress import mixture_aa_progress, route_aa_output
from otter.electronic.continuum.scattering import ResonanceQuadratureError
from otter.io import save_mixture_data
from otter.electronic.full_external import (
    FullExternalConfig,
    _print_full_spectrum,
    _resolve_outer_geometry,
    _threshold_refine_cont_rmax_mult,
    _threshold_energy_refinement,
    solve_full_only,
    solve_full_then_external,
)
from otter.literature import CitationMixin


_FORBIDDEN_SPECIES_KEYS = {
    "element",
    "temperature_ev",
    "rho_g_cc",
    "run_mode",
    "ext_scf_enabled",
    "r_ws_override_bohr",
    "n_i_override_bohr3",
    "v_full_init",
    "v_ext_init",
}


def _validate_species_overrides(overrides: dict[str, Any], *, label: str) -> None:
    """Reject per-species overrides that would break the outer mixture closure."""
    invalid = sorted(_FORBIDDEN_SPECIES_KEYS.intersection(overrides))
    if overrides.get("full_fixed_mu_ha") is not None:
        invalid.append("full_fixed_mu_ha")
    if invalid:
        raise ValueError(f"{label} overrides cannot set reserved keys: {', '.join(invalid)}")


def _mix_fractions(counts: list[float]) -> np.ndarray:
    """Convert stoichiometric counts into atomic fractions."""
    counts_arr = np.asarray(counts, dtype=float)
    if counts_arr.ndim != 1 or counts_arr.size < 2:
        raise ValueError("A mixture requires at least two species counts.")
    if not np.isfinite(np.sum(counts_arr)) or np.any(counts_arr <= 0.0):
        raise ValueError("Stoichiometric counts must be positive.")
    return counts_arr / float(np.sum(counts_arr))


def _ws_radius_from_volume(volume_bohr3: float) -> float:
    """Return the ion-sphere radius associated with one per-ion volume."""
    volume_bohr3 = float(volume_bohr3)
    if volume_bohr3 <= 0.0:
        raise ValueError("Per-ion volume must be positive.")
    return float((3.0 * volume_bohr3 / (4.0 * np.pi)) ** (1.0 / 3.0))


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Map unconstrained logits to positive weights with unit sum."""
    logits_arr = np.asarray(logits, dtype=float)
    logits_shift = logits_arr - float(np.max(logits_arr))
    weights = np.exp(logits_shift)
    return weights / float(np.sum(weights))


def _weights_to_theta(weights: np.ndarray) -> np.ndarray:
    """
    Encode positive volume weights in the `(N-1)` softmax coordinates.

    Notes
    -----
    The last species is used as the reference, so only the relative weights
    enter the nonlinear solve.
    """
    weights_arr = np.asarray(weights, dtype=float)
    if weights_arr.ndim != 1 or weights_arr.size < 2:
        raise ValueError("weights must contain at least two entries.")
    if np.any(weights_arr <= 0.0):
        raise ValueError("weights must be strictly positive.")
    weights_arr = weights_arr / float(np.sum(weights_arr))
    ref = float(weights_arr[-1])
    return np.log(weights_arr[:-1] / ref)


def _theta_to_weights(theta: np.ndarray) -> np.ndarray:
    """
    Recover positive volume weights from the `(N-1)` solve coordinates.

    Parameters
    ----------
    theta
        Unconstrained parameter vector of length `N-1`.

    Returns
    -------
    np.ndarray
        Positive weights whose sum is unity.
    """
    theta_arr = np.asarray(theta, dtype=float)
    logits = np.concatenate([theta_arr, np.zeros(1, dtype=float)])
    return _stable_softmax(logits)


def _symbol_key(spec: int | str) -> str:
    """Resolve one user species identifier to the canonical element symbol."""
    return str(element_info(spec).symbol)


def _canonical_species_overrides(
    overrides: dict[int | str, dict[str, Any]], symbols: list[str]
) -> dict[str, dict[str, Any]]:
    """Match species-specific controls to the canonical composition axis."""
    canonical = {}
    for key, options in overrides.items():
        symbol = _symbol_key(key)
        if symbol not in symbols:
            raise ValueError(f"species_overrides contains unknown species {key!r}.")
        if symbol in canonical:
            raise ValueError(f"Duplicate species_overrides for {symbol}.")
        canonical[symbol] = dict(options)
    return canonical


def _normalize_positive_weights(weights: np.ndarray) -> np.ndarray:
    """Project one positive weight vector back to a normalized simplex point."""
    weights_arr = np.asarray(weights, dtype=float)
    weights_arr = np.maximum(weights_arr, 1.0e-12)
    return weights_arr / float(np.sum(weights_arr))


def _volumes_to_weights(
    volumes_bohr3: np.ndarray,
    *,
    fractions: np.ndarray,
    vbar_bohr3: float,
) -> np.ndarray:
    """
    Convert per-species ion volumes back to normalized mixture weights.

    Parameters
    ----------
    volumes_bohr3
        Per-species ion volumes in Bohr^3.
    fractions
        Number fractions `x_i`.
    vbar_bohr3
        Mixture-averaged ion volume `Vbar`.

    Returns
    -------
    np.ndarray
        Positive weights `w_i` satisfying `sum_i w_i = 1`.

    Notes
    -----
    The Starrett mixture volume closure is

      V_i = w_i * Vbar / x_i

    so the inverse map is `w_i = x_i V_i / Vbar`. A normalization is kept as a
    numerical guard against tiny interpolation error in the surrogate solve.
    """
    volumes_arr = np.asarray(volumes_bohr3, dtype=float)
    fractions_arr = np.asarray(fractions, dtype=float)
    weights = fractions_arr * volumes_arr / max(float(vbar_bohr3), 1.0e-12)
    return _normalize_positive_weights(weights)


def _resample_full_potential_init(
    result: dict[str, Any] | None,
    *,
    cfg_species: FullExternalConfig,
    r_ws_bohr: float,
) -> np.ndarray | None:
    """
    Resample one cached full-SCF potential onto the target AA grid.

    Parameters
    ----------
    result
        Previously converged AA result containing `r` and `v_full`.
    cfg_species
        Target species configuration for the next solve.
    r_ws_bohr
        Target ion-sphere radius in Bohr.

    Returns
    -------
    np.ndarray or None
        Initial potential on the target sqrt grid, or None when no valid
        cached potential is available.
    """
    if result is None:
        return None
    v_key = "v_full" if "v_full" in result else ("v_scf" if "v_scf" in result else None)
    if "r" not in result or v_key is None:
        return None

    r_src = np.asarray(result["r"], dtype=float)
    v_src = np.asarray(result[v_key], dtype=float)
    if r_src.ndim != 1 or v_src.shape != r_src.shape or r_src.size < 2:
        return None

    geometry = _resolve_outer_geometry(cfg_species, r_ws=float(r_ws_bohr))
    r_target = create_sqrt_grid(rmax=float(geometry["rmax"]), N=int(cfg_species.n_points)).r
    return np.asarray(
        np.interp(r_target, r_src, v_src, left=float(v_src[0]), right=float(v_src[-1])),
        dtype=float,
    )


def _copy_result_payload(result: dict[str, Any]) -> dict[str, Any]:
    """
    Copy one AA result payload for safe reuse from in-memory caches.

    Notes
    -----
    The mixture outer loop may reuse one previously solved species result at
    an identical ion-sphere radius. A shallow dict copy is not enough because
    many entries are mutable `ndarray` objects.
    """
    copied: dict[str, Any] = {}
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            copied[key] = np.asarray(value, dtype=value.dtype).copy()
        else:
            copied[key] = value
    return copied


def _species_result_eligibility(
    result: dict[str, Any],
    *,
    require_external: bool = False,
) -> tuple[bool, tuple[str, ...]]:
    """Return whether one AA result is safe to reuse, plus rejection reasons.

    A production AA point is root-eligible only when its final full stage
    converged, its chemical potential is finite, its full continuum matching
    is not explicitly invalid, its bound search is not saturated, and the
    shallowest negative level is not explicitly unresolved. The last
    condition is important near pressure ionization: a box-dependent bound
    state can otherwise create a discontinuous sign change that a common-``mu``
    solver mistakes for a physical root.

    Missing convergence, chemical-potential, matching, capacity and threshold fields
    remain accepted for compatibility with old saved payloads and lightweight
    analytic/mock evaluators.  Real full-AA results always supply the first two
    fields, and current results also supply ``threshold_state_status``.  An old
    external payload that predates ``ext_status`` remains eligible when it
    already contains the required ``n_scr`` profile.

    When ``require_external`` is true, the fixed-``mu`` external branch must
    also be present, enabled, converged, and without an explicitly invalid
    input matching window. The unevaluated output-potential candidate and raw
    map residual remain diagnostics. This stronger form is used at the
    AA -> QOZ/HNC boundary, not during the full-only common-``mu`` root solve.
    """
    reasons: list[str] = []

    marker = result.get("stage2_converged", result.get("converged", None))
    if marker is not None and not bool(marker):
        reasons.append("stage2_unconverged")

    if "mu" in result:
        try:
            mu_value = float(result["mu"])
        except (TypeError, ValueError):
            mu_value = np.nan
        if not np.isfinite(mu_value):
            reasons.append("mu_nonfinite")

    threshold_status = result.get("threshold_state_status", None)
    if threshold_status is None:
        bound_diag = result.get("bound_state_diagnostics", None)
        if isinstance(bound_diag, dict):
            threshold_status = bound_diag.get("shallowest_status", None)
    if threshold_status is not None and str(threshold_status).strip().lower() == "unresolved":
        reasons.append("threshold_state_unresolved")

    diagnostics = electronic_result_diagnostics(result)
    full_matching = diagnostics["continuum_matching_window_full_valid"]
    if full_matching is not None and not bool(full_matching):
        reasons.append("full_matching_invalid")
    if bool(diagnostics["bound_basis_saturated"]):
        reasons.append("bound_basis_saturated")

    result_meta = result.get("meta", {})
    result_meta = dict(result_meta) if isinstance(result_meta, dict) else {}
    b3_mode = str(result_meta.get("b3_tail_stage2_mode", "")).strip().lower()
    b3_target = str(result_meta.get("b3_tail_target", "")).strip().lower()
    zero_tail = result.get("zero_tail_bound_meta", {})
    diffuse_threshold_with_cont_b3 = bool(
        str(result.get("threshold_state_localization", "none")).strip().lower()
        == "diffuse"
        and isinstance(zero_tail, dict)
        and zero_tail.get("applied", False)
        and b3_target == "cont"
    )
    full_tail_meta = result.get("n_full_tail_meta", None)
    if (
        b3_mode == "in_scf"
        and b3_target in ("full", "both")
        and isinstance(full_tail_meta, dict)
        and full_tail_meta.get("applied", None) is False
    ):
        reasons.append("b3_full_tail_unapplied")

    if require_external:
        ext_matching = diagnostics["continuum_matching_window_ext_valid"]
        if ext_matching is not None and not bool(ext_matching):
            reasons.append("external_matching_invalid")
        if diffuse_threshold_with_cont_b3:
            reasons.append("diffuse_threshold_requires_full_b3")
        b3_post_diagnostic = (
            result.get("b3_post_self_consistent", None) is False
            or str(result_meta.get("b3_tail_stage2_mode", "")).strip().lower() == "post"
        )
        if b3_post_diagnostic:
            reasons.append("b3_post_diagnostic_only")
        ext_tail_meta = result.get("n_ext_tail_meta", None)
        if (
            b3_mode == "in_scf"
            and b3_target in ("full", "both")
            and isinstance(ext_tail_meta, dict)
            and ext_tail_meta.get("applied", None) is False
        ):
            reasons.append("b3_external_tail_unapplied")
        ext_raw = result.get("ext_status", None)
        if not isinstance(ext_raw, dict) or not ext_raw:
            if "n_scr" not in result:
                reasons.append("external_status_missing")
        else:
            ext_status = dict(ext_raw)
            if not bool(ext_status.get("enabled", True)):
                reasons.append("external_disabled")
            elif not bool(ext_status.get("converged", False)):
                reasons.append("external_unconverged")

    return len(reasons) == 0, tuple(reasons)


def _species_result_is_converged(result: dict[str, Any]) -> bool:
    """Compatibility wrapper for full-AA root/cache eligibility."""
    eligible, _ = _species_result_eligibility(result)
    return bool(eligible)


_ROOT_THRESHOLD_RETRY_MAX_BINDING_HA = 1.0e-2
_ROOT_THRESHOLD_RETRY_MAX_ITER = 300
_ROOT_THRESHOLD_RETRY_CHANGE_TOL = 1.0e-6


def _threshold_refine_config(
    cfg_species: FullExternalConfig,
    *,
    threshold_result: dict[str, Any] | None = None,
    l_max: int | None = None,
    cold_start: bool = True,
) -> FullExternalConfig:
    """Return the exterior-matched AA setup for one threshold window.

    The asymptotic electronic potential is gauged to zero.  A shallow level
    must therefore be partitioned at that physical continuum edge, not at the
    small, SCF-dependent value of ``V_eff`` at an interior grid fraction.
    Away from pressure ionization the two choices are immaterial; in the
    diagnosed window their difference is the same size as the binding energy.
    """
    refine_l_max = int(cfg_species.bound_zero_tail_l_max)
    if l_max is not None:
        refine_l_max = max(refine_l_max, int(l_max))
    elif isinstance(threshold_result, dict):
        # A pressure-ionized orbital can be completely absent from the final
        # SCF frame.  In that case ``shallowest`` only reports the next deeper
        # surviving shell and cannot reveal the angular momentum of the state
        # that was flipping earlier in the history (CH2 carbon is the concrete
        # example).  For an automatic basis, scout through the highest
        # physically occupied angular channel but not the additional ``l_pad``
        # channels included only to audit basis completeness.  Explicit manual
        # bases retain their requested full angular coverage.
        try:
            configured_l = np.asarray(
                threshold_result.get("bound_basis_l_list", []), dtype=float
            )
            configured_l = configured_l[np.isfinite(configured_l)]
            if configured_l.size:
                configured_l_max = int(np.max(configured_l))
                if not cfg_species._use_manual_bound_basis():
                    configured_l_max = max(
                        configured_l_max - int(cfg_species.bound_auto_l_pad),
                        0,
                    )
                refine_l_max = max(refine_l_max, configured_l_max)
        except (TypeError, ValueError):
            pass
        diagnostics = threshold_result.get("bound_state_diagnostics", {})
        diagnostics = dict(diagnostics) if isinstance(diagnostics, dict) else {}
        shallow = diagnostics.get("shallowest", {})
        shallow = dict(shallow) if isinstance(shallow, dict) else {}
        try:
            shallow_l = int(shallow.get("l", -1))
        except (TypeError, ValueError):
            shallow_l = -1
        if shallow_l >= 0:
            refine_l_max = max(refine_l_max, shallow_l)
        # H/He pressure ionize through their occupied s shell.  Their auto
        # basis also contains an empty p channel for numerical completeness;
        # treating that slot as a suspected missing orbital extends the
        # bound-state retry to an unnecessary angular channel.  The
        # broader all-low-l scout remains essential for heavier elements,
        # where a disappearing p state may be absent from the final frame.
        try:
            nuclear_charge = int(round(float(threshold_result.get("Z", np.nan))))
        except (TypeError, ValueError, OverflowError):
            nuclear_charge = -1
        if 0 < nuclear_charge <= 2:
            refine_l_max = max(int(cfg_species.bound_zero_tail_l_max), shallow_l, 0)
    return _threshold_energy_refinement(replace(
        cfg_species,
        v_full_init=(None if cold_start else cfg_species.v_full_init),
        continuation_stage2_from_init=bool(
            not cold_start and cfg_species.v_full_init is not None
        ),
        stage1_max_iter=0,
        bound_energy_cut_mode="zero",
        bound_zero_tail_refine=True,
        bound_zero_tail_l_max=int(refine_l_max),
        cont_rmax_mult=_threshold_refine_cont_rmax_mult(cfg_species),
        cont_parallel_mode="batch",
        bound_zero_tail_max_binding_ha=max(
            float(cfg_species.bound_zero_tail_max_binding_ha),
            _ROOT_THRESHOLD_RETRY_MAX_BINDING_HA,
        ),
        stage2_max_iter=max(
            int(cfg_species.stage2_max_iter),
            _ROOT_THRESHOLD_RETRY_MAX_ITER,
        ),
        scf_dn_tol=min(
            float(cfg_species.scf_dn_tol), _ROOT_THRESHOLD_RETRY_CHANGE_TOL,
        ),
        scf_dv_tol=min(
            float(cfg_species.scf_dv_tol), _ROOT_THRESHOLD_RETRY_CHANGE_TOL,
        ),
    ))


def _has_bound_charge_branch_flips(result: dict[str, Any]) -> bool:
    """Return whether one SCF trace repeatedly changes bound-state branch."""
    history = list(result.get("history", []))
    bound_charge = np.asarray(
        [
            float(row.get("charge_bound", np.nan))
            # The ordinary production stage has 107 iterations.  A threshold
            # branch switch can happen during the first few dozen iterations,
            # poison the mixer history, and then leave a long all-continuum
            # tail.  Looking at only the last 80 frames missed exactly that
            # Te=9 H failure, so retain the complete bounded production trace.
            for row in history
            if isinstance(row, dict)
        ],
        dtype=float,
    )
    bound_charge = bound_charge[np.isfinite(bound_charge)]
    if bound_charge.size >= 8:
        charge_min = float(np.min(bound_charge))
        charge_max = float(np.max(bound_charge))
        if charge_max - charge_min >= 5.0e-2:
            # Near complete pressure ionization the occupied branch need not
            # reach the midpoint of its largest transient on every revisit.
            # Test a few interior cuts and require repeated crossings with at
            # least three samples on both sides.  A monotone relaxation cannot
            # satisfy the four-flip guard.
            charge_span = charge_max - charge_min
            for fraction in (0.5, 0.25, 0.75):
                split = charge_min + float(fraction) * charge_span
                high_branch = bound_charge > split
                branch_flips = int(
                    np.count_nonzero(high_branch[1:] != high_branch[:-1])
                )
                if (
                    branch_flips >= 4
                    and np.count_nonzero(high_branch) >= 3
                    and np.count_nonzero(~high_branch) >= 3
                ):
                    return True
    return False


def _is_threshold_sensitive_failure(
    result: dict[str, Any],
    reasons: tuple[str, ...],
) -> bool:
    """Identify a failed AA point whose shallow spectrum needs refinement."""
    if "threshold_state_unresolved" in reasons:
        return True
    if "stage2_unconverged" not in reasons:
        return False
    if _has_bound_charge_branch_flips(result):
        return True
    try:
        energy = float(result.get("shallowest_bound_energy_ha", np.nan))
    except (TypeError, ValueError):
        return False
    return bool(
        np.isfinite(energy)
        and energy < 0.0
        and abs(energy) <= 2.0 * _ROOT_THRESHOLD_RETRY_MAX_BINDING_HA
    )


def _record_species_results_are_converged(record: dict[str, Any]) -> bool:
    """Return True only when every species solve in a mixture point converged."""
    results = list(record.get("results", []))
    return bool(results) and all(_species_result_is_converged(dict(result)) for result in results)


def _b3_tail_meta_for_target(
    result: dict[str, Any],
    *,
    b3_tail_target: str,
) -> tuple[dict[str, Any], str]:
    """Return the B3 fit metadata that owns the requested density target.

    ``b3_tail_target='full'`` and ``'both'`` fit the total-density tail, whose
    selected model is recorded in ``n_full_tail_meta``.  The historical
    continuum target records it in ``n_cont_tail_meta``.  Old or partially
    reconstructed payloads can contain only the other dictionary, so the
    secondary key remains a compatibility fallback.  A primary dictionary
    without ``model_selected`` does not mask a usable secondary dictionary.
    """
    target = str(b3_tail_target).strip().lower()
    if target in ("full", "both"):
        keys = ("n_full_tail_meta", "n_cont_tail_meta")
    else:
        keys = ("n_cont_tail_meta", "n_full_tail_meta")

    first_meta: dict[str, Any] = {}
    first_source = ""
    for key in keys:
        raw = result.get(key, {})
        meta = dict(raw) if isinstance(raw, dict) else {}
        if not first_source and meta:
            first_meta = meta
            first_source = str(key)
        if str(meta.get("model_selected", "")).strip():
            return meta, str(key)
    return first_meta, first_source


def _species_result_quality(result: dict[str, Any]) -> float:
    """Return a finite late-SCF error used to rank nearby warm-start samples."""
    history = list(result.get("history", []))
    if not history:
        return 0.0
    final = dict(history[-1])
    errors: list[float] = []
    for key in ("err", "dn_rel", "dv_rel"):
        try:
            value = abs(float(final.get(key, np.nan)))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            errors.append(value)
    return max(errors, default=0.0)


def _project_monotone_decreasing(values: np.ndarray) -> np.ndarray:
    """
    Project one sampled sequence onto a monotone-decreasing trend.

    Parameters
    ----------
    values
        Sampled scalar data ordered on an increasing volume grid.

    Returns
    -------
    np.ndarray
        Monotone-decreasing least-squares fit of the input sequence.

    Notes
    -----
    The mixture AA closure expects `mu(V)` to decrease with growing ion-sphere
    volume. Small SCF or branch-switch noise can violate that numerically. A
    lightweight pool-adjacent-violators projection keeps the surrogate tables
    consistent with the physical trend before we invert them.
    """
    vals = np.asarray(values, dtype=float)
    if vals.ndim != 1:
        raise ValueError("values must be one-dimensional.")
    if vals.size == 0:
        return vals.copy()

    means: list[float] = []
    weights: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    for idx, val in enumerate(vals):
        means.append(float(val))
        weights.append(1)
        starts.append(idx)
        ends.append(idx)
        while len(means) >= 2 and means[-2] < means[-1]:
            w_sum = weights[-2] + weights[-1]
            mean_sum = (weights[-2] * means[-2] + weights[-1] * means[-1]) / float(w_sum)
            means[-2] = float(mean_sum)
            weights[-2] = int(w_sum)
            ends[-2] = ends[-1]
            means.pop()
            weights.pop()
            starts.pop()
            ends.pop()

    out = np.zeros_like(vals, dtype=float)
    for mean_val, start_idx, end_idx in zip(means, starts, ends):
        out[start_idx : end_idx + 1] = float(mean_val)
    return out


def _volume_table_from_mu(
    samples: list[tuple[float, float] | tuple[float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return increasing chemical potentials and their fitted ion volumes."""
    arr = np.asarray(samples, dtype=float)
    volume, volume_group = np.unique(arr[:, 0], return_inverse=True)
    mu = np.bincount(volume_group, weights=arr[:, 1]) / np.bincount(volume_group)
    mu_fit = _project_monotone_decreasing(mu)
    mu_unique, group = np.unique(mu_fit, return_inverse=True)
    if mu_unique.size < 2 or np.ptp(mu_unique) <= 1.0e-10:
        raise RuntimeError("Degenerate mu samples do not define a usable V(mu) map.")
    return mu_unique, np.bincount(group, weights=volume) / np.bincount(group)


def _surrogate_common_mu(
    species_samples: list[list[tuple[float, float] | tuple[float, float, float]]],
    *,
    fractions: np.ndarray,
    vbar_bohr3: float,
    xtol: float,
    rtol: float,
) -> tuple[float, np.ndarray]:
    """
    Solve the scalar common-`mu_e` closure from per-species `mu(V)` tables.

    Parameters
    ----------
    species_samples
        Per-species lists of `(volume_bohr3, mu_ha)` samples.
    fractions
        Number fractions `x_i`.
    vbar_bohr3
        Mixture-averaged ion volume `Vbar`.
    xtol, rtol
        Scalar Brent tolerances for the surrogate `mu` root.

    Returns
    -------
    mu_common_ha, volumes_bohr3
        Surrogate common chemical potential and the corresponding per-species
        ion volumes.

    Notes
    -----
    Starrett et al. (2014) note that mixture closure can be accelerated by
    tabulating `mu_e^i(V_i, T)`. This helper uses exactly that idea: invert the
    current piecewise-linear `V_i(mu)` tables and solve the remaining scalar
    equation

      sum_i x_i V_i(mu) = Vbar
    """
    if any(len(samples) < 2 for samples in species_samples):
        raise RuntimeError("Insufficient tabulated points for the common-mu surrogate.")
    tables = [_volume_table_from_mu(samples) for samples in species_samples]
    mu_lo = max(float(mu[0]) for mu, _ in tables)
    mu_hi = min(float(mu[-1]) for mu, _ in tables)
    if mu_lo > mu_hi:
        raise RuntimeError("Per-species mu(V) tables do not yet overlap in mu.")

    def _volumes(mu_target: float) -> np.ndarray:
        return np.asarray(
            [np.interp(mu_target, mu, volume) for mu, volume in tables]
        )

    def _volume_closure(mu_target: float) -> float:
        return float(fractions @ _volumes(mu_target) - vbar_bohr3)

    volume_roundoff = 16.0 * np.finfo(float).eps * abs(vbar_bohr3)
    f_lo = _volume_closure(mu_lo)
    if abs(f_lo) <= volume_roundoff:
        mu_star = float(mu_lo)
    else:
        f_hi = _volume_closure(mu_hi)
        if abs(f_hi) <= volume_roundoff:
            mu_star = float(mu_hi)
        else:
            if np.sign(f_lo) == np.sign(f_hi):
                raise RuntimeError(
                    "The current surrogate tables do not bracket the mixture volume closure."
                )
            mu_star = float(
                brentq(
                    _volume_closure,
                    float(mu_lo),
                    float(mu_hi),
                    xtol=float(xtol),
                    rtol=float(rtol),
                    maxiter=64,
                )
            )
    return mu_star, _volumes(mu_star)


def _local_theta_refine(
    evaluator: "_MixtureEvaluator",
    *,
    theta_init: np.ndarray,
    root_tol: float,
    max_nfev: int,
    half_width: float = 0.20,
    residual_tol: float | None = None,
    evaluate_residual: Callable[[np.ndarray], np.ndarray] | None = None,
    jacobian: Callable[[np.ndarray], np.ndarray | None] | None = None,
) -> np.ndarray | None:
    """
    Apply one small local direct refinement around an existing mixture point.

    Parameters
    ----------
    evaluator
        Mixture residual evaluator.
    theta_init
        Starting softmax coordinates from the current best candidate.
    root_tol
        Local least-squares termination tolerance.
    max_nfev
        Maximum residual evaluations, including difference probes.
    half_width
        Symmetric trust-region half-width in each theta coordinate.
    residual_tol
        Optional physical common-chemical-potential target.  Stop as soon as
        the true AA residual reaches this value instead of continuing to the
        tighter numerical coordinate tolerance.
    evaluate_residual
        Optional residual that also registers trial points in the outer solve.
    jacobian
        Optional derivative from the per-species tables. If unavailable, use
        one-sided differences and try the other side of a rejected AA probe.

    Returns
    -------
    np.ndarray or None
        Refined theta vector, or None if the local solve fails.

    Notes
    -----
    The tabulated chemical potential provides a starting volume for each
    species. A bounded local solve refines the common chemical potential
    on the same solution branch.
    """
    theta0 = np.asarray(theta_init, dtype=float)
    lower = theta0 - float(half_width)
    upper = theta0 + float(half_width)
    tol = max(float(root_tol), 1.0e-8)
    evaluate = evaluator.residual if evaluate_residual is None else evaluate_residual
    evaluated: dict[tuple[float, ...], np.ndarray] = {}
    best_theta = None
    best_residual = np.inf

    class _StopRefinement(Exception):
        pass

    def _residual(theta: np.ndarray) -> np.ndarray:
        nonlocal best_theta, best_residual
        key = tuple(theta)
        if key in evaluated:
            return evaluated[key]
        if len(evaluated) >= max_nfev:
            raise _StopRefinement
        values = np.asarray(evaluate(theta), dtype=float)
        evaluated[key] = values
        if np.all(np.isfinite(values)):
            error = float(np.max(np.abs(values)))
            if error < best_residual:
                best_theta = theta.copy()
                best_residual = error
            if residual_tol is not None and error <= residual_tol:
                raise _StopRefinement
        return values

    def _jacobian(theta: np.ndarray) -> np.ndarray:
        if jacobian is not None:
            estimated = jacobian(theta)
            if estimated is not None:
                return estimated

        base = _residual(theta)
        derivative = np.empty((base.size, theta.size), dtype=float)
        for column in range(theta.size):
            # Use finite relative volume steps to reduce sensitivity to SCF
            # noise while keeping each difference probe local.
            for step in (1.0e-3, -1.0e-3, 2.5e-4, -2.5e-4):
                probe = theta.copy()
                probe[column] = np.clip(
                    theta[column] + step, lower[column], upper[column]
                )
                delta = probe[column] - theta[column]
                if abs(delta) < 0.5 * abs(step):
                    continue
                values = _residual(probe)
                if np.all(np.isfinite(values)):
                    derivative[:, column] = (values - base) / delta
                    break
            else:
                raise _StopRefinement
        return derivative

    try:
        if not np.all(np.isfinite(_residual(theta0))):
            return None
        least_squares(
            _residual,
            theta0,
            jac=_jacobian,
            bounds=(lower, upper),
            method="trf",
            xtol=tol,
            ftol=tol,
            gtol=tol,
            max_nfev=max_nfev,
        )
    except (_StopRefinement, np.linalg.LinAlgError):
        pass
    return best_theta


def _adaptive_local_root_tolerances(
    root_tol: float,
    *,
    floor: float = 1.0e-6,
) -> tuple[float, ...]:
    """Return tighter decade-wise fallback tolerances down to one floor.

    The configured tolerance has already been used by the primary solve, so
    the public default yields only ``(1e-5, 1e-6)``.  An explicit tolerance at
    or below the floor has no tighter fallback.  These are numerical
    theta-solver tolerances; production acceptance remains governed by
    ``mu_e_tol``.
    """
    current = float(root_tol)
    floor_value = float(floor)
    if not np.isfinite(current) or current <= 0.0:
        raise ValueError("root_tol must be finite and positive.")
    if not np.isfinite(floor_value) or floor_value <= 0.0:
        raise ValueError("floor must be finite and positive.")
    tolerances: list[float] = []
    while current > floor_value * (1.0 + 1.0e-12):
        tightened = max(floor_value, current * 0.1)
        if tightened <= floor_value * (1.0 + 1.0e-12):
            tightened = floor_value
        if np.isclose(tightened, current, rtol=0.0, atol=0.0):
            break
        tolerances.append(float(tightened))
        current = float(tightened)
    return tuple(tolerances)


def _solve_species_from_config(cfg_species: FullExternalConfig) -> dict[str, Any]:
    """
    Run one species AA solve from a fully prepared `FullExternalConfig`.

    Notes
    -----
    This helper is defined at module scope so it can be used by a
    `ProcessPoolExecutor` during multicomponent mixture evaluations.
    """
    run_mode = str(cfg_species.run_mode).strip().lower()
    try:
        if run_mode == "full" or not bool(cfg_species.ext_scf_enabled):
            return solve_full_only(cfg_species)
        return solve_full_then_external(cfg_species)
    except ResonanceQuadratureError as exc:
        exc.add_note(
            f"Mixture AA: {_symbol_key(cfg_species.element)}, "
            f"R_WS={cfg_species.r_ws_override_bohr:.12g} Bohr, mode={run_mode}"
        )
        raise


def _species_progress_result(cfg, result, *, elapsed=None, cached=False):
    """Format a result using the existing full-spectrum report."""
    marker = result.get("stage2_converged", result.get("converged"))
    status = ("SCF status unavailable" if marker is None
              else "Converged" if marker else "Not converged")
    if cfg.run_mode != "full" and cfg.ext_scf_enabled and marker:
        ext = result.get("ext_status", {})
        if not ext.get("converged"):
            status = "External SCF not converged"
    if cached:
        status += " (cached)"
    elif elapsed is not None:
        status += f" | {elapsed:.2f} s"
    lines = [status]
    if "mu" in result:
        lines.append(f"mu = {float(result['mu']):.8f} Ha")
    if cfg.run_mode == "full" and "r_ws" in result:
        lines.append(f"R_WS = {result['r_ws']:.6f} a0")
    if "zbar_ws" in result:
        lines.append(f"Zbar_WS = {float(result['zbar_ws']):.6f}")
    elif "zbar" in result:
        lines.append(f"Zbar = {float(result['zbar']):.6f}")
    if result.get("full_result_reused"):
        lines.append("Full AA reused")
    else:
        with route_aa_output(
            lambda kind, message: lines.append(message.removeprefix("  "))
        ):
            _print_full_spectrum(result)
    return "\n".join(lines)


def _solve_reported_species(cfg, send, retry=""):
    """Route AA progress while preserving the worker result."""
    symbol = _symbol_key(cfg.element)
    send((symbol, "start", "Running AA"))
    if retry:
        send((symbol, "retry", retry))
    started = perf_counter()
    try:
        with route_aa_output(lambda kind, text: send((symbol, kind, text))):
            result = _solve_species_from_config(cfg)
    except Exception as error:
        send((symbol, "result", f"Failed | {type(error).__name__}: {error}"))
        raise
    send((symbol, "result", _species_progress_result(
        cfg, result, elapsed=perf_counter() - started,
    )))
    return result


def _retry_species(cfg, progress, stage, reasons):
    if progress is None:
        return _solve_species_from_config(cfg)
    reason = ", ".join(reasons).replace("_", " ") or "SCF recovery"
    return _solve_reported_species(cfg, progress.accept, f"{stage} | {reason}")


def _initial_weight_guesses(
    *,
    fractions: np.ndarray,
    elements: list[Any],
    explicit: np.ndarray | None,
    local_only: bool = False,
) -> list[np.ndarray]:
    """
    Build a small set of positive initial guesses for the outer mixture solve.

    Notes
    -----
    For asymmetric mixtures, try the following initial volume weights in
    the common-chemical-potential calculation:

    - `x_i`
    - equal weights
    - `x_i Z_i`
    - `x_i Z_i^2`
    - `x_i sqrt(Z_i)`
    - `x_i / Z_i`

    The last three bias the initial per-ion volumes away from the equal-volume
    point, which is often a poor starting guess when hydrogen and high-`Z`
    species coexist.

    When `local_only=True` and an explicit seed is available, only a small
    neighborhood around that seed is explored. This is intended for polish
    stages, where wide global reseeding is more likely to jump branch than to
    help continuation.
    """
    z_arr = np.asarray([float(elem.z) for elem in elements], dtype=float)
    guesses_raw = []
    if explicit is not None:
        explicit_arr = _normalize_positive_weights(np.asarray(explicit, dtype=float))
        guesses_raw.append(explicit_arr)
        theta_explicit = _weights_to_theta(explicit_arr)
        for idx in range(theta_explicit.size):
            delta_list = (-0.05, 0.05, -0.10, 0.10) if local_only else (-0.25, 0.25)
            for delta in delta_list:
                theta_try = theta_explicit.copy()
                theta_try[idx] = theta_try[idx] + float(delta)
                guesses_raw.append(_theta_to_weights(theta_try))
        if local_only:
            out_local: list[np.ndarray] = []
            seen_local: set[tuple[float, ...]] = set()
            for guess in guesses_raw:
                guess_norm = _normalize_positive_weights(guess)
                key = tuple(np.round(guess_norm, 10))
                if key in seen_local:
                    continue
                seen_local.add(key)
                out_local.append(guess_norm)
            return out_local
    guesses_raw.extend(
        [
            np.asarray(fractions, dtype=float) * z_arr,
            np.asarray(fractions, dtype=float) * np.sqrt(z_arr),
            np.asarray(fractions, dtype=float),
            np.ones_like(fractions, dtype=float),
            np.asarray(fractions, dtype=float) * z_arr * z_arr,
            np.asarray(fractions, dtype=float) / np.maximum(z_arr, 1.0),
        ]
    )

    out: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    for guess in guesses_raw:
        guess_norm = _normalize_positive_weights(guess)
        key = tuple(np.round(guess_norm, 10))
        if key in seen:
            continue
        seen.add(key)
        out.append(guess_norm)
    return out


def _record_species_samples(
    species_samples: list[list[tuple[float, float, float]]],
    record: dict[str, Any],
) -> None:
    """
    Append one evaluated mixture point to the per-species `mu(V)` tables.

    Parameters
    ----------
    species_samples
        Mutable per-species sample lists storing
        `(volume_bohr3, mu_ha, record_quality)`.
    record
        One `_MixtureEvaluator.evaluate(...)` payload.
    """
    volumes = np.asarray(record["volumes_bohr3"], dtype=float)
    mu_vals = np.asarray(record["mu_ha"], dtype=float)
    results = list(record.get("results", []))
    for idx in range(len(species_samples)):
        if idx >= len(results) or not _species_result_is_converged(dict(results[idx])):
            continue
        quality = _species_result_quality(dict(results[idx]))
        volume_here = float(volumes[idx])
        mu_here = float(mu_vals[idx])
        samples = species_samples[idx]
        for jdx, (volume_old, _, quality_old) in enumerate(samples):
            # Only merge floating-point duplicates. A real radius change can
            # be small on a relative volume scale but resolve the target dmu.
            if abs(volume_here - volume_old) <= 1.0e-10 * max(volume_here, 1.0):
                if quality < quality_old:
                    samples[jdx] = (volume_here, mu_here, quality)
                break
        else:
            samples.append((volume_here, mu_here, quality))


def _tabulated_theta_jacobian(
    samples: list[list[tuple[float, float, float]]],
    weights: np.ndarray,
    volumes: np.ndarray,
) -> np.ndarray | None:
    """Estimate d(mu_i - mu_ref)/dtheta from nearby eligible AA states."""
    slopes = []
    for species_samples, volume in zip(samples, volumes, strict=True):
        # Skip very short intervals when estimating derivatives through SCF
        # noise. The endpoints of those intervals still inform interpolation.
        nearby = sorted(species_samples)
        if len(nearby) < 2:
            return None
        log_volume = np.log([row[0] for row in nearby])
        mu = np.asarray([row[1] for row in nearby])
        center = int(np.argmin(np.abs(log_volume - np.log(volume))))
        distance = np.abs(log_volume - log_volume[center])
        candidates = np.flatnonzero(distance >= 1.0e-3)
        if candidates.size == 0:
            return None
        neighbor = candidates[np.argmin(distance[candidates])]
        slope = (mu[neighbor] - mu[center]) / (
            log_volume[neighbor] - log_volume[center]
        )
        if not np.isfinite(slope) or slope >= 0.0:
            return None
        slopes.append(float(slope))

    # d(log V_i)/dtheta_j = delta_ij - w_j for the softmax volume weights.
    slopes_arr = np.asarray(slopes)
    return np.diag(slopes_arr[:-1]) + np.outer(
        slopes_arr[-1] - slopes_arr[:-1], weights[:-1]
    )


@dataclass
class MixtureConfig(CitationMixin):
    """
    Common-`mu_e` AA solve for an arbitrary number of species.

    Parameters
    ----------
    species
        Sequence of distinct element symbols or atomic numbers.
    counts
        Stoichiometric counts. These are converted to number fractions
        internally via `x_i = count_i / sum(counts)`.
    temperature_ev
        Common electron temperature in eV.
    rho_g_cc
        Total mass density in g/cm³.
    aa_overrides
        Per-species AA settings shared by all components.
    species_overrides
        Optional mapping from element symbol to extra AA overrides for that
        component only.
    show_mu_progress
        Report each common-mu trial. AA convergence counts the final full SCF
        states, including cached states. AA calls count new solves only.
    allow_unconverged_root
        Diagnostic escape hatch. The production default raises when the
        common-chemical-potential residual remains above `mu_e_tol`.

    Returns
    -------
    MixtureConfig
        Validated configuration object consumed by the mixture solvers.

    Notes
    -----
    The outer root solve does not change the underlying AA model. It only
    varies the positive volume weights `w_i` such that

      V_i = w_i * Vbar / x_i

    with `sum_i w_i = 1`, while enforcing `mu_e^i = mu_e` for all species.
    """

    species: list[int | str] | tuple[int | str, ...]
    counts: list[float] | tuple[float, ...]
    temperature_ev: float
    rho_g_cc: float

    aa_overrides: dict[str, Any] = field(default_factory=dict)
    root_aa_overrides: dict[str, Any] = field(default_factory=dict)
    species_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    mu_e_tol: float = 1e-4
    # Numerical theta/surrogate tolerance.  If an otherwise valid N>2 solve
    # stalls above mu_e_tol, local refinement tightens this by decades to
    # 1e-6 and stops immediately once the physical dmu target is met.
    root_tol: float = 1e-4
    # New mixture evaluations for primary seeding and interpolation. Brent
    # and guarded local refinement have separate evaluation budgets.
    root_maxfev: int = 20
    root_brent_maxiter: int = 16
    # Once a true binary sign-change bracket has been observed, allow this
    # separate number of bracket-refinement iterations.  Seed/surrogate AA
    # evaluations can otherwise consume root_maxfev just before Brent obtains
    # the bracket, which used to produce a false "budget exhausted" failure.
    root_threshold_b3_surrogate_mode: str = "a_only_when_full_unresolved"
    # Pressure-ionization safeguard used only while locating the common-mu
    # root:
    #   "off" -> every root sample must use the requested B3 model
    #   "a_only_when_full_unresolved" -> when a requested full-B3 solve remains
    #       threshold-unresolved after its cold retry, permit one A-only solve
    #       as a numerical theta surrogate.  Such a result is never a
    #       production answer; solve_mixture_full_only must verify the final
    #       theta with the originally requested full model.
    root_threshold_refine_retry: bool = True
    # Retry a diagnosed shallow bound/continuum failure with physical
    # zero-tail matching.  The retry remains a full-AA solve on the ordinary
    # radial domain and retains the requested SCF mixer.
    allow_unconverged_root: bool = False
    cache_round_digits: int = 12
    show_progress: bool = False
    show_mu_progress: bool = False
    debug: bool = False
    # ``verbose`` is retained as a compatibility alias for ``debug``.
    verbose: bool = False
    final_run_mode: str = "full+ext"
    volume_weights_init: list[float] | tuple[float, ...] | None = None
    species_parallel_jobs: int | None = None
    species_parallel_backend: str = "process"

    save_data: bool = False
    save_output_dir: str | Path = "outputs"
    save_suffix: str = ""
    save_common_linear_grid: bool = True
    save_linear_n_points: int = 4096

    def __post_init__(self) -> None:
        species_list = list(self.species)
        counts_list = [float(v) for v in self.counts]
        if len(species_list) != len(counts_list):
            raise ValueError("species and counts must have the same length.")
        if len(species_list) < 2:
            raise ValueError("A mixture requires at least two species.")
        if self.species_parallel_jobs is None:
            self.species_parallel_jobs = len(species_list)
        if not 0.0 < float(self.rho_g_cc) < np.inf:
            raise ValueError("rho_g_cc must be positive.")
        if not 0.0 <= float(self.temperature_ev) < np.inf:
            raise ValueError("temperature_ev must be non-negative.")
        if not 0.0 < float(self.mu_e_tol) < np.inf:
            raise ValueError("mu_e_tol must be positive.")
        if not 0.0 < float(self.root_tol) < np.inf:
            raise ValueError("root_tol must be positive.")
        if int(self.root_maxfev) < 4:
            raise ValueError("root_maxfev must be at least 4.")
        if int(self.root_brent_maxiter) < 1:
            raise ValueError("root_brent_maxiter must be at least 1.")
        surrogate_mode = str(self.root_threshold_b3_surrogate_mode).strip().lower()
        if surrogate_mode not in ("off", "a_only_when_full_unresolved"):
            raise ValueError(
                "root_threshold_b3_surrogate_mode must be 'off' or "
                "'a_only_when_full_unresolved'."
            )
        if int(self.species_parallel_jobs) < 1:
            raise ValueError("species_parallel_jobs must be at least 1.")
        if int(self.save_linear_n_points) < 16:
            raise ValueError("save_linear_n_points must be at least 16.")
        if str(self.final_run_mode).strip().lower() not in ("full", "full+ext", "full_ext"):
            raise ValueError("final_run_mode must be 'full' or 'full+ext'.")
        if str(self.species_parallel_backend).strip().lower() not in ("process", "thread"):
            raise ValueError("species_parallel_backend must be 'process' or 'thread'.")

        resolved_symbols = [_symbol_key(spec) for spec in species_list]
        if len(set(resolved_symbols)) != len(resolved_symbols):
            raise ValueError("Mixture species must be distinct.")

        _mix_fractions(counts_list)
        _validate_species_overrides(self.aa_overrides, label="Common AA")
        if len(self.root_aa_overrides) > 0:
            raise ValueError(
                "MixtureConfig.root_aa_overrides is no longer supported. "
                "The outer mixture closure now keeps one fixed AA setup; set "
                "AA controls such as n_points and cont_e_max directly in "
                "aa_overrides."
            )
        self.species_overrides = _canonical_species_overrides(
            self.species_overrides, resolved_symbols
        )
        for symbol, overrides in self.species_overrides.items():
            _validate_species_overrides(overrides, label=f"Species {symbol}")

        if self.volume_weights_init is not None:
            init = np.asarray(self.volume_weights_init, dtype=float)
            if init.shape != (len(species_list),):
                raise ValueError("volume_weights_init must have one entry per species.")
            if not np.isfinite(np.sum(init)) or np.any(init <= 0.0):
                raise ValueError("volume_weights_init must be strictly positive.")

    @property
    def citation_keys(self) -> tuple[str, ...]:
        """Return papers governing the mixture closure and selected XC model."""
        keys = ["StarrettEtAl2014", "StarrettSaumon2014"]
        for element in self.species:
            symbol = element_info(element).symbol
            options = {**self.aa_overrides, **self.species_overrides.get(symbol, {})}
            config = FullExternalConfig(
                symbol, self.temperature_ev, self.rho_g_cc,
                run_mode=self.final_run_mode, **options,
            )
            keys.extend(config.citation_keys)
        return tuple(dict.fromkeys(keys))


class _MixtureEvaluator:
    """
    Cached evaluator for the multicomponent common-`mu_e` residual.

    Notes
    -----
    Each function evaluation performs one AA solve per species at the current
    set of ion-sphere volumes. Because those solves are the expensive part,
    rounded-parameter caching is used to avoid accidental repeats.
    """

    def __init__(
        self,
        cfg: MixtureConfig,
        *,
        species_init_cache: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.elements = [element_info(spec) for spec in cfg.species]
        self.symbols = [str(elem.symbol) for elem in self.elements]
        self.counts = np.asarray(cfg.counts, dtype=float)
        self.x = _mix_fractions(self.counts.tolist())
        avg_atomic_mass = float(
            np.sum(self.x * np.asarray([float(elem.atomic_mass) for elem in self.elements], dtype=float))
        )
        self.n_mix = float(ion_density_bohr3(float(cfg.rho_g_cc), avg_atomic_mass))
        self.vbar_bohr3 = float(1.0 / self.n_mix)
        self.cache: dict[tuple[float, ...], dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []
        self._eval_counter: int = 0
        self._species_init_cache: dict[str, list[dict[str, Any]]] = {symbol: [] for symbol in self.symbols}
        self._species_result_cache: dict[tuple[str, float], dict[str, Any]] = {}
        self._species_result_cache_hits: int = 0
        self._species_result_cache_misses: int = 0
        self._species_threshold_cold_retries: int = 0
        self._species_threshold_refine_retries: int = 0
        self._species_threshold_refine_latched: dict[str, int] = {}
        self._threshold_refine_generation = 0
        self._species_threshold_b3_a_only_retries: int = 0
        self._species_threshold_b3_root_surrogates: int = 0
        if species_init_cache is not None:
            for symbol, entries in species_init_cache.items():
                key = str(symbol)
                if key not in self._species_init_cache:
                    continue
                self._species_init_cache[key] = [
                    {
                        "r_ws_bohr": float(one["r_ws_bohr"]),
                        "result": {
                            "r": np.asarray(one["result"]["r"], dtype=float).copy(),
                            "v_full": np.asarray(one["result"]["v_full"], dtype=float).copy(),
                        },
                    }
                    for one in entries
                    if _species_result_eligibility(dict(one.get("result", {})))[0]
                ]
        self._executor: ProcessPoolExecutor | ThreadPoolExecutor | None = None
        jobs = int(cfg.species_parallel_jobs)
        backend = str(cfg.species_parallel_backend).strip().lower()
        if jobs > 1:
            if backend == "thread":
                self._executor = ThreadPoolExecutor(max_workers=jobs)
            else:
                self._executor = ProcessPoolExecutor(max_workers=jobs)

    def _species_overrides(self, symbol: str) -> dict[str, Any]:
        return dict(self.cfg.species_overrides.get(symbol, {}))

    def _species_result_cache_key(self, *, symbol: str, r_ws_bohr: float) -> tuple[str, float]:
        """Build one rounded cache key for a species full-only solve."""
        return (
            str(symbol),
            float(np.round(float(r_ws_bohr), int(self.cfg.cache_round_digits))),
        )

    def _cached_species_result(
        self,
        *,
        symbol: str,
        r_ws_bohr: float,
    ) -> dict[str, Any] | None:
        """Return one cached species result at an identical rounded WS radius."""
        cache_key = self._species_result_cache_key(symbol=str(symbol), r_ws_bohr=float(r_ws_bohr))
        cached = self._species_result_cache.get(cache_key)
        if cached is None:
            return None
        if not _species_result_eligibility(dict(cached))[0]:
            # Revalidate on lookup as well as insertion.  This protects long
            # lived evaluators if a cached payload is annotated as unresolved
            # after a later reliability pass.
            self._species_result_cache.pop(cache_key, None)
            return None
        self._species_result_cache_hits += 1
        return _copy_result_payload(cached)

    def _store_species_result(
        self,
        *,
        symbol: str,
        r_ws_bohr: float,
        result: dict[str, Any],
    ) -> bool:
        """Store one converged species result in the exact-radius cache."""
        if not _species_result_is_converged(result):
            return False
        cache_key = self._species_result_cache_key(symbol=str(symbol), r_ws_bohr=float(r_ws_bohr))
        self._species_result_cache[cache_key] = _copy_result_payload(result)
        return True

    def _cached_species_init(
        self,
        *,
        symbol: str,
        cfg_species: FullExternalConfig,
        r_ws_bohr: float,
    ) -> np.ndarray | None:
        """Return the nearest cached full potential for one species, if any."""
        entries = self._species_init_cache.get(str(symbol), [])
        if not entries:
            return None
        entry = min(entries, key=lambda one: abs(np.log(max(one["r_ws_bohr"], 1.0e-12) / max(r_ws_bohr, 1.0e-12))))
        return _resample_full_potential_init(
            dict(entry["result"]),
            cfg_species=cfg_species,
            r_ws_bohr=float(r_ws_bohr),
        )

    def _update_species_init_cache(
        self,
        *,
        symbol: str,
        r_ws_bohr: float,
        result: dict[str, Any],
    ) -> bool:
        """Store one converged full result for later nearby warm-start use."""
        if not _species_result_is_converged(result):
            return False
        entries = self._species_init_cache.setdefault(str(symbol), [])
        entries.append(
            {
                "r_ws_bohr": float(r_ws_bohr),
                "result": {
                    "r": np.asarray(result.get("r", []), dtype=float).copy(),
                    "v_full": np.asarray(result.get("v_full", []), dtype=float).copy(),
                },
            }
        )
        if len(entries) > 8:
            del entries[:-8]
        return True

    def close(self) -> None:
        """Release any optional species-level parallel executor."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def _species_config(
        self,
        *,
        element_key: int | str,
        r_ws_bohr: float,
        n_i_bohr3: float,
        extra_overrides: dict[str, Any],
        run_mode: str,
        ext_enabled: bool,
    ) -> FullExternalConfig:
        kwargs: dict[str, Any] = {
            "element": element_key,
            "temperature_ev": float(self.cfg.temperature_ev),
            "rho_g_cc": float(self.cfg.rho_g_cc),
            "run_mode": str(run_mode),
            "ext_scf_enabled": bool(ext_enabled),
            "r_ws_override_bohr": float(r_ws_bohr),
            "n_i_override_bohr3": float(n_i_bohr3),
            # Normal mixture output reports the common-mu residual. Detailed
            # per-species SCF traces are reserved for debug mode.
            "show_scf_progress": bool(self.cfg.debug or self.cfg.verbose),
            "debug": bool(self.cfg.debug or self.cfg.verbose),
            "verbose": bool(self.cfg.verbose),
        }
        kwargs.update(self.cfg.aa_overrides)
        kwargs.update(extra_overrides)
        cfg_species = FullExternalConfig(**kwargs)
        v_full_init = self._cached_species_init(
            symbol=str(element_info(element_key).symbol),
            cfg_species=cfg_species,
            r_ws_bohr=float(r_ws_bohr),
        )
        if v_full_init is not None:
            cfg_species.v_full_init = np.asarray(v_full_init, dtype=float)
        return cfg_species

    def _latch_threshold_refinement(self, symbol: str, l_max: int) -> None:
        """Invalidate short-domain function values when the spectrum is refined."""
        previous = self._species_threshold_refine_latched.get(symbol, -1)
        if int(l_max) <= previous:
            return
        self._species_threshold_refine_latched[symbol] = int(l_max)
        self._threshold_refine_generation += 1
        self.cache.clear()
        self._species_result_cache = {
            key: value for key, value in self._species_result_cache.items()
            if key[0] != symbol
        }
        # An exact-radius old potential would otherwise win the nearest-seed
        # lookup when an invalidated endpoint is revisited. Retain only seeds
        # generated on the recovered setup; the current recovered result is
        # inserted below after it passes the ordinary eligibility checks.
        self._species_init_cache[symbol] = []

    def evaluate(self, theta: np.ndarray) -> dict[str, Any]:
        with ExitStack() as display:
            return self._evaluate(theta, display)

    def _evaluate(self, theta: np.ndarray, display: ExitStack) -> dict[str, Any]:
        theta_arr = np.asarray(theta, dtype=float)
        cache_key = tuple(np.round(theta_arr, int(self.cfg.cache_round_digits)))
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        started = perf_counter()
        solves_before = self._species_result_cache_misses
        weights = _theta_to_weights(theta_arr)
        volumes = weights * self.vbar_bohr3 / self.x
        n_i_species = 1.0 / volumes
        r_ws_species = np.asarray([_ws_radius_from_volume(v) for v in volumes], dtype=float)

        species_cfgs: list[FullExternalConfig] = []
        for idx, elem in enumerate(self.elements):
            symbol = str(elem.symbol)
            cfg_species = self._species_config(
                element_key=elem.z,
                r_ws_bohr=float(r_ws_species[idx]),
                n_i_bohr3=float(n_i_species[idx]),
                extra_overrides=self._species_overrides(symbol),
                run_mode="full",
                ext_enabled=False,
            )
            # Once a real AA point proves that this species lies in a
            # pressure-ionization window, keep the same all-space shallow-state
            # representation for the remaining root samples.  Otherwise a
            # later, nominally converged warm start can jump back to the finite
            # box branch and reintroduce a discontinuous mu(V).
            if symbol in self._species_threshold_refine_latched:
                cfg_species = _threshold_refine_config(
                    cfg_species,
                    l_max=self._species_threshold_refine_latched[symbol],
                    cold_start=False,
                )
            species_cfgs.append(cfg_species)

        progress = display.enter_context(mixture_aa_progress(
            f"mixture Trial {self._eval_counter + 1} | Full AA",
            self.symbols, species_cfgs, self._executor,
        ))
        full_results: list[dict[str, Any] | None] = [None] * len(self.elements)
        miss_indices: list[int] = []
        miss_cfgs: list[FullExternalConfig] = []
        for idx, cfg_species in enumerate(species_cfgs):
            cached_species = self._cached_species_result(
                symbol=self.symbols[idx],
                r_ws_bohr=float(r_ws_species[idx]),
            )
            if cached_species is not None:
                full_results[idx] = cached_species
                if progress is not None:
                    progress.accept((self.symbols[idx], "result",
                                     _species_progress_result(
                                         cfg_species, cached_species, cached=True,
                                     )))
                continue
            miss_indices.append(idx)
            miss_cfgs.append(cfg_species)

        miss_results: list[dict[str, Any]]
        if len(miss_cfgs) == 0:
            miss_results = []
        elif progress is not None:
            miss_results = progress.solve(
                _solve_reported_species, miss_cfgs, self._executor,
            )
        elif self._executor is None:
            miss_results = [_solve_species_from_config(cfg_species) for cfg_species in miss_cfgs]
        else:
            miss_results = list(self._executor.map(_solve_species_from_config, miss_cfgs))

        self._species_result_cache_misses += len(miss_results)
        for idx, result_species in zip(miss_indices, miss_results, strict=True):
            cfg_species = species_cfgs[idx]
            symbol = self.symbols[idx]
            refine_latched = symbol in self._species_threshold_refine_latched
            last_attempt = result_species
            initial_eligible, initial_reasons = _species_result_eligibility(
                dict(result_species)
            )
            automatic_retry = result_species.get("threshold_state_refine_retry", {})
            automatic_retry = (
                automatic_retry if isinstance(automatic_retry, dict) else {}
            )
            if initial_eligible and automatic_retry.get("applied", False):
                # The single-species driver can refine before returning to the
                # mixture. Retain that spectrum for later radii and external AA.
                retry_l = int(result_species.get("meta", {}).get(
                    "bound_zero_tail_l_max", automatic_retry.get("shallow_l", 0)
                ))
                self._latch_threshold_refinement(symbol, retry_l)
                cfg_species = _threshold_refine_config(
                    cfg_species, l_max=retry_l, cold_start=False,
                )
                refine_latched = True
            # A continuation potential from another R_ws can occasionally fail
            # although a fresh solve at the same point is regular.  An ordinary
            # failure before the shallow-state representation is latched must,
            # however, remain an invalid gap: accepting its cold solution can
            # splice two pressure-ionization branches into one Brent function.
            # Once refinement has latched the representation, the cold retry is
            # branch-compatible and is safe to use.
            cold_retry_attempted = bool(
                not initial_eligible
                and (
                    "threshold_state_unresolved" in initial_reasons
                    or refine_latched
                )
                and cfg_species.v_full_init is not None
            )
            cold_retry_selected = False
            cold_result: dict[str, Any] | None = None
            if cold_retry_attempted:
                cfg_cold = replace(cfg_species, v_full_init=None)
                cold_result = _retry_species(
                    cfg_cold, progress, "Cold-start retry", initial_reasons,
                )
                last_attempt = cold_result
                self._species_result_cache_misses += 1
                self._species_threshold_cold_retries += 1
                cold_eligible, cold_reasons = _species_result_eligibility(
                    dict(cold_result)
                )
                if cold_eligible:
                    result_species = cold_result
                    cold_retry_selected = True
                else:
                    cold_reasons = tuple(cold_reasons)
            else:
                cold_reasons = ()

            # Near pressure ionization, a shallow pole can lie outside the
            # default millihartree matching window and the SCF history can
            # alternate between bound and continuum representations.  Retry
            # only this diagnosed failure, on the same physical radial domain,
            # with a wider zero-tail search.  Starting stage 2 directly from
            # the cold potential avoids feeding it the five unconverged stage-1
            # iterates that caused the observed branch switch.  The common-mu
            # volume closure itself is unchanged.
            refine_probe = cold_result if cold_result is not None else result_species
            refine_probe_eligible, refine_probe_reasons = _species_result_eligibility(
                dict(refine_probe)
            )
            # A small final SCF residual does not by itself prove that the
            # orbital branch was unique.  At Te=23 eV for CH2, carbon reached
            # the requested density/potential tolerances on two neighbouring
            # solutions whose chemical potentials differed by about 0.018 Ha.
            # Its trace nevertheless recorded repeated bound-charge crossings.
            # Detect that evidence before the point enters the common-mu root
            # table, then replace it with the same all-space threshold
            # representation used for explicitly unresolved points.
            converged_branch_flips = bool(
                refine_probe_eligible
                and str(cfg_species.bound_energy_cut_mode).strip().lower() == "zero"
                and _has_bound_charge_branch_flips(dict(refine_probe))
            )
            refine_retry_initial_reasons = tuple(refine_probe_reasons)
            if converged_branch_flips:
                refine_retry_initial_reasons += ("bound_charge_branch_flips",)
            refine_retry_attempted = bool(
                self.cfg.root_threshold_refine_retry
                and not refine_latched
                and (
                    converged_branch_flips
                    or (
                        not refine_probe_eligible
                        and _is_threshold_sensitive_failure(
                            dict(refine_probe), tuple(refine_probe_reasons)
                        )
                    )
                )
            )
            refine_retry_selected = False
            refine_retry_reasons: tuple[str, ...] = ()
            refine_result: dict[str, Any] | None = None
            if refine_retry_attempted:
                cfg_refine = _threshold_refine_config(
                    cfg_species,
                    threshold_result=dict(refine_probe),
                )
                refine_result = _retry_species(
                    cfg_refine, progress, "Threshold-state retry",
                    refine_retry_initial_reasons,
                )
                last_attempt = refine_result
                self._species_result_cache_misses += 1
                self._species_threshold_refine_retries += 1
                refine_eligible, refine_retry_reasons = _species_result_eligibility(
                    dict(refine_result)
                )
                if refine_eligible:
                    result_species = refine_result
                    refine_retry_selected = True
                    self._latch_threshold_refinement(
                        symbol, int(cfg_refine.bound_zero_tail_l_max)
                    )

            # Starrett & Saumon (2014), Appendix B, require convergence with
            # respect to the B3 handoff radius.  In a pressure-ionization
            # window the oscillatory B3 term can sit on a numerically
            # unresolved tail and manufacture a remote micro-Hartree pole. If
            # both the original solve and its optional cold retry remain
            # unresolved, make one conservative cold retry with the nested
            # A-only B3 model.
            #
            # For an explicit ``auto`` request this retains the historical
            # audited recovery.  For an explicit/default ``full`` request it
            # is *only* a root-coordinate surrogate: it may guide the outer
            # theta search, but it must not enter the requested-model species
            # cache or be returned without a final full-B3 verification.
            tail_retry_probe = (
                refine_result
                if refine_result is not None
                else (cold_result if cold_result is not None else result_species)
            )
            tail_probe_eligible, tail_probe_reasons = _species_result_eligibility(
                dict(tail_retry_probe)
            )
            tail_probe_meta, tail_probe_meta_source = _b3_tail_meta_for_target(
                dict(tail_retry_probe),
                b3_tail_target=str(cfg_species.b3_tail_target),
            )
            requested_tail_model = str(cfg_species.b3_tail_model).strip().lower()
            root_surrogate_policy = str(
                self.cfg.root_threshold_b3_surrogate_mode
            ).strip().lower()
            tail_retry_is_root_surrogate = bool(
                requested_tail_model in ("full", "three_column")
                and root_surrogate_policy == "a_only_when_full_unresolved"
            )
            tail_retry_attempted = bool(
                not tail_probe_eligible
                and "threshold_state_unresolved" in tail_probe_reasons
                and (
                    requested_tail_model == "auto"
                    or tail_retry_is_root_surrogate
                )
                and str(tail_probe_meta.get("model_selected", "")).strip().lower()
                == "full"
            )
            tail_retry_selected = False
            tail_retry_reasons: tuple[str, ...] = ()
            if tail_retry_attempted:
                cfg_tail_retry = replace(
                    cfg_species,
                    v_full_init=None,
                    b3_tail_model="a_only",
                )
                tail_retry_result = _retry_species(
                    cfg_tail_retry, progress, "A-only tail retry", tail_probe_reasons,
                )
                last_attempt = tail_retry_result
                self._species_result_cache_misses += 1
                self._species_threshold_b3_a_only_retries += 1
                tail_retry_eligible, tail_retry_reasons = _species_result_eligibility(
                    dict(tail_retry_result)
                )
                if tail_retry_eligible:
                    result_species = tail_retry_result
                    tail_retry_selected = True
                    if tail_retry_is_root_surrogate:
                        self._species_threshold_b3_root_surrogates += 1

            if progress is not None and result_species is not last_attempt:
                progress.accept((symbol, "selected", "Selected earlier AA result"))
                progress.accept((symbol, "result", _species_progress_result(
                    cfg_species, result_species,
                    elapsed=result_species.get("runtime_s"),
                )))
            result_species = dict(result_species)
            result_species["mixture_threshold_cold_retry_attempted"] = bool(
                cold_retry_attempted
            )
            result_species["mixture_threshold_cold_retry_selected"] = bool(
                cold_retry_selected
            )
            result_species["mixture_threshold_cold_retry_initial_reasons"] = tuple(
                initial_reasons
            )
            result_species["mixture_threshold_cold_retry_reasons"] = tuple(
                cold_reasons
            )
            result_species["mixture_threshold_refine_retry_attempted"] = bool(
                refine_retry_attempted
            )
            result_species["mixture_threshold_refine_retry_selected"] = bool(
                refine_retry_selected
            )
            result_species["mixture_threshold_refine_retry_initial_reasons"] = tuple(
                refine_retry_initial_reasons
            )
            result_species["mixture_threshold_refine_retry_reasons"] = tuple(
                refine_retry_reasons
            )
            result_species["mixture_threshold_refine_latched"] = bool(
                refine_latched or refine_retry_selected
            )
            result_species["mixture_threshold_refine_l_max"] = int(
                self._species_threshold_refine_latched.get(
                    symbol, cfg_species.bound_zero_tail_l_max
                )
            )
            result_species["mixture_threshold_refine_cont_rmax_mult"] = float(
                cfg_species.rmax_mult if refine_latched or refine_retry_selected
                else cfg_species.cont_rmax_mult
            )
            result_species["mixture_threshold_b3_a_only_retry_attempted"] = bool(
                tail_retry_attempted
            )
            result_species["mixture_threshold_b3_a_only_retry_selected"] = bool(
                tail_retry_selected
            )
            result_species["mixture_threshold_b3_a_only_retry_initial_reasons"] = tuple(
                tail_probe_reasons
            )
            result_species["mixture_threshold_b3_a_only_retry_reasons"] = tuple(
                tail_retry_reasons
            )
            result_species["mixture_threshold_b3_a_only_retry_role"] = (
                "root_surrogate"
                if tail_retry_selected and tail_retry_is_root_surrogate
                else ("model_recovery" if tail_retry_selected else "none")
            )
            result_species["mixture_requested_b3_tail_model"] = str(
                requested_tail_model
            )
            result_species["mixture_threshold_b3_tail_meta_source"] = str(
                tail_probe_meta_source
            )
            full_results[idx] = result_species
            # A root surrogate is deliberately kept out of both requested-model
            # caches.  Reusing its A-only density or potential as if it were a
            # converged full-B3 state would silently change the physical model
            # at later theta values and during the final production rerun.
            if not (
                tail_retry_selected
                and tail_retry_is_root_surrogate
            ):
                self._store_species_result(
                    symbol=self.symbols[idx],
                    r_ws_bohr=float(r_ws_species[idx]),
                    result=dict(result_species),
                )
                self._update_species_init_cache(
                    symbol=self.symbols[idx],
                    r_ws_bohr=float(r_ws_species[idx]),
                    result=dict(result_species),
                )

        display.close()
        full_results = [dict(aa) for aa in full_results if aa is not None]

        mu_values = np.zeros(len(self.elements), dtype=float)
        for idx, result_species in enumerate(full_results):
            mu_values[idx] = float(result_species["mu"])

        residual = mu_values[:-1] - mu_values[-1]
        record = {
            "threshold_refine_generation": self._threshold_refine_generation,
            "theta": theta_arr.copy(),
            "weights": weights.copy(),
            "volumes_bohr3": volumes.copy(),
            "n_i_bohr3": n_i_species.copy(),
            "r_ws_bohr": r_ws_species.copy(),
            "mu_ha": mu_values.copy(),
            "mu_residual_ha": residual.copy(),
            "results": full_results,
            "root_uses_b3_surrogate": bool(
                any(
                    str(result_species.get(
                        "mixture_threshold_b3_a_only_retry_role", ""
                    )).strip().lower() == "root_surrogate"
                    for result_species in full_results
                )
            ),
        }
        point_converged = _record_species_results_are_converged(record)
        species_eligibility = [
            _species_result_eligibility(dict(result_species))
            for result_species in full_results
        ]
        # A failed inner AA solve must be observable to the root controller,
        # but must not become a permanent exact-theta cache hit.  A later
        # revisit can then retry it from a different converged warm start.
        if point_converged:
            self.cache[cache_key] = record

        self._eval_counter += 1
        hist_row: dict[str, Any] = {
            "iter": int(self._eval_counter),
            "elapsed_s": perf_counter() - started,
            "species_solves": self._species_result_cache_misses - solves_before,
            "threshold_refine_generation": self._threshold_refine_generation,
            "theta_norm": float(np.linalg.norm(theta_arr)),
            "mu_span_ha": float(np.max(mu_values) - np.min(mu_values)),
            "root_eligible": bool(point_converged),
            "root_uses_b3_surrogate": bool(
                record.get("root_uses_b3_surrogate", False)
            ),
        }
        for idx, symbol in enumerate(self.symbols):
            result_species = full_results[idx]
            stage1_hist = list(result_species.get("stage1_history", []))
            stage2_hist = list(result_species.get("history", []))
            hist_row[f"weight_{symbol}"] = float(weights[idx])
            hist_row[f"volume_{symbol}_bohr3"] = float(volumes[idx])
            hist_row[f"r_ws_{symbol}_bohr"] = float(r_ws_species[idx])
            hist_row[f"mu_{symbol}_ha"] = float(mu_values[idx])
            hist_row[f"zbar_{symbol}"] = float(result_species.get("zbar", np.nan))
            hist_row[f"stage1_converged_{symbol}"] = bool(result_species.get("stage1_converged", False))
            hist_row[f"stage2_converged_{symbol}"] = bool(result_species.get("stage2_converged", False))
            hist_row[f"root_eligible_{symbol}"] = bool(species_eligibility[idx][0])
            hist_row[f"root_ineligible_reasons_{symbol}"] = ",".join(species_eligibility[idx][1])
            hist_row[f"threshold_cold_retry_attempted_{symbol}"] = bool(
                result_species.get("mixture_threshold_cold_retry_attempted", False)
            )
            hist_row[f"threshold_cold_retry_selected_{symbol}"] = bool(
                result_species.get("mixture_threshold_cold_retry_selected", False)
            )
            hist_row[f"threshold_refine_retry_attempted_{symbol}"] = bool(
                result_species.get("mixture_threshold_refine_retry_attempted", False)
            )
            hist_row[f"threshold_refine_retry_selected_{symbol}"] = bool(
                result_species.get("mixture_threshold_refine_retry_selected", False)
            )
            hist_row[f"threshold_b3_a_only_retry_attempted_{symbol}"] = bool(
                result_species.get(
                    "mixture_threshold_b3_a_only_retry_attempted", False
                )
            )
            hist_row[f"threshold_b3_a_only_retry_selected_{symbol}"] = bool(
                result_species.get(
                    "mixture_threshold_b3_a_only_retry_selected", False
                )
            )
            hist_row[f"stage1_iters_{symbol}"] = int(result_species.get("stage1_iters", 0))
            hist_row[f"stage2_iters_{symbol}"] = int(result_species.get("stage2_iters", 0))
            hist_row[f"stage1_err_{symbol}"] = float(stage1_hist[-1].get("err", np.nan)) if stage1_hist else np.nan
            hist_row[f"stage2_err_{symbol}"] = float(stage2_hist[-1].get("err", np.nan)) if stage2_hist else np.nan
            if idx < len(self.symbols) - 1:
                hist_row[f"dmu_{symbol}_{self.symbols[-1]}_ha"] = float(residual[idx])
        self.history.append(hist_row)

        if (
            self.cfg.show_progress
            or self.cfg.show_mu_progress
            or self.cfg.debug
            or self.cfg.verbose
        ):
            # A converged SCF may still be excluded from the common-mu solve.
            scf_flags = [
                aa.get("stage2_converged", aa.get("converged"))
                for aa in full_results
            ]
            n_converged = sum(bool(flag) for flag in scf_flags)
            aa_status = f"{n_converged}/{len(scf_flags)}"
            if any(flag is None for flag in scf_flags):
                aa_status = "unknown"
            if not (self.cfg.debug or self.cfg.verbose):
                if self._eval_counter == 1 and progress is None:
                    print(
                        f"  {'Trial':>5}  {'max|dmu| [Ha]':>13}  "
                        f"{'AA converged':>12}  {'AA calls':>8}  {'Wall [s]':>8}"
                    )
                notes = []
                for symbol, flag, (eligible, reasons) in zip(
                    self.symbols, scf_flags, species_eligibility, strict=True
                ):
                    if flag is None:
                        notes.append(f"SCF unknown={symbol}")
                    if not eligible:
                        reason = ", ".join(reasons).replace("_", " ")
                        notes.append(f"excluded={symbol} ({reason})")
                error = float(np.max(np.abs(residual)))
                calls = hist_row["species_solves"]
                elapsed = hist_row["elapsed_s"]
                if progress is None:
                    summary = (
                        f"  {self._eval_counter:5d}  {error:13.3e}  "
                        f"{aa_status:>12}  {calls:8d}  {elapsed:8.2f}"
                    )
                else:
                    summary = (
                        f"[mixture] Trial {self._eval_counter} | "
                        f"max|dmu|={error:.3e} Ha"
                        f" | AA converged={aa_status} | calls={calls} | {elapsed:.2f} s"
                    )
                print(summary + "".join(f"  {note}" for note in notes), flush=True)
                return record
            theta_txt = "[" + ", ".join(f"{float(val):.6f}" for val in theta_arr) + "]"
            mu_txt = "  ".join(
                f"mu_{symbol}={float(mu_values[idx]):.6f} Ha" for idx, symbol in enumerate(self.symbols)
            )
            dmu_txt = "  ".join(
                f"dmu_{self.symbols[idx]}_{self.symbols[-1]}={float(residual[idx]):.3e} Ha"
                for idx in range(len(self.symbols) - 1)
            )
            rws_txt = "  ".join(
                f"Rws_{symbol}={float(r_ws_species[idx]):.6f} Bohr" for idx, symbol in enumerate(self.symbols)
            )
            print(
                "[mixture] "
                f"iter={int(self._eval_counter)}  "
                f"AA converged={aa_status}  "
                f"theta={theta_txt}  "
                f"theta_norm={float(np.linalg.norm(theta_arr)):.6f}  "
                f"mu_span={float(np.max(mu_values) - np.min(mu_values)):.3e} Ha  "
                f"{dmu_txt}  "
                f"{mu_txt}  "
                f"{rws_txt}"
            )
            for idx, symbol in enumerate(self.symbols):
                result_species = full_results[idx]
                stage1_hist = list(result_species.get("stage1_history", []))
                stage2_hist = list(result_species.get("history", []))
                stage1_err = float(stage1_hist[-1].get("err", np.nan)) if stage1_hist else np.nan
                stage2_err = float(stage2_hist[-1].get("err", np.nan)) if stage2_hist else np.nan
                cold_retry_txt = ""
                if bool(
                    result_species.get("mixture_threshold_cold_retry_attempted", False)
                ):
                    retry_state = (
                        "selected"
                        if bool(
                            result_species.get(
                                "mixture_threshold_cold_retry_selected", False
                            )
                        )
                        else "failed"
                    )
                    cold_retry_txt = f"  threshold_cold_retry={retry_state}"
                refine_retry_txt = ""
                if bool(
                    result_species.get(
                        "mixture_threshold_refine_retry_attempted", False
                    )
                ):
                    retry_state = (
                        "selected"
                        if bool(
                            result_species.get(
                                "mixture_threshold_refine_retry_selected", False
                            )
                        )
                        else "failed"
                    )
                    refine_retry_txt = f"  threshold_refine_retry={retry_state}"
                tail_retry_txt = ""
                if bool(
                    result_species.get(
                        "mixture_threshold_b3_a_only_retry_attempted", False
                    )
                ):
                    retry_state = (
                        "selected"
                        if bool(
                            result_species.get(
                                "mixture_threshold_b3_a_only_retry_selected", False
                            )
                        )
                        else "failed"
                    )
                    retry_role = str(
                        result_species.get(
                            "mixture_threshold_b3_a_only_retry_role", ""
                        )
                    ).strip().lower()
                    retry_label = (
                        "threshold_b3_root_surrogate"
                        if retry_role == "root_surrogate"
                        else "threshold_b3_a_only_retry"
                    )
                    tail_retry_txt = f"  {retry_label}={retry_state}"
                print(
                    "[mixture] "
                    f"  {symbol}: "
                    f"stage1={bool(result_species.get('stage1_converged', False))} "
                    f"(iters={int(result_species.get('stage1_iters', 0))}, err={stage1_err:.3e})  "
                    f"stage2={scf_flags[idx]} "
                    f"(iters={int(result_species.get('stage2_iters', 0))}, err={stage2_err:.3e})  "
                    f"Zbar={float(result_species.get('zbar', np.nan)):.6f}"
                    f"{cold_retry_txt}"
                    f"{refine_retry_txt}"
                    f"{tail_retry_txt}"
                )
            if not point_converged:
                failed_symbols = [
                    f"{self.symbols[idx]}({','.join(reasons)})"
                    for idx, (eligible, reasons) in enumerate(species_eligibility)
                    if not eligible
                ]
                print(
                    "[mixture]   point rejected from common-mu root/surrogate: "
                    "ineligible species=" + ",".join(failed_symbols)
                )
        return record

    def residual(self, theta: np.ndarray) -> np.ndarray:
        """Return the common-chemical-potential mismatch vector."""
        record = self.evaluate(theta)
        residual = np.asarray(record["mu_residual_ha"], dtype=float)
        if not _record_species_results_are_converged(record):
            # scipy root/least-squares helpers must not see a branch value from
            # an unresolved threshold state as a valid residual sample.
            return np.full_like(residual, np.nan, dtype=float)
        return residual


def _mixture_label_from_counts(symbols: list[str], counts: np.ndarray) -> str:
    """Build a compact mixture label such as `C1H2O1` for saved outputs."""
    tokens = []
    for symbol, count in zip(symbols, counts):
        if abs(float(count) - round(float(count))) < 1e-12:
            count_txt = str(int(round(float(count))))
        else:
            count_txt = f"{float(count):.6g}"
        tokens.append(f"{symbol}{count_txt}")
    return "".join(tokens)


def _assemble_species_payload(
    *,
    elements: list[Any],
    counts: np.ndarray,
    fractions: np.ndarray,
    volumes_bohr3: np.ndarray,
    r_ws_bohr: np.ndarray,
    mu_values: np.ndarray,
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert aligned per-species arrays into the public mixture payload."""
    species_payload: list[dict[str, Any]] = []
    for idx, elem in enumerate(elements):
        species_payload.append(
            {
                "element": str(elem.symbol),
                "Z": int(elem.z),
                "atomic_mass": float(elem.atomic_mass),
                "count": float(counts[idx]),
                "x": float(fractions[idx]),
                "volume_bohr3": float(volumes_bohr3[idx]),
                "r_ws_bohr": float(r_ws_bohr[idx]),
                "mu_ha": float(mu_values[idx]),
                "result": results[idx],
            }
        )
    return species_payload


def solve_mixture_full_only(
    cfg: MixtureConfig,
    *,
    species_init_cache: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """
    Solve the multicomponent common-`mu_e` AA problem.

    Parameters
    ----------
    cfg
        Mixture configuration describing the species list, stoichiometry, and
        AA settings.

    Returns
    -------
    dict
        One dictionary containing the converged common chemical potential, the
        resolved per-species ion-sphere volumes, and the final full-only AA
        result for each species.

    Notes
    -----
    The expensive AA work is still performed on the physical per-species
    ion-sphere volumes. Following the acceleration strategy discussed by
    Starrett et al. (2014), the outer closure is handled by tabulating
    `mu_e^i(V_i)` for each species, solving the remaining scalar common-`mu_e`
    volume constraint, and then refining that surrogate with real AA solves.
    """
    evaluator = _MixtureEvaluator(cfg, species_init_cache=species_init_cache)
    try:
        if cfg.show_progress or cfg.show_mu_progress or cfg.debug or cfg.verbose:
            print(
                "[mixture] Common chemical potential | "
                f"reference={evaluator.symbols[-1]} | tolerance={cfg.mu_e_tol:.3e} Ha",
                flush=True,
            )
        explicit_init = None
        if cfg.volume_weights_init is not None:
            explicit_init = _normalize_positive_weights(np.asarray(cfg.volume_weights_init, dtype=float))
        # An explicit warm-start should bias the outer closure locally even when
        # no species-potential cache is available. The AA potential cache and
        # the mixture-weight seed strategy are independent accelerators.
        prefer_local_seeds = explicit_init is not None

        seed_weights = _initial_weight_guesses(
            fractions=evaluator.x,
            elements=evaluator.elements,
            explicit=explicit_init,
            local_only=bool(prefer_local_seeds),
        )
        seed_keys_seen = {tuple(np.round(np.asarray(seed, dtype=float), 10)) for seed in seed_weights}
        n_species = len(evaluator.elements)
        is_binary = n_species == 2
        if not is_binary:
            # Two points per species suffice for an initial local slope. Try
            # it before compressing or dilating a light species at wide seeds.
            n_seed_target = min(len(seed_weights), 2)
        elif prefer_local_seeds:
            n_seed_target = len(seed_weights)
        else:
            n_seed_target = min(len(seed_weights), 4)
        species_samples: list[list[tuple[float, float, float]]] = [[] for _ in range(n_species)]
        best_residual_max = np.inf
        best_final = None
        tol = float(cfg.mu_e_tol)
        surrogate_iters = 0
        table_newton_steps = 0
        surrogate_points: set[tuple[int, tuple[float, ...]]] = set()
        seed_eval_count = 0
        root_method = "tabulated_mu_brentq"
        root_message = "Converged via tabulated mu(V) common-mu closure."
        bracket_found = False
        bracket_interval: tuple[float, float] | None = None
        reported_bracket_interval: tuple[float, float] | None = None
        primary_root_maxfev = int(cfg.root_maxfev)
        observed_binary_points: list[tuple[float, float]] = []
        invalid_binary_points: list[tuple[float, float]] = []
        local_refinement_tolerances: list[float] = []
        local_refinement_nfev: list[int] = []
        local_refinement_residuals: list[float] = []
        sample_generation = 0
        representation_restarts = 0
        seed_recovery_evaluations = 0

        class _RootRepresentationChanged(Exception):
            """Discard scipy's private function values after an AA basis change."""

            def __init__(self, interval: tuple[float, float]) -> None:
                self.interval = interval

        class _LocalRepresentationChanged(Exception):
            """Restart local refinement after a change of AA spectrum."""

        def _primary_method_budget_exhausted() -> bool:
            return len(evaluator.history) >= primary_root_maxfev

        def _update_observed_binary_bracket() -> None:
            nonlocal bracket_found, bracket_interval, reported_bracket_interval
            if not is_binary or len(observed_binary_points) < 2:
                return
            points = sorted(observed_binary_points, key=lambda item: float(item[0]))
            bracket_candidates: list[tuple[float, float, float]] = []
            for (theta_l, dmu_l), (theta_r, dmu_r) in zip(points[:-1], points[1:]):
                if not (np.isfinite(dmu_l) and np.isfinite(dmu_r)):
                    continue
                if dmu_l == 0.0:
                    bracket_candidates.append((0.0, float(theta_l), float(theta_l)))
                    continue
                if dmu_r == 0.0:
                    bracket_candidates.append((0.0, float(theta_r), float(theta_r)))
                    continue
                if np.signbit(dmu_l) == np.signbit(dmu_r):
                    continue
                quality = max(abs(float(dmu_l)), abs(float(dmu_r)))
                bracket_candidates.append((float(quality), float(theta_l), float(theta_r)))
            if len(bracket_candidates) == 0:
                return
            _, theta_l_best, theta_r_best = min(bracket_candidates, key=lambda item: float(item[0]))
            bracket_found = True
            bracket_interval = (float(theta_l_best), float(theta_r_best))
            if (cfg.show_mu_progress or cfg.verbose) and reported_bracket_interval != bracket_interval:
                reported_bracket_interval = bracket_interval
                print(
                    "[mixture] "
                    f"observed binary sign-change bracket: theta in [{float(theta_l_best):.6f}, "
                    f"{float(theta_r_best):.6f}]"
                )

        def _refine_observed_binary_bracket() -> bool:
            nonlocal root_method, root_message
            if not (is_binary and bracket_found and bracket_interval is not None):
                return False

            theta_l = float(bracket_interval[0])
            theta_r = float(bracket_interval[1])
            bracket_budget = int(cfg.root_brent_maxiter)
            brent_generation = sample_generation

            class _ResidualToleranceReached(Exception):
                """Stop scipy's theta-root refinement once the physical dmu target is met."""

            class _InvalidInnerAASolve(Exception):
                """Mark a theta point whose inner AA state is not root-eligible."""

                def __init__(self, theta: float, residual: float) -> None:
                    super().__init__(float(theta), float(residual))
                    self.theta = float(theta)
                    self.residual = float(residual)

            def _f(theta_val: float) -> float:
                record = evaluator.evaluate(np.asarray([float(theta_val)], dtype=float))
                residual_val = float(
                    np.asarray(record["mu_residual_ha"], dtype=float).reshape(-1)[0]
                )
                # Brent's tolerance applies to theta. Retain each AA evaluation
                # that meets the chemical-potential tolerance, including when
                # the search later reaches its iteration limit.
                residual_max_here = _consider(record)
                if sample_generation != brent_generation:
                    # Clearing our sample table cannot clear Brent's internal
                    # endpoints/interpolation history. Never give that running
                    # invocation a residual from a different spectral setup.
                    raise _RootRepresentationChanged((theta_l, theta_r))
                if not np.isfinite(residual_max_here):
                    # Returning the raw dmu here would allow brentq to treat an
                    # unconverged/discontinuous inner-AA branch as a physical
                    # function value.  In particular, a pressure-ionization
                    # state flip can then masquerade as a common-mu root.
                    raise _InvalidInnerAASolve(float(theta_val), residual_val)
                if residual_max_here <= tol:
                    raise _ResidualToleranceReached
                return residual_val

            def _recover_valid_subbracket(
                invalid_point: _InvalidInnerAASolve,
            ) -> tuple[float, float] | None:
                """Find a same-valid-component sign bracket beside one AA gap.

                A pressure-ionization interval can contain a narrow set of
                theta values for which the orbital AA representation is not
                numerically trustworthy.  Such values must never be returned
                to Brent as function samples, but the common-mu root can still
                lie on a valid component immediately beside that interval.

                Starting very close to the failed point avoids spending a
                sequence of expensive midpoint solves across the full bracket.
                Once a valid point is found, bisection toward the invalid edge
                either produces a sign change entirely between valid samples
                or proves no such local subbracket within the bounded budget.
                The invalid raw residual is used only to choose which side to
                inspect first; it is never registered as physical data.
                """
                endpoint_values: list[tuple[float, float]] = []
                for endpoint in (theta_l, theta_r):
                    try:
                        endpoint_values.append((float(endpoint), float(_f(endpoint))))
                    except _InvalidInnerAASolve:
                        continue

                raw_bad = float(invalid_point.residual)
                if np.isfinite(raw_bad) and raw_bad != 0.0:
                    endpoint_values.sort(
                        key=lambda item: (
                            np.signbit(float(item[1])) == np.signbit(raw_bad),
                            abs(float(item[0]) - float(invalid_point.theta)),
                        )
                    )
                else:
                    endpoint_values.sort(
                        key=lambda item: abs(
                            float(item[0]) - float(invalid_point.theta)
                        )
                    )

                # Give both sides of the invalid interval enough probes.  Four
                # valid-side bisections left the Te=23 CH2 root one sample
                # short: the last accepted point had |dmu|=1.45e-4 Ha, while
                # the next safe midpoint reaches the 1e-4 Ha target.  The
                # allowance is still bounded and is used only after an inner
                # AA failure inside an already observed sign bracket.
                attempts_left = max(8, min(2 * int(bracket_budget), 24))
                for endpoint, endpoint_value in endpoint_values:
                    if attempts_left <= 0:
                        break
                    invalid_edge = float(invalid_point.theta)
                    valid_edge = float(endpoint)
                    valid_value = float(endpoint_value)
                    first_valid_found = False
                    for fraction in (
                        1.0 / 64.0,
                        1.0 / 32.0,
                        1.0 / 16.0,
                        1.0 / 8.0,
                        1.0 / 4.0,
                        1.0 / 2.0,
                    ):
                        if attempts_left <= 0:
                            break
                        trial = float(
                            invalid_point.theta
                            + fraction * (float(endpoint) - invalid_point.theta)
                        )
                        attempts_left -= 1
                        try:
                            trial_value = float(_f(trial))
                        except _InvalidInnerAASolve:
                            invalid_edge = float(trial)
                            continue
                        if np.signbit(trial_value) != np.signbit(valid_value):
                            return tuple(sorted((float(trial), float(valid_edge))))
                        valid_edge = float(trial)
                        valid_value = float(trial_value)
                        first_valid_found = True
                        break

                    if not first_valid_found:
                        continue

                    # Approach the last invalid point from the valid side.
                    # Consecutive valid samples with opposite signs define a
                    # Brent bracket without ever using the invalid residual.
                    for _ in range(8):
                        if attempts_left <= 0:
                            break
                        trial = 0.5 * (float(invalid_edge) + float(valid_edge))
                        attempts_left -= 1
                        try:
                            trial_value = float(_f(trial))
                        except _InvalidInnerAASolve:
                            invalid_edge = float(trial)
                            continue
                        if np.signbit(trial_value) != np.signbit(valid_value):
                            return tuple(sorted((float(trial), float(valid_edge))))
                        valid_edge = float(trial)
                        valid_value = float(trial_value)
                return None

            try:
                theta_star = float(
                    brentq(
                        _f,
                        theta_l,
                        theta_r,
                        xtol=min(float(cfg.root_tol), 1.0e-6),
                        rtol=min(float(cfg.root_tol), 1.0e-6),
                        maxiter=int(bracket_budget),
                    )
                )
            except _RootRepresentationChanged:
                raise
            except _ResidualToleranceReached:
                root_method = "binary_observed_bracket_mu_tolerance"
                root_message = (
                    "Converged inside the observed binary bracket after the true common-mu "
                    "residual reached mu_e_tol."
                )
                return True
            except _InvalidInnerAASolve as invalid_point:
                try:
                    recovered_interval = _recover_valid_subbracket(invalid_point)
                except _ResidualToleranceReached:
                    root_method = "binary_invalid_gap_mu_tolerance"
                    root_message = (
                        "Converged on a valid AA component beside a pressure-ionization "
                        "gap after the true common-mu residual reached mu_e_tol."
                    )
                    return True
                if recovered_interval is None:
                    root_method = "binary_observed_bracket_inner_aa_failed"
                    root_message = (
                        "The observed sign-change bracket crosses a point where at least "
                        "one species AA solve is not root-eligible. The invalid dmu was "
                        "excluded, and the bounded adjacent-component search found no "
                        "all-valid sign subbracket."
                    )
                    return False
                try:
                    theta_star = float(
                        brentq(
                            _f,
                            float(recovered_interval[0]),
                            float(recovered_interval[1]),
                            xtol=min(float(cfg.root_tol), 1.0e-6),
                            rtol=min(float(cfg.root_tol), 1.0e-6),
                            maxiter=int(bracket_budget),
                        )
                    )
                except _ResidualToleranceReached:
                    root_method = "binary_invalid_gap_mu_tolerance"
                    root_message = (
                        "Converged in an all-valid subbracket beside a pressure-ionization "
                        "gap after the true common-mu residual reached mu_e_tol."
                    )
                    return True
                except _InvalidInnerAASolve:
                    root_method = "binary_observed_bracket_inner_aa_failed"
                    root_message = (
                        "A second non-root-eligible AA point occurred inside the recovered "
                        "subbracket; no invalid residual was passed to Brent."
                    )
                    return False
                root_method = "binary_invalid_gap_brentq"
                root_message = (
                    "Converged via Brent on an all-valid sign subbracket adjacent to an "
                    "excluded pressure-ionization interval."
                )
                _consider(evaluator.evaluate(np.asarray([theta_star], dtype=float)))
                return True
            except (ValueError, RuntimeError) as exc:
                if best_residual_max <= tol:
                    root_method = "binary_observed_bracket_mu_tolerance"
                    root_message = (
                        "Converged inside the observed binary bracket after the true common-mu "
                        "residual reached mu_e_tol."
                    )
                    return True
                root_method = "binary_observed_bracket_brentq_failed"
                root_message = (
                    "The binary observed-bracket solve failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                return False
            root_method = "binary_observed_bracket_brentq"
            root_message = (
                "Converged via brentq on one sign-change interval observed directly during the primary binary solve."
            )
            _consider(evaluator.evaluate(np.asarray([theta_star], dtype=float)))
            return True

        def _consider(record: dict[str, Any]) -> float:
            nonlocal best_final, best_residual_max
            nonlocal sample_generation, bracket_found, bracket_interval
            nonlocal reported_bracket_interval
            generation = int(record.get("threshold_refine_generation", 0))
            if generation != sample_generation:
                # Interpolation and Brent brackets must refer to one spectral
                # setup, not a mix of pre- and post-refinement chemical potentials.
                for samples in species_samples:
                    samples.clear()
                observed_binary_points.clear()
                invalid_binary_points.clear()
                best_final, best_residual_max = None, np.inf
                bracket_found, bracket_interval = False, None
                reported_bracket_interval = None
                sample_generation = generation
            residual_try = np.asarray(record["mu_residual_ha"], dtype=float)
            residual_max = float(np.max(np.abs(residual_try)))
            if not is_binary:
                # The AA volumes are coupled, but each mu_i(V_i) sample is
                # independent. Keep eligible siblings of a rejected AA solve.
                _record_species_samples(species_samples, record)
            if not _record_species_results_are_converged(record):
                # Failed inner-AA states are neither root candidates nor valid
                # samples of mu_i(V_i).  Feeding one into the surrogate can
                # steer later evaluations toward a numerical branch jump.
                #
                # For a binary mixture retain the coordinate and raw residual
                # in a separate search-direction-only list.  The raw value is
                # never admitted to the bracket, surrogate, or best state.  It
                # merely identifies which edge of an unresolved interval
                # deserves additional converged probes.
                if is_binary and residual_try.size == 1:
                    theta_scalar = float(
                        np.asarray(record["theta"], dtype=float).reshape(-1)[0]
                    )
                    dmu_scalar = float(residual_try[0])
                    if np.isfinite(theta_scalar) and np.isfinite(dmu_scalar):
                        invalid_binary_points.append((theta_scalar, dmu_scalar))
                return np.inf
            if is_binary:
                _record_species_samples(species_samples, record)
            if is_binary and residual_try.size == 1:
                theta_scalar = float(np.asarray(record["theta"], dtype=float).reshape(-1)[0])
                dmu_scalar = float(residual_try[0])
                if np.isfinite(theta_scalar) and np.isfinite(dmu_scalar):
                    observed_binary_points.append((theta_scalar, dmu_scalar))
                    _update_observed_binary_bracket()
            if residual_max < best_residual_max:
                best_residual_max = residual_max
                best_final = record
            return residual_max

        def _consider_primary(record: dict[str, Any]) -> float:
            """Revalidate nearby old coordinates before spending further seeds.

            A seed can recover the AA spectrum after a promising point was
            already sampled. Its old chemical potentials are still discarded
            by _consider; only its coordinate survives as a search hint. The
            evaluator recomputes changed species there, while unchanged-species
            exact-radius cache entries remain usable. Brent keeps its separate
            representation-change restart path below.
            """
            nonlocal seed_eval_count, seed_recovery_evaluations
            if not is_binary:
                return _consider(record)

            pending_coordinates: list[float] = []
            while True:
                previous_generation = sample_generation
                previous_coordinates = [theta for theta, _ in observed_binary_points]
                _consider(record)
                if sample_generation != previous_generation:
                    theta_current = float(np.asarray(record["theta"]).reshape(-1)[0])
                    # Keep no old residuals, even for hint ranking. Nearby old
                    # points are cheap potential bracket partners on the new
                    # setup; any remaining original seeds are the fallback.
                    pending_coordinates = sorted(
                        dict.fromkeys(previous_coordinates + pending_coordinates),
                        key=lambda theta: abs(theta - theta_current),
                    )

                # Refreshes consume the existing primary AA-evaluation budget.
                # Also cap attempts across generations, so even cache revisits
                # or repeated representation changes cannot cycle indefinitely.
                if (
                    best_residual_max <= tol
                    or bracket_found
                    or _primary_method_budget_exhausted()
                    or seed_recovery_evaluations >= primary_root_maxfev
                ):
                    break
                current_keys = {
                    round(theta, int(cfg.cache_round_digits))
                    for theta, _ in observed_binary_points + invalid_binary_points
                }
                pending_coordinates = [
                    theta for theta in pending_coordinates
                    if round(theta, int(cfg.cache_round_digits)) not in current_keys
                ]
                if not pending_coordinates:
                    break
                coordinate = pending_coordinates.pop(0)
                seed_recovery_evaluations += 1
                seed_eval_count += 1
                record = evaluator.evaluate(np.asarray([coordinate], dtype=float))
            return best_residual_max

        def _probe_binary_invalid_edges() -> bool:
            """Probe toward rejected binary AA points using only valid values.

            A common-mu root can lie between the nearest valid seed and a seed
            whose inner AA calculation failed.  The rejected residual must
            not be passed to Brent, but abandoning the whole interval can miss
            a regular root on its valid side.  Coordinate bisection supplies
            progressively warmer starts and either finds an all-valid sign
            bracket/root or resolves the edge without treating a failed AA
            value as physical.
            """
            nonlocal root_method, root_message
            if (
                not is_binary
                or bracket_found
                or not observed_binary_points
                or not invalid_binary_points
            ):
                return False

            # Prefer the nearest valid/invalid pair whose residual signs
            # differ.  The invalid sign selects a direction only; convergence
            # and bracketing below are decided exclusively by eligible points.
            candidates: list[
                tuple[float, float, float, float, float]
            ] = []
            for theta_valid, dmu_valid in observed_binary_points:
                for theta_invalid, dmu_invalid in invalid_binary_points:
                    if (
                        not np.isfinite(dmu_valid)
                        or not np.isfinite(dmu_invalid)
                        or dmu_valid == 0.0
                        or dmu_invalid == 0.0
                        or np.signbit(dmu_valid) == np.signbit(dmu_invalid)
                    ):
                        continue
                    distance = abs(float(theta_invalid) - float(theta_valid))
                    if distance <= 1.0e-12:
                        continue
                    candidates.append(
                        (
                            float(distance),
                            float(theta_valid),
                            float(dmu_valid),
                            float(theta_invalid),
                            float(dmu_invalid),
                        )
                    )
            candidates.sort(key=lambda item: item[0])
            if not candidates:
                return False

            attempted = False
            probed_theta: set[float] = set()
            for _, theta_valid, dmu_valid, theta_invalid, _ in candidates:
                while (
                    best_residual_max > tol
                    and not bracket_found
                    and not _primary_method_budget_exhausted()
                ):
                    theta_trial = 0.5 * (
                        float(theta_valid) + float(theta_invalid)
                    )
                    key = round(float(theta_trial), 12)
                    if (
                        key in probed_theta
                        or abs(float(theta_invalid) - float(theta_valid))
                        <= max(float(cfg.root_tol), 1.0e-8)
                    ):
                        break
                    probed_theta.add(key)
                    attempted = True
                    record = evaluator.evaluate(
                        np.asarray([float(theta_trial)], dtype=float)
                    )
                    residual_here = _consider(record)
                    if not np.isfinite(residual_here):
                        theta_invalid = float(theta_trial)
                        continue
                    if residual_here <= tol:
                        root_method = "binary_invalid_edge_mu_tolerance"
                        root_message = (
                            "Converged while probing the valid side of an "
                            "excluded inner-AA interval; no rejected residual "
                            "was used as a physical root value."
                        )
                        return True

                    dmu_here = float(
                        np.asarray(
                            record["mu_residual_ha"], dtype=float
                        ).reshape(-1)[0]
                    )
                    if np.signbit(dmu_here) != np.signbit(dmu_valid):
                        # _consider has already registered both eligible
                        # endpoints and updated the observed bracket.
                        return True
                    theta_valid = float(theta_trial)
                    dmu_valid = float(dmu_here)

                if best_residual_max <= tol or bracket_found:
                    return True
            return attempted

        def _theta_from_local_tables() -> np.ndarray | None:
            if is_binary or best_final is None:
                return None
            jacobian = _tabulated_theta_jacobian(
                species_samples, best_final["weights"], best_final["volumes_bohr3"]
            )
            if jacobian is None:
                return None
            try:
                step = np.linalg.solve(jacobian, -best_final["mu_residual_ha"])
            except np.linalg.LinAlgError:
                return None
            scale = min(1.0, 0.20 / max(np.linalg.norm(step, ord=np.inf), 1.0e-12))
            return best_final["theta"] + scale * step

        def _theta_from_surrogate() -> np.ndarray | None:
            try:
                _, volumes = _surrogate_common_mu(
                    species_samples,
                    fractions=evaluator.x,
                    vbar_bohr3=evaluator.vbar_bohr3,
                    xtol=min(float(cfg.root_tol), 0.1 * tol),
                    rtol=4.0 * np.finfo(float).eps,
                )
            except RuntimeError:
                return None
            weights = _volumes_to_weights(
                volumes, fractions=evaluator.x, vbar_bohr3=evaluator.vbar_bohr3
            )
            return _weights_to_theta(weights)

        def _run_surrogate_refine() -> None:
            nonlocal surrogate_iters, table_newton_steps

            def _fresh_key(theta: np.ndarray | None) -> tuple[float, ...] | None:
                if theta is None or not np.all(np.isfinite(theta)):
                    return None
                key = tuple(np.round(theta, cfg.cache_round_digits))
                if (
                    key in evaluator.cache
                    or (sample_generation, key) in surrogate_points
                ):
                    return None
                return key

            prefer_local_step = False
            while (
                best_residual_max > tol
                and not (is_binary and bracket_found)
                and not _primary_method_budget_exhausted()
            ):
                methods = (_theta_from_surrogate, _theta_from_local_tables)
                if prefer_local_step:
                    methods = methods[::-1]
                for propose in methods:
                    theta_try = propose()
                    key = _fresh_key(theta_try)
                    if theta_try is not None and key is not None:
                        break
                else:
                    break
                surrogate_points.add((sample_generation, key))
                surrogate_iters += 1
                use_local_tables = propose is _theta_from_local_tables
                table_newton_steps += int(use_local_tables)
                previous_best = best_residual_max
                generation = sample_generation
                _consider_primary(evaluator.evaluate(theta_try))
                # Continue a productive model. If the measured residual stalls,
                # try the other model with the new samples before reseeding.
                stalled = (
                    not is_binary
                    and generation == sample_generation
                    and best_residual_max >= max(tol, 0.98 * previous_best)
                )
                if stalled and (use_local_tables != prefer_local_step):
                    break
                prefer_local_step = (
                    not use_local_tables if stalled else use_local_tables
                )

        for seed in seed_weights[:n_seed_target]:
            if _primary_method_budget_exhausted():
                break
            seed_eval_count += 1
            residual_max = _consider_primary(evaluator.evaluate(_weights_to_theta(seed)))
            if residual_max <= tol or (is_binary and bracket_found):
                break

        seed_cursor = n_seed_target
        while (
            best_residual_max > tol
            and not _primary_method_budget_exhausted()
            and not (is_binary and bracket_found)
        ):
            _run_surrogate_refine()
            if (
                best_residual_max <= tol or (is_binary and bracket_found)
                or _primary_method_budget_exhausted()
            ):
                break
            if seed_cursor >= len(seed_weights):
                break
            seed_eval_count += 1
            _consider_primary(evaluator.evaluate(_weights_to_theta(seed_weights[seed_cursor])))
            seed_cursor += 1

        # An explicit binary warm start deliberately begins with a narrow
        # theta neighborhood.  That neighborhood is an accelerator, not a
        # promise that the common-mu root lies inside it.  If all local points
        # have the same residual sign, spend the remaining *existing* budget
        # on the broader physical seeds before declaring failure.  Previously
        # this fallback was available only for N>2 mixtures, so a binary solve
        # could stop after five local evaluations even when root_maxfev was
        # larger and a sign change existed at one of the global seeds.
        if (
            best_residual_max > tol
            and is_binary
            and prefer_local_seeds
            and not bracket_found
            and not _primary_method_budget_exhausted()
        ):
            global_seed_weights = _initial_weight_guesses(
                fractions=evaluator.x,
                elements=evaluator.elements,
                explicit=explicit_init,
                local_only=False,
            )
            for seed in global_seed_weights:
                if _primary_method_budget_exhausted():
                    break
                seed_key = tuple(np.round(np.asarray(seed, dtype=float), 10))
                if seed_key in seed_keys_seen:
                    continue
                seed_keys_seen.add(seed_key)
                seed_eval_count += 1
                residual_max = _consider_primary(evaluator.evaluate(_weights_to_theta(seed)))
                if residual_max <= tol or bracket_found:
                    break

        if (
            best_residual_max > tol
            and is_binary
            and not bracket_found
            and not _primary_method_budget_exhausted()
        ):
            _probe_binary_invalid_edges()

        if best_residual_max > tol and is_binary and bracket_found and bracket_interval is not None:
            # Spectral recovery changes the numerical function mu_i(V_i).
            # Revalidate coordinates, not old residuals, before starting a new
            # Brent call. Bound recovery/rebracketing work independently of the
            # ordinary Brent iteration budget; an unresolved search still fails.
            refresh_evaluations = 0
            while best_residual_max > tol and bracket_found:
                try:
                    _refine_observed_binary_bracket()
                    break
                except _RootRepresentationChanged as changed:
                    representation_restarts += 1
                    root_method = "binary_representation_rebracket_failed"
                    root_message = (
                        "AA spectral recovery invalidated the running Brent bracket; "
                        "no current-representation root was found within the rebracketing budget."
                    )
                    if best_residual_max <= tol:
                        root_method = "binary_representation_mu_tolerance"
                        root_message = "Converged on the recovered AA representation."
                        break
                    if representation_restarts > int(cfg.root_brent_maxiter):
                        break
                    # First revisit the original endpoints. If the refined
                    # function no longer brackets there, try the physical seeds.
                    coordinates = list(changed.interval) + [
                        float(_weights_to_theta(seed)[0])
                        for seed in _initial_weight_guesses(
                            fractions=evaluator.x, elements=evaluator.elements,
                            explicit=explicit_init, local_only=False,
                        )
                    ]
                    for coordinate in dict.fromkeys(coordinates):
                        if refresh_evaluations >= int(cfg.root_maxfev):
                            break
                        refresh_evaluations += 1
                        _consider(evaluator.evaluate(np.asarray([coordinate])))
                        if best_residual_max <= tol or bracket_found:
                            break
                    if best_residual_max <= tol:
                        root_method = "binary_representation_mu_tolerance"
                        root_message = "Converged after revalidating the recovered AA representation."
                        break
                    if not bracket_found:
                        break

        if best_residual_max > tol and prefer_local_seeds and not is_binary:
            global_seed_weights = _initial_weight_guesses(
                fractions=evaluator.x,
                elements=evaluator.elements,
                explicit=explicit_init,
                local_only=False,
            )
            for seed in global_seed_weights:
                if _primary_method_budget_exhausted():
                    break
                seed_key = tuple(np.round(np.asarray(seed, dtype=float), 10))
                if seed_key in seed_keys_seen:
                    continue
                seed_keys_seen.add(seed_key)
                seed_eval_count += 1
                residual_max = _consider(evaluator.evaluate(_weights_to_theta(seed)))
                if residual_max <= tol:
                    break
                _run_surrogate_refine()
                if best_residual_max <= tol:
                    break

        if best_residual_max > tol and best_final is not None and not is_binary:
            # A multicomponent least-squares solver can satisfy its numerical
            # step/gradient criterion before the physical dmu target.  Refine
            # only such an otherwise valid best state, one decade at a time.
            # Easy mixtures pay no extra cost because this block is skipped as
            # soon as mu_e_tol is reached.  The evaluator caches every AA point
            # and supplies nearby converged potentials as continuation seeds.
            local_tolerances = _adaptive_local_root_tolerances(cfg.root_tol)
            for local_tol in local_tolerances or (cfg.root_tol,):
                if best_final is None:
                    break
                theta_center = np.asarray(best_final["theta"], dtype=float)
                nfev_before = len(evaluator.history)
                local_generation = sample_generation

                def _local_residual(theta: np.ndarray) -> np.ndarray:
                    record = evaluator.evaluate(theta)
                    residual_max = _consider(record)
                    if sample_generation != local_generation:
                        raise _LocalRepresentationChanged
                    residual = np.asarray(record["mu_residual_ha"], dtype=float)
                    if not np.isfinite(residual_max):
                        return np.full_like(residual, np.nan)
                    return residual

                def _local_jacobian(theta: np.ndarray) -> np.ndarray | None:
                    weights = _theta_to_weights(theta)
                    volumes = weights * evaluator.vbar_bohr3 / evaluator.x
                    return _tabulated_theta_jacobian(
                        species_samples, weights, volumes
                    )

                try:
                    _local_theta_refine(
                        evaluator,
                        theta_init=theta_center,
                        root_tol=float(local_tol),
                        max_nfev=max(2 * n_species + 1, min(primary_root_maxfev, 12)),
                        residual_tol=tol,
                        evaluate_residual=_local_residual,
                        jacobian=_local_jacobian,
                    )
                except _LocalRepresentationChanged:
                    pass
                local_refinement_tolerances.append(float(local_tol))
                local_refinement_nfev.append(
                    int(len(evaluator.history) - nfev_before)
                )
                local_refinement_residuals.append(float(best_residual_max))
                if best_residual_max <= tol:
                    root_method = "tabulated_mu_adaptive_local_refine"
                    root_message = (
                        "Converged after decade-wise local theta refinement "
                        "reached the requested common-mu residual tolerance."
                    )
                    break
        if (
            best_residual_max <= tol
            and table_newton_steps
            and root_method == "tabulated_mu_brentq"
        ):
            root_method = "tabulated_mu_with_local_steps"
            root_message = (
                "Converged using per-species mu(V) tables and bounded local steps."
            )
        if best_final is None:
            raise RuntimeError(
                "Multicomponent common-mu solve did not produce any candidate for which "
                "every species AA stage-2 solve converged. Unconverged species results "
                "were excluded from root interpolation and warm-start caches."
            )

        final = best_final
        theta_star = np.asarray(final["theta"], dtype=float)
        residual = np.asarray(final["mu_residual_ha"], dtype=float)
        residual_max = float(np.max(np.abs(residual)))
        root_success = bool(residual_max <= tol)
        if not root_success:
            if is_binary and bracket_found and bracket_interval is not None:
                if root_method not in (
                    "binary_observed_bracket_brentq_budget_exhausted",
                    "binary_observed_bracket_brentq_failed",
                    "binary_observed_bracket_inner_aa_failed",
                    "binary_representation_rebracket_failed",
                ):
                    root_method = "binary_observed_bracket_brentq_unconverged"
                    root_message = (
                        "The binary observed-bracket brentq fallback located a sign-change interval in the "
                        "true residual, but did not reach the requested tolerance within the configured "
                        "brent phase. The best available AA state is retained only for an explicitly "
                        "requested diagnostic continuation."
                    )
            elif bracket_found and bracket_interval is not None:
                root_method = "binary_direct_scan_brentq_bracket_only"
                root_message = (
                    "The binary common-mu scan located a sign-change bracket in the true residual, "
                    "but the requested tolerance was not reached. The best available AA state is "
                    "retained only for an explicitly requested diagnostic continuation."
                )
            elif root_method not in (
                "binary_representation_rebracket_failed",
                "binary_observed_bracket_brentq_failed",
            ):
                root_message = (
                    "The common-mu solve did not reach the requested tolerance. "
                    "The best available AA state is retained only for an explicitly "
                    "requested diagnostic continuation."
                )
            if cfg.show_mu_progress or cfg.verbose:
                msg = (
                    "WARNING: multicomponent common-mu solve remained above tolerance: "
                    f"best max|dmu|={residual_max:.3e} Ha, tol={tol:.3e} Ha."
                )
                if bracket_found and bracket_interval is not None:
                    msg += (
                        " "
                        f"Detected one binary sign-change bracket in theta=[{float(bracket_interval[0]):.6f}, "
                        f"{float(bracket_interval[1]):.6f}]."
                    )
                print(msg)
            if not bool(cfg.allow_unconverged_root):
                raise RuntimeError(
                    "Multicomponent common-mu solve did not converge: "
                    f"best max|dmu|={residual_max:.6e} Ha exceeds "
                    f"mu_e_tol={tol:.6e} Ha after {len(evaluator.history)} evaluations; "
                    f"method={root_method}; detail={root_message} "
                    "Set allow_unconverged_root=True only for "
                    "diagnostic best-effort output."
                )

        root_uses_b3_surrogate = bool(
            final.get("root_uses_b3_surrogate", False)
        )
        if root_uses_b3_surrogate:
            # The A-only state above is a coordinate surrogate, not a physical
            # solution of the requested full-B3 mixture.  Start a bounded,
            # requested-model solve at that candidate and accept only the
            # independently converged full-B3 residual.  The verifier has the
            # surrogate policy disabled, so recursion terminates here and no
            # A-only payload can cross the AA -> QOZ/HNC boundary.
            verify_cfg = replace(
                cfg,
                root_threshold_b3_surrogate_mode="off",
                volume_weights_init=tuple(
                    float(value)
                    for value in np.asarray(final["weights"], dtype=float)
                ),
                allow_unconverged_root=False,
            )
            proxy_residual_max = float(residual_max)
            proxy_theta = [
                float(value)
                for value in np.asarray(final["theta"], dtype=float)
            ]
            proxy_method = str(root_method)
            try:
                verified = solve_mixture_full_only(
                    verify_cfg,
                    species_init_cache=evaluator._species_init_cache,
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    "The common-mu root search reached an A-only B3 surrogate "
                    f"candidate at theta={proxy_theta} with "
                    f"max|dmu|={proxy_residual_max:.6e} Ha, but the requested "
                    "full-B3 verification did not converge. The surrogate was "
                    "not returned and QOZ/HNC must not be run from it. "
                    f"Full-B3 verifier detail: {exc}"
                ) from exc

            verified_meta = dict(verified.get("meta", {}))
            verified_meta.update(
                {
                    "root_threshold_b3_surrogate_mode": str(
                        cfg.root_threshold_b3_surrogate_mode
                    ),
                    "root_threshold_b3_surrogate_used": True,
                    "root_threshold_b3_surrogate_candidate_theta": proxy_theta,
                    "root_threshold_b3_surrogate_candidate_mu_residual_max_ha": float(
                        proxy_residual_max
                    ),
                    "root_threshold_b3_surrogate_method": str(proxy_method),
                    "root_threshold_b3_surrogate_nfev": int(
                        len(evaluator.history)
                    ),
                    "root_threshold_b3_surrogate_species_solves": int(
                        evaluator._species_result_cache_misses
                    ),
                    "root_threshold_b3_surrogate_retries": int(
                        evaluator._species_threshold_b3_root_surrogates
                    ),
                    "root_threshold_b3_a_only_retries": int(
                        evaluator._species_threshold_b3_a_only_retries
                        + int(
                            verified_meta.get(
                                "root_threshold_b3_a_only_retries", 0
                            )
                        )
                    ),
                    "root_threshold_refine_retries": int(
                        evaluator._species_threshold_refine_retries
                        + int(
                            verified_meta.get(
                                "root_threshold_refine_retries", 0
                            )
                        )
                    ),
                    "root_threshold_b3_root_surrogates": int(
                        evaluator._species_threshold_b3_root_surrogates
                    ),
                    "root_threshold_b3_full_verification_attempted": True,
                    "root_threshold_b3_full_verification_success": True,
                    "root_threshold_b3_full_verification_mu_residual_max_ha": float(
                        verified_meta.get("mu_residual_max_ha", np.nan)
                    ),
                    "root_method": (
                        f"{str(verified_meta.get('root_method', 'unknown'))}"
                        "_after_b3_a_only_surrogate"
                    ),
                    "root_total_nfev_including_b3_surrogate": int(
                        len(evaluator.history)
                        + int(verified_meta.get("root_nfev", 0))
                    ),
                    "root_total_species_solves_including_b3_surrogate": int(
                        evaluator._species_result_cache_misses
                        + int(verified_meta.get("root_species_solves", 0))
                    ),
                }
            )
            verified["meta"] = verified_meta
            return verified

        mu_values = np.asarray(final["mu_ha"], dtype=float)
        mu_common = float(np.mean(mu_values))
        species_payload = _assemble_species_payload(
            elements=evaluator.elements,
            counts=evaluator.counts,
            fractions=evaluator.x,
            volumes_bohr3=np.asarray(final["volumes_bohr3"], dtype=float),
            r_ws_bohr=np.asarray(final["r_ws_bohr"], dtype=float),
            mu_values=mu_values,
            results=list(final["results"]),
        )

        return {
            "mu_common_ha": float(mu_common),
            "theta": theta_star.copy(),
            "volume_weights": np.asarray(final["weights"], dtype=float).copy(),
            "vbar_bohr3": float(evaluator.vbar_bohr3),
            "n_mix_bohr3": float(evaluator.n_mix),
            "species": species_payload,
            "history": list(evaluator.history),
            "meta": {
                "species": [str(elem.symbol) for elem in evaluator.elements],
                "counts": [float(v) for v in evaluator.counts],
                "fractions": [float(v) for v in evaluator.x],
                "temperature_ev": float(cfg.temperature_ev),
                "rho_g_cc": float(cfg.rho_g_cc),
                "mu_common_ha": float(mu_common),
                "mu_residual_max_ha": float(residual_max),
                "mu_e_tol_ha": float(tol),
                "volume_weights": [float(v) for v in final["weights"]],
                "vbar_bohr3": float(evaluator.vbar_bohr3),
                "root_success": bool(root_success),
                "root_message": str(root_message),
                "root_nfev": int(len(evaluator.history)),
                "root_representation_restarts": int(representation_restarts),
                "root_primary_maxfev": int(cfg.root_maxfev),
                "root_brent_maxiter": int(cfg.root_brent_maxiter),
                "root_n_invalid_inner": int(
                    sum(not bool(row.get("root_eligible", True)) for row in evaluator.history)
                ),
                "root_method": str(root_method),
                "root_n_seed_evals": int(seed_eval_count),
                "root_n_refine": int(surrogate_iters),
                "root_n_table_newton_steps": int(table_newton_steps),
                "root_local_refinement_tolerances": list(
                    local_refinement_tolerances
                ),
                "root_local_refinement_nfev": list(local_refinement_nfev),
                "root_local_refinement_residual_max_ha": list(
                    local_refinement_residuals
                ),
                "root_local_refinement_success": bool(
                    local_refinement_tolerances and root_success
                ),
                "root_bracket_found": bool(bracket_found),
                "root_bracket_interval_theta": (
                    None
                    if bracket_interval is None
                    else [float(bracket_interval[0]), float(bracket_interval[1])]
                ),
                "root_species_cache_hits": int(evaluator._species_result_cache_hits),
                "root_species_solves": int(evaluator._species_result_cache_misses),
                "root_threshold_cold_retries": int(
                    evaluator._species_threshold_cold_retries
                ),
                "root_threshold_refine_retries": int(
                    evaluator._species_threshold_refine_retries
                ),
                "root_threshold_refine_generations": int(
                    evaluator._threshold_refine_generation
                ),
                "root_threshold_b3_a_only_retries": int(
                    evaluator._species_threshold_b3_a_only_retries
                ),
                "root_threshold_b3_root_surrogates": int(
                    evaluator._species_threshold_b3_root_surrogates
                ),
                "root_threshold_b3_surrogate_mode": str(
                    cfg.root_threshold_b3_surrogate_mode
                ),
                "root_threshold_b3_surrogate_used": False,
                "root_threshold_b3_full_verification_attempted": False,
                "root_threshold_b3_full_verification_success": False,
                "species_parallel_jobs": int(cfg.species_parallel_jobs),
                "species_parallel_backend": str(cfg.species_parallel_backend),
            },
        }
    finally:
        evaluator.close()


def _mixture_full_only_payload(cfg: MixtureConfig) -> dict[str, Any]:
    """Resolve and report the full AA states before running any external SCF."""
    result = solve_mixture_full_only(cfg)
    report_full = cfg.show_progress or cfg.debug or cfg.verbose
    if report_full or cfg.show_mu_progress:
        meta = result["meta"]
        status = "Converged" if meta["root_success"] else "Unconverged"
        print(
            f"[mixture] {status} | mu_e={result['mu_common_ha']:.8f} Ha | "
            f"max|dmu|={meta['mu_residual_max_ha']:.3e} Ha"
        )
    if report_full:
        print("\n[electronic] Full")
        for species in result["species"]:
            full = species["result"]
            if "zbar_ws" in full:
                ionization = f"Zbar_WS={full['zbar_ws']:.6f}"
            elif "zstar" in full:
                ionization = f"Zstar={full['zstar']:.6f}"
            else:
                ionization = f"Zbar={float(full.get('zbar', np.nan)):.6f}"
            print(
                f"  {species['element']} (Z={species['Z']}) | "
                f"R_WS={species['r_ws_bohr']:.6f} a0 | {ionization}"
            )
            _print_full_spectrum(full, indent="    ")
            print("  " + "=" * 60)
    return result


def solve_mixture_full(cfg: MixtureConfig) -> dict[str, Any]:
    """
    Solve the physically relevant full-only multicomponent mixture-AA problem.

    Parameters
    ----------
    cfg
        Mixture configuration object.

    Returns
    -------
    dict
        Full-only mixture result.

    Notes
    -----
    The common-`mu_e` closure is defined entirely by the full-only AA solves.
    The external branch is not part of that closure and is therefore omitted
    here. This entry point exists to keep that physics distinction explicit in
    user code and tests.
    """
    mixture_full = _mixture_full_only_payload(cfg)
    result = {
        "mu_common_ha": float(mixture_full["mu_common_ha"]),
        "theta": np.asarray(mixture_full["theta"], dtype=float).copy(),
        "volume_weights": np.asarray(mixture_full["volume_weights"], dtype=float).copy(),
        "history": list(mixture_full["history"]),
        "species": [{**sp} for sp in mixture_full["species"]],
        "meta": {
            **dict(mixture_full["meta"]),
            "final_run_mode": "full",
            "save_common_linear_grid": bool(cfg.save_common_linear_grid),
            "save_linear_n_points": int(cfg.save_linear_n_points),
        },
    }
    if cfg.save_data:
        save_paths = save_mixture_data(
            output_dir=cfg.save_output_dir,
            mixture_label=_mixture_label_from_counts(
                [str(sp["element"]) for sp in result["species"]],
                np.asarray([float(sp["count"]) for sp in result["species"]], dtype=float),
            ),
            temperature_ev=float(cfg.temperature_ev),
            rho_g_cc=float(cfg.rho_g_cc),
            suffix=str(cfg.save_suffix),
            result=result,
            save_common_linear_grid=bool(cfg.save_common_linear_grid),
            linear_n_points=int(cfg.save_linear_n_points),
        )
        result["saved_paths"] = save_paths
    return result


def _final_species_config(
    cfg: MixtureConfig,
    *,
    element_key: int | str,
    r_ws_bohr: float,
    n_i_bohr3: float,
    extra_overrides: dict[str, Any],
    full_result_init: dict[str, Any] | None = None,
    root_mu_ha: float | None = None,
) -> FullExternalConfig:
    """Build one post-root `FullExternalConfig` for a mixture species."""
    run_mode = str(cfg.final_run_mode).strip().lower()
    species_kwargs: dict[str, Any] = {
        "element": element_key,
        "temperature_ev": float(cfg.temperature_ev),
        "rho_g_cc": float(cfg.rho_g_cc),
        "run_mode": "full+ext" if run_mode != "full" else "full",
        "ext_scf_enabled": bool(run_mode != "full"),
        "r_ws_override_bohr": float(r_ws_bohr),
        "n_i_override_bohr3": float(n_i_bohr3),
        "show_scf_progress": bool(cfg.debug or cfg.verbose),
        "debug": bool(cfg.debug or cfg.verbose),
        "verbose": bool(cfg.verbose),
        **cfg.aa_overrides,
        **extra_overrides,
        # The parent prints ordered spectra from the accepted full AA states.
        "show_summary": False,
    }
    # Preserve a root-stage threshold recovery in the final full+external
    # rerun.  Returning to ``auto`` here would simply recreate the oscillatory
    # B3 tail that the audited full-only solve rejected.  Explicit user choices
    # (notably ``full``) remain untouched.
    if (
        isinstance(full_result_init, dict)
        and bool(
            full_result_init.get(
                "mixture_threshold_b3_a_only_retry_selected", False
            )
        )
        and str(species_kwargs.get("b3_tail_model", "full")).strip().lower()
        == "auto"
    ):
        species_kwargs["b3_tail_model"] = "a_only"
    if (
        isinstance(full_result_init, dict)
        and bool(
            full_result_init.get("mixture_threshold_refine_retry_selected", False)
            or full_result_init.get(
                "mixture_threshold_refine_latched", False
            )
        )
    ):
        species_kwargs["bound_energy_cut_mode"] = "zero"
        species_kwargs["bound_zero_tail_refine"] = True
        species_kwargs["bound_zero_tail_l_max"] = max(
            int(species_kwargs.get("bound_zero_tail_l_max", 0)),
            int(full_result_init.get("mixture_threshold_refine_l_max", 0)),
        )
        species_kwargs["bound_zero_tail_max_binding_ha"] = max(
            float(species_kwargs.get("bound_zero_tail_max_binding_ha", 1.0e-3)),
            _ROOT_THRESHOLD_RETRY_MAX_BINDING_HA,
        )
        if "mixture_threshold_refine_cont_rmax_mult" in full_result_init:
            species_kwargs["cont_rmax_mult"] = float(
                full_result_init["mixture_threshold_refine_cont_rmax_mult"]
            )
            species_kwargs["cont_parallel_mode"] = "batch"
        species_kwargs["stage2_max_iter"] = max(
            int(species_kwargs.get("stage2_max_iter", 107)),
            _ROOT_THRESHOLD_RETRY_MAX_ITER,
        )
        species_kwargs["scf_dn_tol"] = min(
            float(species_kwargs.get("scf_dn_tol", 1.0e-5)),
            _ROOT_THRESHOLD_RETRY_CHANGE_TOL,
        )
        species_kwargs["scf_dv_tol"] = min(
            float(species_kwargs.get("scf_dv_tol", 1.0e-5)),
            _ROOT_THRESHOLD_RETRY_CHANGE_TOL,
        )
        species_kwargs["stage1_max_iter"] = 0
        species_kwargs["continuation_stage2_from_init"] = True
        if "mu" in full_result_init:
            species_kwargs["continuation_mu_init"] = float(full_result_init["mu"])
    cfg_species = FullExternalConfig(
        **species_kwargs
    )
    v_full_init = _resample_full_potential_init(
        full_result_init,
        cfg_species=cfg_species,
        r_ws_bohr=float(r_ws_bohr),
    )
    if v_full_init is not None:
        cfg_species.v_full_init = np.asarray(v_full_init, dtype=float)
        # The common-mu root has already produced a converged full-AA state at
        # exactly this ion-sphere radius.  Continue stage 2 from that state
        # when adding the external branch; restarting through stage 1 can
        # drift different species onto slightly different numerical branches
        # and destroy the common-mu closure that was just established.
        if isinstance(full_result_init, dict) and bool(
            full_result_init.get(
                "stage2_converged", full_result_init.get("converged", False)
            )
        ):
            try:
                continuation_mu = float(full_result_init["mu"])
            except (KeyError, TypeError, ValueError):
                continuation_mu = np.nan
            if np.isfinite(continuation_mu):
                cfg_species.stage1_max_iter = 0
                cfg_species.continuation_stage2_from_init = True
                cfg_species.continuation_mu_init = continuation_mu
    if root_mu_ha is not None and np.isfinite(float(root_mu_ha)):
        # Keep the state that the finite-tolerance mixture root actually
        # accepted.  Re-solving neutrality can make the species drift apart,
        # while replacing both accepted values by their mean can cross a
        # pressure-ionisation threshold even when the root residual is small.
        cfg_species.full_fixed_mu_ha = float(root_mu_ha)
        if cfg_species.continuation_stage2_from_init:
            cfg_species.continuation_mu_init = float(root_mu_ha)
    if (
        run_mode != "full"
        and isinstance(full_result_init, dict)
        and bool(
            full_result_init.get(
                "stage2_converged", full_result_init.get("converged", False)
            )
        )
    ):
        # The root result is already the audited full-AA answer.  Only the
        # external reference is missing; rerunning full SCF can switch a
        # pressure-ionisation threshold branch for no physical reason.
        cfg_species.full_result_init = dict(full_result_init)
    return cfg_species


def solve_mixture_full_then_ext(cfg: MixtureConfig) -> dict[str, Any]:
    """
    Solve the common-`mu_e` problem, then add each external reference branch.

    Parameters
    ----------
    cfg
        Mixture configuration object.

    Returns
    -------
    dict
        Mixture result with accepted per-species full-AA states, their optional
        external branches, and optional saved dataset paths.
    """
    mixture_full = _mixture_full_only_payload(cfg)

    run_mode = str(cfg.final_run_mode).strip().lower()
    report_external = run_mode != "full" and (
        cfg.show_progress or cfg.debug or cfg.verbose
    )
    if report_external:
        external_started = perf_counter()
    if run_mode == "full":
        final_results = [dict(sp["result"]) for sp in mixture_full["species"]]
    else:
        species_cfgs: list[FullExternalConfig] = []
        for sp in mixture_full["species"]:
            symbol = str(sp["element"])
            species_cfgs.append(
                _final_species_config(
                    cfg,
                    element_key=int(sp["Z"]),
                    r_ws_bohr=float(sp["r_ws_bohr"]),
                    n_i_bohr3=float(1.0 / float(sp["volume_bohr3"])),
                    extra_overrides=dict(cfg.species_overrides.get(symbol, {})),
                    full_result_init=dict(sp["result"]),
                    root_mu_ha=float(sp["mu_ha"]),
                )
            )

        jobs = int(cfg.species_parallel_jobs)
        backend = str(cfg.species_parallel_backend).strip().lower()
        pool = ThreadPoolExecutor if backend == "thread" else ProcessPoolExecutor
        with (pool(max_workers=jobs) if jobs > 1 else nullcontext()) as executor:
            with mixture_aa_progress(
                "external AA | Fixed-mu screening",
                [sp["element"] for sp in mixture_full["species"]],
                species_cfgs, executor,
            ) as progress:
                if report_external and progress is None:
                    print("\n[external] Fixed-mu screening", flush=True)
                if progress is not None:
                    final_results = progress.solve(
                        _solve_reported_species, species_cfgs, executor,
                    )
                elif executor is None:
                    final_results = [
                        _solve_species_from_config(c) for c in species_cfgs
                    ]
                else:
                    final_results = list(executor.map(
                        _solve_species_from_config, species_cfgs,
                    ))
    require_external = run_mode != "full"
    final_eligibility = [
        _species_result_eligibility(
            dict(result_species),
            require_external=bool(require_external),
        )
        for result_species in final_results
    ]
    final_issues: list[str] = []
    for sp, (eligible, reasons) in zip(
        mixture_full["species"], final_eligibility, strict=True
    ):
        if not eligible:
            final_issues.extend(
                f"{str(sp['element'])}:{str(reason)}" for reason in reasons
            )

    final_mu_values = np.asarray(
        [float(result_species.get("mu", np.nan)) for result_species in final_results],
        dtype=float,
    )
    final_mu_common = (
        float(np.mean(final_mu_values))
        if final_mu_values.size > 0 and np.all(np.isfinite(final_mu_values))
        else np.nan
    )
    final_mu_residual = final_mu_values[:-1] - final_mu_values[-1]
    final_mu_residual_max = (
        float(np.max(np.abs(final_mu_residual)))
        if final_mu_residual.size > 0 and np.all(np.isfinite(final_mu_residual))
        else (0.0 if final_mu_residual.size == 0 and np.all(np.isfinite(final_mu_values)) else np.inf)
    )
    final_mu_root_success = bool(
        np.isfinite(final_mu_residual_max)
        and final_mu_residual_max <= float(cfg.mu_e_tol)
    )
    if not final_mu_root_success:
        final_issues.append("mixture:final_mu_residual_above_tolerance")
    final_electronic_eligible = bool(
        all(eligible for eligible, _ in final_eligibility)
        and final_mu_root_success
    )
    if report_external:
        reused = sum(bool(result.get("full_result_reused")) for result in final_results)
        status = "Converged" if final_electronic_eligible else "Unqualified"
        print(
            f"[external] {status} | full AA reused={reused}/{len(final_results)} | "
            f"Wall={perf_counter() - external_started:.2f} s"
        )

    final_species: list[dict[str, Any]] = []
    for sp, final_result in zip(mixture_full["species"], final_results, strict=True):
        final_species.append(
            {
                **{k: v for k, v in sp.items() if k != "result"},
                "full_only_result": sp["result"],
                "result": final_result,
            }
        )

    result = {
        "mu_common_ha": float(mixture_full["mu_common_ha"]),
        "theta": np.asarray(mixture_full["theta"], dtype=float).copy(),
        "volume_weights": np.asarray(mixture_full["volume_weights"], dtype=float).copy(),
        "history": list(mixture_full["history"]),
        "species": final_species,
        "meta": {
            **dict(mixture_full["meta"]),
            "final_run_mode": "full+ext" if str(cfg.final_run_mode).strip().lower() != "full" else "full",
            "save_common_linear_grid": bool(cfg.save_common_linear_grid),
            "save_linear_n_points": int(cfg.save_linear_n_points),
            "final_mu_common_ha": float(final_mu_common),
            "final_mu_residual_max_ha": float(final_mu_residual_max),
            "final_mu_root_success": bool(final_mu_root_success),
            "final_electronic_eligible": bool(final_electronic_eligible),
            "final_electronic_issues": list(final_issues),
        },
    }
    if cfg.save_data:
        save_paths = save_mixture_data(
            output_dir=cfg.save_output_dir,
            mixture_label=_mixture_label_from_counts(
                [str(sp["element"]) for sp in final_species],
                np.asarray([float(sp["count"]) for sp in final_species], dtype=float),
            ),
            temperature_ev=float(cfg.temperature_ev),
            rho_g_cc=float(cfg.rho_g_cc),
            suffix=str(cfg.save_suffix),
            result=result,
            save_common_linear_grid=bool(cfg.save_common_linear_grid),
            linear_n_points=int(cfg.save_linear_n_points),
        )
        result["saved_paths"] = save_paths
    return result


__all__ = [
    "MixtureConfig",
    "solve_mixture_full",
    "solve_mixture_full_only",
    "solve_mixture_full_then_ext",
]
