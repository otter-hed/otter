"""Electronic and ionic structure from composition, temperature, and density.

Single-species calculations use `solve_full_then_external`; mixtures use
`solve_mixture_full_then_ext`. Supplying `T_i` adds QOZ/HNC ionic structure
from the electronic screening densities. Composition accepts a chemical
`formula`, `elements + counts`, or `elements + number_fraction`.

The single-component pseudoatom/QOZ construction follows C. E. Starrett and
D. Saumon, High Energy Density Physics 10, 35--42 (2014),
DOI 10.1016/j.hedp.2013.12.001.  The shared-chemical-potential mixture and
effective-potential construction follows C. E. Starrett et al., Physical
Review E 90, 033110 (2014), DOI 10.1103/PhysRevE.90.033110.  Workflow
dispatch, validation gates, caching, and portable state export are Otter
software conventions.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from otter.numerics.constants import EV_TO_HA
from otter._version import __version__
from otter._workflow_results import (
    electronic_species_vectors, ionic_species_axes, validate_electronic_state_identity,
)
from otter.numerics.grids import create_linear_grid
from otter.data.elements import element as element_info
from otter.literature import CitationMixin
from otter.ionic import (
    QOZPotentialOptions,
    QOZResponseOptions,
    build_effective_vii_from_nscr,
    build_effective_vij_from_nscr,
    enforce_screening_charge_consistency,
    enforce_screening_charge_consistency_many,
    electron_interaction_channels_k,
    hnc_solver,
    hnc_solver_multicomponent_continuation,
    precompute_dst_lattice_transform_like,
    qoz_zbar_from_nscr,
    radial_charge_trapezoid,
    radial_forward,
    radial_inverse,
    solve_vmhnc,
)

from otter.electronic.full_external import (
    FullExternalConfig,
    _normalize_electronic_model,
    _reclose_legacy_diffuse_threshold_pseudoatom_for_qoz,
    solve_full_then_external,
)
from otter.electronic.mixture import (
    _canonical_species_overrides,
    MixtureConfig,
    _species_result_eligibility,
    _validate_species_overrides,
    solve_mixture_full_then_ext,
)


_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)([0-9]*)")


def parse_formula_composition(formula: str) -> tuple[list[str], list[float]]:
    """
    Parse one simple chemical formula into distinct species and counts.

    Parameters
    ----------
    formula
        Chemical formula such as `Al`, `CH2`, or `C10H8O4`.

    Returns
    -------
    list[str], list[float]
        Distinct species symbols and their stoichiometric counts.

    Notes
    -----
    This parser intentionally targets the compact formulas used by the current
    AA/mixture workflows. Parentheses and charge annotations are rejected.
    Repeated symbols are accumulated while preserving first appearance order,
    so structural formulas such as `CH3COOH` become `C2H4O2`.
    """
    text = str(formula).strip()
    if not text:
        raise ValueError("formula must be a non-empty chemical formula string.")
    if "(" in text or ")" in text:
        raise ValueError("formula parser does not support parentheses yet.")

    symbols: list[str] = []
    counts: list[float] = []
    counts_by_symbol: dict[str, float] = {}
    pos = 0
    while pos < len(text):
        match = _FORMULA_TOKEN_RE.match(text, pos)
        if match is None:
            raise ValueError(f"Could not parse formula near position {pos}: {text!r}")
        symbol = str(element_info(match.group(1)).symbol)
        count_txt = str(match.group(2))
        count_val = 1.0 if count_txt == "" else float(int(count_txt))
        if count_val <= 0.0:
            raise ValueError("Formula stoichiometric counts must be positive.")
        if symbol not in counts_by_symbol:
            symbols.append(symbol)
            counts.append(0.0)
            counts_by_symbol[symbol] = 0.0
        counts_by_symbol[symbol] += count_val
        counts[symbols.index(symbol)] = counts_by_symbol[symbol]
        pos = match.end()

    if pos != len(text):
        raise ValueError(f"Failed to consume the full chemical formula: {text!r}")
    return symbols, [float(val) for val in counts]


def _resolve_explicit_composition(
    *,
    elements: list[int | str] | tuple[int | str, ...] | None,
    counts: list[float] | tuple[float, ...] | None,
    number_fraction: list[float] | tuple[float, ...] | None,
) -> tuple[list[str], list[float]]:
    """
    Resolve one explicit composition into canonical symbols and positive counts.

    Notes
    -----
    The outer AA/mixture solvers only care about relative stoichiometric
    weights, so `number_fraction` can be passed through unchanged after
    normalization. `counts` remains the preferred explicit user input because
    it mirrors the chemical formula directly.
    """
    if elements is None:
        raise ValueError("Explicit composition requires elements=[...].")
    symbols = [str(element_info(spec).symbol) for spec in list(elements)]
    if len(set(symbols)) != len(symbols):
        raise ValueError("Mixture species must be distinct.")
    if len(symbols) == 0:
        raise ValueError("elements must contain at least one species.")

    if counts is not None and number_fraction is not None:
        raise ValueError("Specify only one of counts or number_fraction.")

    if counts is None and number_fraction is None:
        if len(symbols) == 1:
            return symbols, [1.0]
        raise ValueError(
            "For multicomponent states, provide either counts=[...] or number_fraction=[...]."
        )

    values = counts if counts is not None else number_fraction
    values_arr = np.asarray(values, dtype=float)
    if values_arr.shape != (len(symbols),):
        raise ValueError("Composition weights must have one entry per species.")
    if not np.isfinite(np.sum(values_arr)) or np.any(values_arr <= 0.0):
        raise ValueError("Composition weights must be strictly positive.")
    if number_fraction is not None:
        values_arr = values_arr / float(np.sum(values_arr))
    return symbols, [float(val) for val in values_arr]


def resolve_plasma_composition(
    *,
    formula: str | None,
    elements: list[int | str] | tuple[int | str, ...] | None,
    counts: list[float] | tuple[float, ...] | None,
    number_fraction: list[float] | tuple[float, ...] | None,
) -> tuple[list[str], list[float]]:
    """
    Resolve one composition specification to canonical symbols and counts.

    Exactly one composition style must be used:

    - `formula="C10H8O4"`
    - `elements=["C", "H", "O"], counts=[10, 8, 4]`
    - `elements=["C", "H", "O"], number_fraction=[10/22, 8/22, 4/22]`
    """
    has_formula = formula is not None and str(formula).strip() != ""
    has_explicit = any(v is not None for v in (elements, counts, number_fraction))
    if has_formula and has_explicit:
        raise ValueError(
            "Specify either formula or elements-based composition, not both."
        )
    if has_formula:
        return parse_formula_composition(str(formula))
    return _resolve_explicit_composition(
        elements=elements,
        counts=counts,
        number_fraction=number_fraction,
    )


def _interp_profile_linear(
    *,
    r_src: np.ndarray,
    y_src: np.ndarray,
    r_dst: np.ndarray,
    right_value: float,
) -> np.ndarray:
    """Interpolate one radial profile onto one shared linear grid."""
    r_src_arr = np.asarray(r_src, dtype=float)
    y_src_arr = np.asarray(y_src, dtype=float)
    r_dst_arr = np.asarray(r_dst, dtype=float)
    if r_src_arr.ndim != 1 or y_src_arr.ndim != 1 or r_src_arr.size != y_src_arr.size:
        raise ValueError("Expected one-dimensional radial profiles.")
    if r_src_arr.size == 0:
        return np.zeros_like(r_dst_arr)
    return np.interp(
        r_dst_arr,
        r_src_arr,
        y_src_arr,
        left=float(y_src_arr[0]),
        right=float(right_value),
    )


def _build_qoz_linear_grid(
    *,
    r_max: float,
    n_linear: int,
    pad_factor: float,
) -> np.ndarray:
    """Build one strict linear grid, optionally padded to reduce `k_min`."""
    lin = create_linear_grid(float(r_max), int(n_linear))
    r_lin = np.asarray(lin.r, dtype=float)
    pad = max(float(pad_factor), 1.0)
    if pad <= 1.0 + 1.0e-12:
        return r_lin
    dr = float(lin.dr)
    n_pad = int(np.round((pad * float(r_lin[-1])) / dr))
    n_pad = max(n_pad, r_lin.size)
    return dr * np.arange(1, n_pad + 1, dtype=float)


def _species_parallel_jobs_default(cfg: "PlasmaWorkflowConfig", n_species: int) -> int:
    """Use one worker per species unless the caller requests another count."""
    if cfg.species_parallel_jobs is not None:
        return int(cfg.species_parallel_jobs)
    return max(int(n_species), 1) if int(n_species) > 1 else 1


def _qoz_electron_channels(
    qoz: Any,
    *,
    k: np.ndarray,
    electron_temperature_ha: float,
    ion_temperature_ha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return electron potentials and temperature-scaled direct correlations."""
    if all(hasattr(qoz, key) for key in ("v_ie_k", "v_ee_k")):
        v_ie_k = np.asarray(qoz.v_ie_k, dtype=float)
        v_ee_k = np.asarray(qoz.v_ee_k, dtype=float)
        te_ha = max(float(electron_temperature_ha), 1.0e-12)
        ti_ha = max(float(ion_temperature_ha), 1.0e-12)
        # V_Ie, V_ee and V_ij depend on the electronic state, not on T_i.
        # Rebuild only the beta-scaled direct correlations so one prepared QOZ
        # state can safely serve a scan over multiple ion temperatures.
        return v_ie_k, v_ee_k, -v_ie_k / ti_ha, -v_ee_k / te_ha
    return electron_interaction_channels_k(
        k=np.asarray(k, dtype=float),
        n_scr_k=np.asarray(qoz.n_scr_k, dtype=float),
        chi_ee_k=np.asarray(qoz.chi_ee_k, dtype=float),
        gee_k=np.asarray(qoz.gee_k, dtype=float),
        electron_temperature_ha=electron_temperature_ha,
        ion_temperature_ha=ion_temperature_ha,
    )


def _single_species_entry(
    *,
    symbol: str,
    count: float,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Wrap one single-species full+ext result in the mixture-like payload shape."""
    elem = element_info(symbol)
    r_ws_bohr = float(result.get("r_ws", result.get("meta", {}).get("r_ws", np.nan)))
    if not np.isfinite(r_ws_bohr) or r_ws_bohr <= 0.0:
        raise ValueError("Single-species workflow requires a finite positive r_ws.")
    volume_bohr3 = float(4.0 * np.pi * r_ws_bohr**3 / 3.0)
    return {
        "element": str(elem.symbol),
        "Z": int(elem.z),
        "atomic_mass": float(elem.atomic_mass),
        "count": float(count),
        "x": 1.0,
        "volume_bohr3": float(volume_bohr3),
        "r_ws_bohr": float(r_ws_bohr),
        "mu_ha": float(result["mu"]),
        "result": dict(result),
    }


def _species_entries_from_electronic(
    cfg: PlasmaWorkflowConfig,
    *,
    symbols: list[str],
    counts: list[float],
    electronic_kind: str,
    electronic_result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Match saved AA states to the requested material before reusing them."""
    expected_kind = "single_species" if len(symbols) == 1 else "mixture"
    if electronic_kind != expected_kind:
        raise ValueError(f"Electronic kind must be {expected_kind} for {symbols}.")
    if electronic_kind == "single_species":
        entries = [_single_species_entry(
            symbol=symbols[0], count=counts[0], result=electronic_result,
        )]
    else:
        entries = electronic_result["species"]
    validate_electronic_state_identity(
        symbols, counts, entries, electronic_result,
        temperature_ev=cfg.temperature_ev, rho_g_cc=cfg.rho_g_cc,
    )
    for entry in entries:
        aa = entry["result"]
        aa_meta = aa.get("meta", {})
        options = (
            cfg.species_overrides.get(entry["element"], {})
            if electronic_kind == "mixture" else {}
        )
        for key in ("electronic_model", "xc_model", "gga_core_mode", "gga_core_zr"):
            actual = aa.get(key, aa_meta.get(key))
            if (
                key == "electronic_model" and actual is None
                and "cont_stage2_e_max_final" in aa_meta
            ):
                # Earlier orbital payloads predate the explicit backend tag.
                actual = "qm"
            if actual is None:
                continue
            expected = options.get(key, getattr(cfg, key))
            if key == "electronic_model":
                matches = (
                    _normalize_electronic_model(actual)
                    == _normalize_electronic_model(expected)
                )
            elif key == "gga_core_zr":
                matches = np.isclose(actual, expected, rtol=1e-12, atol=0.0)
            else:
                matches = str(actual).strip().lower() == str(expected).strip().lower()
            if not matches:
                raise ValueError(f"{entry['element']}: electronic {key} mismatch.")
    return entries


def _electronic_result_with_qoz_safe_threshold_tails(
    electronic_kind: str,
    electronic_result: dict[str, Any],
) -> dict[str, Any]:
    """Return a shallow payload copy with legacy diffuse tails upgraded."""
    if electronic_kind not in {"single_species", "mixture"}:
        raise ValueError(f"Unknown electronic kind {electronic_kind!r}.")
    if electronic_kind == "single_species" and "species" in electronic_result:
        raise ValueError("Expected a single-species AA payload, received a mixture.")
    if electronic_kind == "mixture" and "species" not in electronic_result:
        raise ValueError("Expected a mixture electronic payload with species.")
    if str(electronic_kind) == "single_species":
        upgraded, _ = _reclose_legacy_diffuse_threshold_pseudoatom_for_qoz(
            electronic_result
        )
        return upgraded

    out = dict(electronic_result)
    species = []
    for entry in electronic_result["species"]:
        upgraded, _ = _reclose_legacy_diffuse_threshold_pseudoatom_for_qoz(
            dict(entry["result"])
        )
        species.append({**dict(entry), "result": upgraded})
    out["species"] = species
    return out


def _source_charge_issues(entry, rel_tol):
    """Audit the finite-box full, external and pseudoatom charges (electrons).

    Use the analytic cavity or sampled background of the AA Poisson solve
    (Starrett & Saumon 2014, Eqs. 4 and 7). The error scale for the
    nucleus-free external branch is also Z, since its target is zero.
    Older profile-free payloads support only the recorded screening audit.
    """
    aa = entry["result"]
    meta = aa.get("meta", {})
    analytic = meta.get("analytic_ion_sphere_background")
    if analytic is None:
        mode = meta.get("ion_sphere_background_quadrature")
        if mode is None:
            return []
        analytic = mode == "analytic_sharp_shell"
    required = {"r", "n_full", "n_ext", "n0", "r_ws"}
    missing = required.difference(aa)
    if missing:
        return [f"{entry['element']}: missing charge-audit fields {sorted(missing)}"]
    r = np.asarray(aa["r"])
    n0 = float(aa["n0"])
    z = element_info(entry["element"]).z
    if analytic:
        background = n0
        cavity = 4.0 * np.pi * n0 * min(float(aa["r_ws"]), r[-1])**3 / 3.0
    else:
        g = aa.get("g_ii", aa.get("g_ii_background"))
        if g is None:
            return [f"{entry['element']}: missing sampled AA charge background"]
        background = n0 * np.asarray(g)
        cavity = 0.0
    full = np.asarray(aa["n_full"])
    ext = np.asarray(aa["n_ext"])
    charges = {
        "full": (radial_charge_trapezoid(r, full - background) + cavity, z),
        "external": (radial_charge_trapezoid(r, ext - background) + cavity, 0.0),
        "pseudoatom": (radial_charge_trapezoid(r, full - ext), z),
    }
    if "n_full_source" in aa:
        charges["full potential source"] = (
            radial_charge_trapezoid(r, aa["n_full_source"] - background) + cavity, z
        )
    return [
        f"{entry['element']}: {branch} charge {charge:.6g} e "
        f"(target {target:g} e, limit {rel_tol * z:.3g} e)"
        for branch, (charge, target) in charges.items()
        if not abs(charge - target) <= rel_tol * z
    ]


def _electronic_convergence_issues(
    species_entries: list[dict[str, Any]],
    *,
    require_external: bool = False,
    screening_charge_rel_tol: float | None = None,
) -> list[str]:
    """Describe unsafe final AA/full+external stages before ion structure."""
    issues: list[str] = []
    for entry in species_entries:
        symbol = str(entry.get("element", "?"))
        result = dict(entry.get("result", {}))
        _, reasons = _species_result_eligibility(
            result,
            require_external=bool(require_external),
        )
        reason_messages = {
            "stage2_unconverged": "full AA stage-2 unconverged",
            "mu_nonfinite": "non-finite electron chemical potential",
            "threshold_state_unresolved": "unresolved threshold bound state",
            "full_matching_invalid": (
                "invalid continuum matching window on the returned full potential"
            ),
            "external_matching_invalid": (
                "invalid continuum matching window on the external "
                "density's input potential"
            ),
            "bound_basis_saturated": (
                "bound-state search reached its capacity; enlarge the bound basis"
            ),
            "diffuse_threshold_requires_full_b3": (
                "diffuse threshold state requires a self-consistent "
                "b3_tail_target='full' calculation"
            ),
            "b3_full_tail_unapplied": (
                "requested full-density B3 tail was not applied"
            ),
            "b3_external_tail_unapplied": (
                "requested external-density B3 tail was not applied"
            ),
            "external_status_missing": "external fixed-mu SCF status missing",
            "external_disabled": "external fixed-mu SCF disabled",
            "external_unconverged": "external fixed-mu SCF unconverged",
            "b3_post_diagnostic_only": (
                "post-SCF B3 is diagnostic/non-self-consistent and is not a production QOZ input"
            ),
        }
        issues.extend(
            f"{symbol}: {reason_messages.get(reason, reason)}" for reason in reasons
        )

        # Keep reporting an explicitly active failed external stage to callers
        # that use this diagnostic without the stricter QOZ requirement.
        if not require_external:
            ext_raw = result.get("ext_status", None)
            if isinstance(ext_raw, dict) and ext_raw:
                ext_status = dict(ext_raw)
                ext_active = bool(ext_status.get("enabled", True))
                if (
                    ext_active
                    and "converged" in ext_status
                    and not bool(ext_status["converged"])
                ):
                    issues.append(f"{symbol}: external fixed-mu SCF unconverged")

        if (
            require_external and len(species_entries) > 1
            and screening_charge_rel_tol is not None
        ):
            issues.extend(_source_charge_issues(entry, screening_charge_rel_tol))

            if "r" in result and "n_scr" in result:
                # Use the actual QOZ input even for a repaired legacy profile.
                r = np.asarray(result["r"])
                screening, _ = _screening_density_for_qoz(result)
                native = radial_charge_trapezoid(r, screening)
                target = result.get("zbar_partition")
                if target is None and "n_ion" in result:
                    target = element_info(symbol).z - radial_charge_trapezoid(
                        r, result["n_ion"]
                    )
                if target is not None:
                    error = abs(native - target) / max(abs(target), 1.0e-12)
                    if not error <= screening_charge_rel_tol:
                        issues.append(
                            f"{symbol}: native screening charge relative error "
                            f"{error:.6e} exceeds {screening_charge_rel_tol:.6e}"
                        )

        # QOZ renormalizes the finite-box screening charge to the pseudoatom
        # partition, but that scalar correction cannot repair a badly shaped
        # screening cloud.  Reject a large raw mismatch before it can create a
        # spurious low-k concentration instability in a mixture.  Missing
        # diagnostics remain accepted for compatibility with older payloads
        # and lightweight analytic test fixtures.
        if (
            require_external
            and screening_charge_rel_tol is not None
            and "q_scr_all" in result
            and "zbar_partition" in result
        ):
            try:
                q_scr = float(result["q_scr_all"])
                zbar_partition = float(result["zbar_partition"])
            except (TypeError, ValueError):
                q_scr = np.nan
                zbar_partition = np.nan
            if not np.isfinite(q_scr) or not np.isfinite(zbar_partition):
                issues.append(f"{symbol}: non-finite raw screening charge diagnostic")
            else:
                relative_error = abs(q_scr - zbar_partition) / max(
                    abs(zbar_partition), 1.0e-12
                )
                if relative_error > float(screening_charge_rel_tol):
                    issues.append(
                        f"{symbol}: raw screening charge relative error "
                        f"{relative_error:.6e} exceeds "
                        f"{float(screening_charge_rel_tol):.6e}"
                    )
    return issues


@dataclass
class PlasmaWorkflowConfig(CitationMixin):
    """
    Unified high-level plasma workflow configuration.

    Parameters
    ----------
    formula
        Optional chemical formula such as `Al`, `CH2`, or `C10H8O4`.
    elements, counts
        Preferred explicit composition input. For example,
        `elements=["C", "H"]`, `counts=[1, 2]` represents `CH2`.
        When `elements` contains exactly one species, `counts` may be omitted.
    number_fraction
        Optional alternative explicit composition input for non-integer
        mixtures. Only one of `counts` or `number_fraction` may be provided.
    temperature_ev
        Electron temperature in eV.
    rho_g_cc
        Mass density in g/cm³.
    ion_temperature_ev
        Optional ion temperature in eV. When provided, the workflow continues
        from AA/full+ext to the QOZ/HNC ion-structure stage.
    aa_overrides
        Average-atom options, for example ``{"ext_initial_potential": "tf"}``.
        See :class:`otter.electronic.FullExternalConfig` and
        :doc:`/user_guide/quantum_defaults` for names, units and defaults.
    species_overrides
        Optional per-species AA overrides for mixture runs.
    species_parallel_jobs
        Number of species AA solves evaluated concurrently. ``None`` selects
        one worker per species; use ``1`` for ordered diagnostic output.
    allow_unconverged_root
        Permit explicit diagnostic best-effort mixture output. By default an
        unconverged common-mu state is rejected before QOZ/HNC.
    allow_unconverged_aa
        Permit explicit diagnostic ion-structure continuation from a failed
        final full/external stage or a failed matching/capacity check.
        The production default rejects these inputs.
    qoz_screening_charge_rel_tol
        Relative screening-charge error allowed before QOZ/HNC. For mixtures
        the same fractional limit, scaled by the nuclear charge Z, applies to
        each background-subtracted source charge and the pseudoatom integral.
    hnc_bridge_model
        Optional one-component ionic closure. ``"none"`` is ordinary HNC;
        ``"rosenfeld_ashcroft"`` selects variational modified HNC with a
        hard-sphere Percus--Yevick bridge.
    show_progress
        Print the workflow report, including SCF ``d_n``/``d_v`` for a single
        species or common-chemical-potential trials and full spectra for a mixture.
    show_mu_progress
        Show mixture common-chemical-potential trials when the full report is off.
    debug
        Add charge, continuum, tail, mixer, and timing diagnostics to the
        compact report.
    save_state_npz
        Save a profile-selected portable NPZ state.  ``complete`` preserves
        the historical electronic/pseudoatom/QOZ/HNC payload; electronic-only
        summary and level profiles do not require an ion temperature.
    """

    temperature_ev: float
    rho_g_cc: float
    formula: str | None = None
    elements: list[int | str] | tuple[int | str, ...] | None = None
    counts: list[float] | tuple[float, ...] | None = None
    number_fraction: list[float] | tuple[float, ...] | None = None
    ion_temperature_ev: float | None = None
    electronic_model: str = "qm"
    # ``qm``: orbital KS average atom; ``tf``: finite-temperature
    # Thomas--Fermi full/external pseudoatom (Starrett--Saumon 2014).
    xc_model: str = "dirac"
    # dirac is dependency-free; pbe and libxc:<names> require pylibxc.
    gga_core_mode: str = "finite"
    gga_core_zr: float = 0.05

    aa_overrides: dict[str, Any] = field(default_factory=dict)
    species_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    run_mode: str = "full+ext"
    mu_e_tol: float = 1.0e-4
    # Outer mixture-coordinate tolerance; N>2 common-mu solves refine it
    # adaptively only when the physical mu_e_tol has not yet been reached.
    root_tol: float = 1.0e-4
    # New mixture evaluations for primary seeds and trial proposals. Binary
    # Brent refinement and multicomponent local refinement have separate budgets.
    root_maxfev: int = 20
    root_brent_maxiter: int = 16
    root_threshold_b3_surrogate_mode: str = "a_only_when_full_unresolved"
    root_threshold_refine_retry: bool = True
    allow_unconverged_root: bool = False
    allow_unconverged_aa: bool = False
    volume_weights_init: list[float] | tuple[float, ...] | None = None
    species_parallel_jobs: int | None = None
    # None selects one worker per mixture species; set 1 for ordered diagnostics.
    species_parallel_backend: str = "thread"

    show_progress: bool = True
    show_mu_progress: bool = False
    debug: bool = False
    # ``verbose`` is retained as a compatibility alias for ``debug``.
    verbose: bool = False

    save_data: bool = False
    save_output_dir: str | Path = "outputs"
    save_suffix: str = ""
    save_state_npz: bool = False
    # Save a profile-selected portable state.  Electronic-only profiles do not
    # require an ion-temperature or QOZ/HNC stage.
    save_state_path: str | Path | None = None
    state_export_profile: str = "complete"
    state_include_groups: tuple[str, ...] = ()
    state_r_max_bohr: float = 20.0
    state_k_max_bohr_inv: float = 20.0
    save_common_linear_grid: bool = True
    save_linear_n_points: int = 4096

    qoz_linear_n_points: int = 4096
    qoz_pad_factor: float = 2.0
    qoz_renormalize_nscr_to_zbar: bool = True
    qoz_screening_charge_rel_tol: float = 5.0e-2
    # Reject a raw finite-box screening charge this far from the pseudoatom
    # partition before scalar renormalization and QOZ/HNC.  The default matches
    # the electronic screening-tail diagnostic threshold.
    # Enforce the neutral-pseudoatom identities of Starrett & Saumon before
    # closing Eq. (15) on the actual DST lattice.  "screening_integral" keeps
    # the raw finite-box integral for diagnostics; "electronic" is legacy WS.
    qoz_zbar_mode: str = "pseudoatom_partition"
    qoz_response_chi0_model: str = "lindhard_fd"
    # Chabrier's finite-temperature jellium extension is the production
    # default validated against Starrett's CH1.36 Fig. 3 benchmark. Simpler
    # Hubbard and other LFC branches remain explicit diagnostic choices.
    qoz_response_lfc_model: str = "chabrier1990"
    qoz_high_k_taper_start_frac: float | None = 0.9

    hnc_mix: float = 0.03
    hnc_tol: float = 1.0e-4
    hnc_closure_transform_tol: float | None = None
    # Independent acceptance limit for
    # |S(k)-[1+n_i FT(g(r)-1)]| on the finite DST lattice.  None preserves
    # the historical max(10*hnc_tol, 1e-6) rule.  Keeping this separate from
    # hnc_tol lets a strongly coupled finite-box calculation demand a tight
    # nonlinear fixed-point residual without stopping early merely to widen
    # the transform-consistency allowance.
    hnc_max_iter: int = 160
    # "auto" first uses the mature direct Anderson one-component solver and
    # falls back to raw potential-strength continuation/Newton only if its
    # strict physical audit fails. Mixtures use matrix-free Newton directly.
    hnc_mixing_scheme: str = "auto"
    hnc_tail_points: int = 32
    # A hard clip on N=h-c changes the closure fixed point.  Keep the low-level
    # legacy guard available, but solve the unmodified equations in production.
    hnc_nodal_clip: float = 0.0
    # Production multicomponent calculations must solve the original OZ/HNC
    # equations.  Eigenvalue clipping is retained only as an explicitly
    # selected diagnostic aid in the low-level solver; it changes the fixed
    # point and can otherwise turn a finite-k instability into a plausible-
    # looking but nonphysical S_ij(k).
    hnc_s_projection_mode: str = "none"
    hnc_fallback_mixing_scheme: str | None = "newton_krylov"
    hnc_newton_max_iter: int = 60
    hnc_adaptive_continuation: bool = True
    hnc_min_scale_step: float = 2.0e-3
    hnc_max_stage_attempts: int = 32
    hnc_require_converged: bool = True
    # The legacy solver option subtracts a constant from the nodal N=h-c
    # tail, despite its historical name `enforce_h_tail_zero`.  The finite-box
    # shift slightly breaks S_ij = delta_ij + sqrt(n_i n_j) FT[g_ij-1], so the
    # high-level production path leaves it disabled and reports that identity.
    hnc_enforce_nodal_tail_zero: bool = False
    hnc_potential_scales: tuple[float, ...] = (0.05, 0.15, 0.35, 0.6, 0.8, 1.0)
    # ``rosenfeld_ashcroft`` selects the one-component variational modified
    # HNC closure.  Plain HNC remains the default and is bit-for-bit unchanged.
    hnc_bridge_model: str = "none"
    vmhnc_points_per_diameter: int = 256
    vmhnc_eta_bounds: tuple[float, float] = (0.05, 0.49)
    vmhnc_eta_tol: float = 1.0e-4

    def __post_init__(self) -> None:
        symbols, _ = resolve_plasma_composition(
            formula=self.formula,
            elements=self.elements,
            counts=self.counts,
            number_fraction=self.number_fraction,
        )
        self.species_overrides = _canonical_species_overrides(
            self.species_overrides, symbols
        )
        if len(symbols) > 1:
            _validate_species_overrides(self.aa_overrides, label="Common AA")
            for symbol, options in self.species_overrides.items():
                _validate_species_overrides(options, label=f"Species {symbol}")
        if not 0.0 <= float(self.temperature_ev) < np.inf:
            raise ValueError("temperature_ev must be non-negative.")
        if not 0.0 < float(self.rho_g_cc) < np.inf:
            raise ValueError("rho_g_cc must be positive.")
        self.electronic_model = _normalize_electronic_model(self.electronic_model)
        self.gga_core_mode = str(self.gga_core_mode).strip().lower()
        if self.gga_core_mode not in {"finite", "strict"}:
            raise ValueError("gga_core_mode must be 'finite' or 'strict'.")
        if not np.isfinite(float(self.gga_core_zr)) or float(self.gga_core_zr) <= 0.0:
            raise ValueError("gga_core_zr must be finite and positive.")
        if not (0.0 < self.mu_e_tol < np.inf and 0.0 < self.root_tol < np.inf):
            raise ValueError("mu_e_tol and root_tol must be positive.")
        if (
            self.hnc_closure_transform_tol is not None
            and not 0.0 < float(self.hnc_closure_transform_tol) < np.inf
        ):
            raise ValueError("hnc_closure_transform_tol must be positive.")
        if int(self.root_maxfev) < 4:
            raise ValueError("root_maxfev must be at least 4.")
        if int(self.root_brent_maxiter) < 1:
            raise ValueError("root_brent_maxiter must be at least 1.")
        if str(self.root_threshold_b3_surrogate_mode).strip().lower() not in (
            "off",
            "a_only_when_full_unresolved",
        ):
            raise ValueError(
                "root_threshold_b3_surrogate_mode must be 'off' or "
                "'a_only_when_full_unresolved'."
            )
        if self.ion_temperature_ev is not None and not (
            0.0 <= float(self.ion_temperature_ev) < np.inf
        ):
            raise ValueError("ion_temperature_ev must be non-negative when provided.")
        if bool(self.save_state_npz):
            from otter.io.state import StateExportOptions

            state_options = StateExportOptions(
                profile=self.state_export_profile,
                include_groups=tuple(self.state_include_groups),
                r_max_bohr=float(self.state_r_max_bohr),
                k_max_bohr_inv=float(self.state_k_max_bohr_inv),
            )
            self.state_export_profile = state_options.profile
            self.state_include_groups = tuple(state_options.include_groups)
            if state_options.requires_ion_stage and self.ion_temperature_ev is None:
                raise ValueError(
                    "save_state_npz requires ion_temperature_ev for profile "
                    f"{state_options.profile!r} and its QOZ/HNC data groups."
                )
        if float(self.state_r_max_bohr) <= 0.0:
            raise ValueError("state_r_max_bohr must be positive.")
        if float(self.state_k_max_bohr_inv) <= 0.0:
            raise ValueError("state_k_max_bohr_inv must be positive.")
        if int(self.qoz_linear_n_points) < 32:
            raise ValueError("qoz_linear_n_points must be at least 32.")
        if float(self.qoz_pad_factor) < 1.0:
            raise ValueError("qoz_pad_factor must be >= 1.")
        if (
            not np.isfinite(float(self.qoz_screening_charge_rel_tol))
            or float(self.qoz_screening_charge_rel_tol) <= 0.0
        ):
            raise ValueError(
                "qoz_screening_charge_rel_tol must be finite and positive."
            )
        qoz_zbar_mode_key = str(self.qoz_zbar_mode).strip().lower().replace("-", "_")
        if qoz_zbar_mode_key not in {
            "pseudoatom_partition",
            "partition",
            "pa_partition",
            "z_minus_qion_all",
            "screening_integral",
            "nscr_integral",
            "eq15_raw",
            "electronic",
            "aa",
            "legacy",
        }:
            raise ValueError(
                "qoz_zbar_mode must be 'pseudoatom_partition', "
                "'screening_integral', or 'electronic'."
            )
        if qoz_zbar_mode_key in {
            "pseudoatom_partition",
            "partition",
            "pa_partition",
            "z_minus_qion_all",
        } and not bool(self.qoz_renormalize_nscr_to_zbar):
            raise ValueError(
                "pseudoatom_partition requires qoz_renormalize_nscr_to_zbar=True "
                "so Eq. (15) is closed on the QOZ lattice."
            )
        if self.qoz_high_k_taper_start_frac is not None and not (
            0.0 < float(self.qoz_high_k_taper_start_frac) < 1.0
        ):
            raise ValueError(
                "qoz_high_k_taper_start_frac must lie in (0, 1) when provided."
            )
        if not 0.0 < float(self.hnc_tol) < np.inf:
            raise ValueError("hnc_tol must be positive.")
        if int(self.hnc_max_iter) < 4:
            raise ValueError("hnc_max_iter must be at least 4.")
        if str(self.hnc_mixing_scheme).strip().lower() not in {
            "auto",
            "picard",
            "anderson",
            "newton_krylov",
        }:
            raise ValueError(
                "hnc_mixing_scheme must be 'auto', 'picard', 'anderson', or "
                "'newton_krylov'."
            )
        if str(self.hnc_s_projection_mode).strip().lower().replace("-", "_") not in {
            "none",
            "raw",
            "clip",
        }:
            raise ValueError("hnc_s_projection_mode must be 'none' or 'clip'.")
        if len(symbols) > 1:
            scales = np.asarray(self.hnc_potential_scales, dtype=float)
            if (
                scales.ndim != 1 or not scales.size or scales[-1] != 1.0
                or not np.all(np.isfinite(scales)) or scales[0] <= 0.0
                or np.any(np.diff(scales) <= 0.0)
            ):
                raise ValueError(
                    "Mixture hnc_potential_scales must be finite, positive, "
                    "strictly increasing and end at 1.0."
                )
        if float(self.hnc_min_scale_step) <= 0.0:
            raise ValueError("hnc_min_scale_step must be positive.")
        if float(self.hnc_nodal_clip) < 0.0:
            raise ValueError("hnc_nodal_clip must be non-negative.")
        if int(self.hnc_max_stage_attempts) < len(tuple(self.hnc_potential_scales)):
            raise ValueError(
                "hnc_max_stage_attempts must be at least len(hnc_potential_scales)."
            )
        if int(self.hnc_newton_max_iter) < 2:
            raise ValueError("hnc_newton_max_iter must be at least 2.")
        bridge_key = str(self.hnc_bridge_model).strip().lower().replace("-", "_")
        if bridge_key in {"hnc", "off"}:
            bridge_key = "none"
        elif bridge_key in {"ra", "vmhnc", "rosenfeld_ashcroft_vmhnc"}:
            bridge_key = "rosenfeld_ashcroft"
        if bridge_key not in {"none", "rosenfeld_ashcroft"}:
            raise ValueError("hnc_bridge_model must be 'none' or 'rosenfeld_ashcroft'.")
        self.hnc_bridge_model = bridge_key
        if int(self.vmhnc_points_per_diameter) < 32:
            raise ValueError("vmhnc_points_per_diameter must be at least 32.")
        eta_low, eta_high = (float(value) for value in self.vmhnc_eta_bounds)
        if not 0.0 < eta_low < eta_high < 0.5:
            raise ValueError("vmhnc_eta_bounds must satisfy 0 < low < high < 0.5.")
        self.vmhnc_eta_bounds = (eta_low, eta_high)
        if float(self.vmhnc_eta_tol) <= 0.0:
            raise ValueError("vmhnc_eta_tol must be positive.")
        if bridge_key != "none" and self.ion_temperature_ev is not None:
            if len(symbols) != 1:
                raise ValueError(
                    "Rosenfeld--Ashcroft VMHNC is currently implemented only "
                    "for one-component ion fluids."
                )
            if float(self.ion_temperature_ev) <= 0.0:
                raise ValueError(
                    "Rosenfeld--Ashcroft VMHNC requires a positive ion temperature."
                )
        if str(self.run_mode).strip().lower() not in ("full", "full+ext", "full_ext"):
            raise ValueError("run_mode must be 'full' or 'full+ext'.")
        if (
            self.ion_temperature_ev is not None
            and str(self.run_mode).strip().lower() == "full"
        ):
            raise ValueError(
                "Ion-structure workflow requires run_mode='full+ext' to provide n_scr."
            )

    @property
    def resolved_hnc_closure_tol(self) -> float:
        """Absolute tolerance on the dimensionless g/S transform mismatch."""
        if self.hnc_closure_transform_tol is not None:
            return float(self.hnc_closure_transform_tol)
        return max(10.0 * float(self.hnc_tol), 1.0e-6)

    @property
    def citation_keys(self) -> tuple[str, ...]:
        """Primary papers for the selected electronic and QOZ models."""
        symbols, counts = resolve_plasma_composition(
            formula=self.formula, elements=self.elements, counts=self.counts,
            number_fraction=self.number_fraction,
        )
        electronic = _electronic_config(self, symbols=symbols, counts=counts)
        if self.ion_temperature_ev is None:
            return electronic.citation_keys
        response = QOZResponseOptions(
            chi0_model=self.qoz_response_chi0_model,
            lfc_model=self.qoz_response_lfc_model,
        )
        keys = [*electronic.citation_keys, *response.citation_keys]
        if str(self.hnc_bridge_model) == "rosenfeld_ashcroft":
            keys.extend(
                (
                    "RosenfeldAshcroft1979",
                    "Rosenfeld1986",
                    "Faussurier2004",
                    "Wertheim1963",
                    "Thiele1963",
                    "CarnahanStarling1969",
                    "Henderson2009",
                    "SmithHenderson1970",
                    "LuccoCastelloTolias2021",
                )
            )
        return tuple(dict.fromkeys(keys))

    def solve(self) -> dict[str, Any]:
        """Run this configuration through :func:`solve_plasma_workflow`."""
        return solve_plasma_workflow(self)


def _common_aa_overrides(cfg: PlasmaWorkflowConfig) -> dict[str, Any]:
    """Resolve electronic and XC settings shared by IS and SC average atoms."""
    aa_overrides = dict(cfg.aa_overrides)
    configured_model = aa_overrides.pop("electronic_model", None)
    if configured_model is not None:
        configured_key = _normalize_electronic_model(configured_model)
        if configured_key != str(cfg.electronic_model):
            raise ValueError(
                "Conflicting electronic_model values in PlasmaWorkflowConfig "
                "and aa_overrides."
            )
    aa_overrides["electronic_model"] = str(cfg.electronic_model)
    configured_xc_model = aa_overrides.pop("xc_model", None)
    if (
        configured_xc_model is not None
        and str(configured_xc_model).strip().lower()
        != str(cfg.xc_model).strip().lower()
    ):
        raise ValueError(
            "Conflicting xc_model values in PlasmaWorkflowConfig and aa_overrides."
        )
    aa_overrides["xc_model"] = str(cfg.xc_model)
    configured_gga_core_mode = aa_overrides.pop("gga_core_mode", None)
    if (
        configured_gga_core_mode is not None
        and str(configured_gga_core_mode).strip().lower()
        != str(cfg.gga_core_mode).strip().lower()
    ):
        raise ValueError(
            "Conflicting gga_core_mode values in PlasmaWorkflowConfig and "
            "aa_overrides."
        )
    configured_gga_core_zr = aa_overrides.pop("gga_core_zr", None)
    if configured_gga_core_zr is not None and not np.isclose(
        float(configured_gga_core_zr), float(cfg.gga_core_zr)
    ):
        raise ValueError(
            "Conflicting gga_core_zr values in PlasmaWorkflowConfig and "
            "aa_overrides."
        )
    aa_overrides["gga_core_mode"] = str(cfg.gga_core_mode)
    aa_overrides["gga_core_zr"] = float(cfg.gga_core_zr)
    return aa_overrides


def _electronic_config(
    cfg: PlasmaWorkflowConfig,
    *,
    symbols: list[str],
    counts: list[float],
) -> FullExternalConfig | MixtureConfig:
    """Resolve the same AA options for the solver and its cited methods."""
    aa_overrides = _common_aa_overrides(cfg)
    if len(symbols) == 1:
        return FullExternalConfig(
            element=str(symbols[0]),
            temperature_ev=float(cfg.temperature_ev),
            rho_g_cc=float(cfg.rho_g_cc),
            run_mode=str(cfg.run_mode),
            show_scf_progress=bool(cfg.show_progress),
            show_summary=bool(cfg.show_progress),
            debug=bool(cfg.debug or cfg.verbose),
            verbose=bool(cfg.verbose),
            save_data=bool(cfg.save_data),
            save_output_dir=cfg.save_output_dir,
            save_suffix=str(cfg.save_suffix),
            **aa_overrides,
        )

    return MixtureConfig(
        species=list(symbols),
        counts=[float(val) for val in counts],
        temperature_ev=float(cfg.temperature_ev),
        rho_g_cc=float(cfg.rho_g_cc),
        aa_overrides=aa_overrides,
        species_overrides={
            key: dict(val) for key, val in cfg.species_overrides.items()
        },
        mu_e_tol=float(cfg.mu_e_tol),
        root_tol=float(cfg.root_tol),
        root_maxfev=int(cfg.root_maxfev),
        root_brent_maxiter=int(cfg.root_brent_maxiter),
        root_threshold_b3_surrogate_mode=str(cfg.root_threshold_b3_surrogate_mode),
        root_threshold_refine_retry=bool(cfg.root_threshold_refine_retry),
        allow_unconverged_root=bool(cfg.allow_unconverged_root),
        volume_weights_init=(
            None
            if cfg.volume_weights_init is None
            else [float(val) for val in cfg.volume_weights_init]
        ),
        show_progress=bool(cfg.show_progress),
        show_mu_progress=bool(cfg.show_mu_progress),
        debug=bool(cfg.debug or cfg.verbose),
        verbose=bool(cfg.verbose),
        final_run_mode=str(cfg.run_mode),
        species_parallel_jobs=_species_parallel_jobs_default(cfg, len(symbols)),
        species_parallel_backend=str(cfg.species_parallel_backend),
        save_data=bool(cfg.save_data),
        save_output_dir=cfg.save_output_dir,
        save_suffix=str(cfg.save_suffix),
        save_common_linear_grid=bool(cfg.save_common_linear_grid),
        save_linear_n_points=int(cfg.save_linear_n_points),
    )


def _solve_electronic_structure(
    cfg: PlasmaWorkflowConfig, *, symbols: list[str], counts: list[float],
) -> tuple[str, dict[str, Any]]:
    config = _electronic_config(cfg, symbols=symbols, counts=counts)
    if isinstance(config, MixtureConfig):
        return "mixture", solve_mixture_full_then_ext(config)
    return "single_species", solve_full_then_external(config)


def _screening_density_for_qoz(
    final: dict[str, Any],
) -> tuple[np.ndarray, str]:
    """
    Return the canonical screening density used by QOZ.

    Older electronic caches may contain an applied ``constrained_b3``
    post-process that overwrote ``n_scr`` while preserving the defining
    ``n_full-n_ext-n_ion`` profile as ``n_scr_raw``.  That fitted profile was
    not obtained from the external electronic SCF and can generate a
    threshold-dependent low-k potential.  Recover the canonical profile when
    such a cache is encountered.  New results never overwrite ``n_scr`` and
    therefore take the ordinary branch below.

    Caches produced before the diffuse-threshold fix are also upgraded from
    their saved pre-B3 full/external profiles.  This retains the converged AA
    state while applying the same paired total-density Appendix-B closure used
    by new electronic solves.
    """
    threshold_closed, threshold_meta = (
        _reclose_legacy_diffuse_threshold_pseudoatom_for_qoz(final)
    )
    if bool(threshold_meta.get("legacy_qoz_compatibility_reclosure", False)):
        return (
            np.asarray(threshold_closed["n_scr"], dtype=float),
            "n_full_minus_n_ext_diffuse_threshold_b3_reclosure",
        )
    threshold_source = str(
        threshold_closed.get("qoz_screening_density_source", "")
    ).strip()
    if threshold_source:
        return np.asarray(threshold_closed["n_scr"], dtype=float), threshold_source

    repair = final.get("screening_tail_repair", {})
    repair = dict(repair) if isinstance(repair, dict) else {}
    if bool(repair.get("applied", False)) and "n_scr_raw" in final:
        raw = np.asarray(final["n_scr_raw"], dtype=float)
        current = np.asarray(final["n_scr"], dtype=float)
        if raw.shape == current.shape and np.all(np.isfinite(raw)):
            return raw, "n_scr_raw_legacy_repair_bypass"
    return np.asarray(final["n_scr"], dtype=float), "n_scr"


def _one_component_ion_structure(
    cfg: PlasmaWorkflowConfig,
    *,
    species_entry: dict[str, Any],
) -> dict[str, Any]:
    """Run one-component QOZ/HNC from one single-species AA/full+ext result."""
    final = dict(species_entry["result"])
    r_src = np.asarray(final["r"], dtype=float)
    r_work = _build_qoz_linear_grid(
        r_max=float(r_src[-1]),
        n_linear=int(cfg.qoz_linear_n_points),
        pad_factor=float(cfg.qoz_pad_factor),
    )
    transform = precompute_dst_lattice_transform_like(r_work)
    r = np.asarray(transform.r, dtype=float)
    k = np.asarray(transform.k, dtype=float)
    n_scr_src, screening_density_source = _screening_density_for_qoz(final)
    zbar_electronic = float(final["zbar"])
    q_scr_native_raw = float(radial_charge_trapezoid(r_src, n_scr_src))
    if "zbar_partition" in final and np.isfinite(float(final["zbar_partition"])):
        zbar_partition = float(final["zbar_partition"])
    elif "n_ion" in final and "Z" in species_entry:
        zbar_partition = float(species_entry["Z"]) - float(
            radial_charge_trapezoid(r_src, np.asarray(final["n_ion"], dtype=float))
        )
    else:
        mode_key = str(cfg.qoz_zbar_mode).strip().lower().replace("-", "_")
        if mode_key in {
            "pseudoatom_partition",
            "partition",
            "pa_partition",
            "z_minus_qion_all",
        }:
            raise ValueError(
                "The pseudoatom_partition QOZ convention requires zbar_partition "
                "or both Z and the native n_ion profile; this electronic cache is incompatible."
            )
        zbar_partition = np.nan
    zbar_qoz = float(
        qoz_zbar_from_nscr(
            r_src,
            n_scr_src,
            partition_zbar=zbar_partition,
            electronic_zbar=zbar_electronic,
            mode=str(cfg.qoz_zbar_mode),
        )
    )
    n_scr = _interp_profile_linear(
        r_src=r_src,
        y_src=n_scr_src,
        r_dst=r,
        right_value=0.0,
    )
    n_ion_r = _interp_profile_linear(
        r_src=r_src,
        y_src=np.asarray(final["n_ion"], dtype=float),
        r_dst=r,
        right_value=0.0,
    )
    n_ion_k = np.asarray(radial_forward(n_ion_r, transform), dtype=float)
    charge_fix = enforce_screening_charge_consistency(
        r,
        n_scr,
        zbar=zbar_qoz,
        renormalize=bool(cfg.qoz_renormalize_nscr_to_zbar),
        transform=transform,
    )
    ion_temperature_ha = float(cfg.ion_temperature_ev) * EV_TO_HA
    t_qoz = time.perf_counter()
    qoz = build_effective_vii_from_nscr(
        r=r,
        n_scr=charge_fix.n_scr_r,
        zbar=zbar_qoz,
        n_i=float(1.0 / float(species_entry["volume_bohr3"])),
        ion_temperature_ha=ion_temperature_ha,
        k=k,
        transform=transform,
        options=QOZPotentialOptions(
            response=QOZResponseOptions(
                chi0_model=str(cfg.qoz_response_chi0_model),
                lfc_model=str(cfg.qoz_response_lfc_model),
                electron_temperature_ha=float(cfg.temperature_ev) * EV_TO_HA,
            ),
            high_k_taper_start_frac=(
                None
                if cfg.qoz_high_k_taper_start_frac is None
                else float(cfg.qoz_high_k_taper_start_frac)
            ),
        ),
    )
    v_ie_k, v_ee_k, c_ie_k, c_ee_k = _qoz_electron_channels(
        qoz,
        k=k,
        electron_temperature_ha=float(cfg.temperature_ev) * EV_TO_HA,
        ion_temperature_ha=ion_temperature_ha,
    )
    v_ie_r = np.asarray(radial_inverse(v_ie_k, transform), dtype=float)
    v_ee_r = np.asarray(radial_inverse(v_ee_k, transform), dtype=float)
    c_ie_r = np.asarray(radial_inverse(c_ie_k, transform), dtype=float)
    c_ee_r = np.asarray(radial_inverse(c_ee_k, transform), dtype=float)
    qoz_build_s = time.perf_counter() - t_qoz
    t_hnc = time.perf_counter()
    direct_mixing_scheme = (
        "anderson"
        if str(cfg.hnc_mixing_scheme).strip().lower() in {"auto", "newton_krylov"}
        else str(cfg.hnc_mixing_scheme)
    )
    bridge_model = str(cfg.hnc_bridge_model)
    vmhnc_result = None
    if bridge_model == "rosenfeld_ashcroft":
        vmhnc_result = solve_vmhnc(
            r,
            k,
            np.asarray(qoz.vii_r, dtype=float),
            transform,
            float(1.0 / float(species_entry["volume_bohr3"])),
            ion_temperature_ha,
            points_per_diameter=int(cfg.vmhnc_points_per_diameter),
            eta_bounds=tuple(float(value) for value in cfg.vmhnc_eta_bounds),
            eta_tol=float(cfg.vmhnc_eta_tol),
            hnc_mix=float(cfg.hnc_mix),
            hnc_tol=float(cfg.hnc_tol),
            hnc_max_iter=int(cfg.hnc_max_iter),
            hnc_newton_max_iter=int(cfg.hnc_newton_max_iter),
            hnc_tail_points=int(cfg.hnc_tail_points),
            hnc_potential_scales=tuple(
                float(value) for value in cfg.hnc_potential_scales
            ),
            hnc_min_scale_step=float(cfg.hnc_min_scale_step),
            hnc_max_stage_attempts=int(cfg.hnc_max_stage_attempts),
        )
        g_r = np.asarray(vmhnc_result.g_r, dtype=float)
        s_k = np.asarray(vmhnc_result.s_k, dtype=float)
        h_r = np.asarray(vmhnc_result.h_r, dtype=float)
        c_r = np.asarray(vmhnc_result.c_r, dtype=float)
        residual_history = list(vmhnc_result.hnc_residual_history)
    else:
        g_r, s_k, h_r, c_r, residual_history = hnc_solver(
            r,
            k,
            qoz.vii_r,
            transform,
            float(1.0 / float(species_entry["volume_bohr3"])),
            ion_temperature_ha,
            mix=float(cfg.hnc_mix),
            tol=float(cfg.hnc_tol),
            max_iter=int(cfg.hnc_max_iter),
            mixing_scheme=direct_mixing_scheme,
            tail_points=int(cfg.hnc_tail_points),
            c_map_clip=float(cfg.hnc_nodal_clip),
            enforce_h_tail_zero=bool(cfg.hnc_enforce_nodal_tail_zero),
        )
    closure_tol = cfg.resolved_hnc_closure_tol

    def _diagnose_one_component_hnc(
        g_value: np.ndarray,
        s_value: np.ndarray,
        history_value: list[float],
    ) -> dict[str, float | bool]:
        """Audit one returned iterate against the strict production gates."""
        g_arr_local = np.asarray(g_value, dtype=float)
        s_arr_local = np.asarray(s_value, dtype=float)
        s_from_g_local = 1.0 + float(
            1.0 / float(species_entry["volume_bohr3"])
        ) * radial_forward(g_arr_local - 1.0, transform)
        closure_local = float(
            np.max(np.abs(s_arr_local - np.asarray(s_from_g_local, dtype=float)))
        )
        residual_local = np.asarray(history_value, dtype=float)
        best_residual_local = float(
            np.min(residual_local[np.isfinite(residual_local)])
            if np.any(np.isfinite(residual_local))
            else np.inf
        )
        s_min_local = (
            float(np.min(s_arr_local)) if np.all(np.isfinite(s_arr_local)) else -np.inf
        )
        s_max_local = (
            float(np.max(s_arr_local)) if np.all(np.isfinite(s_arr_local)) else np.inf
        )
        g_min_local = (
            float(np.min(g_arr_local)) if np.all(np.isfinite(g_arr_local)) else -np.inf
        )
        g_tail_local = float(
            np.mean(
                g_arr_local[-min(max(int(cfg.hnc_tail_points), 8), g_arr_local.size) :]
            )
        )
        converged_local = bool(
            residual_local.size > 0
            and best_residual_local <= float(cfg.hnc_tol)
            and np.all(np.isfinite(g_arr_local))
            and g_min_local >= 0.0
            and np.all(np.isfinite(s_arr_local))
            and s_min_local > 0.0
            and closure_local <= closure_tol
        )
        return {
            "converged": converged_local,
            "best_residual": best_residual_local,
            "s_min": s_min_local,
            "s_max": s_max_local,
            "g_min": g_min_local,
            "g_tail_mean": g_tail_local,
            "closure_transform_max_abs": closure_local,
        }

    primary_hnc = _diagnose_one_component_hnc(g_r, s_k, residual_history)
    fallback_used = False
    stage_meta: list[dict[str, float | bool | str]] = (
        []
        if vmhnc_result is None
        else [dict(stage) for stage in vmhnc_result.hnc_stage_meta]
    )
    hnc_solver_path = (
        f"direct_{direct_mixing_scheme}"
        if vmhnc_result is None
        else "vmhnc_newton_krylov"
    )

    # Strongly coupled one-component states can have a physical HNC root even
    # when a cold start at the full pair potential stalls on an inadmissible
    # branch.  The mixture workflow already handles this by continuing the
    # potential strength and warm-starting each accepted stage.  Apply the
    # same raw OZ/HNC equations in a 1x1 matrix representation only after the
    # mature direct solver fails, so established direct solutions are
    # unchanged.  Potential-strength continuation is an Otter numerical
    # method; Newton iteration for strongly coupled HNC is discussed by
    # Starrett et al., Phys. Rev. E 90, 033110 (2014), Sec. III.
    if (
        bridge_model == "none"
        and not bool(primary_hnc["converged"])
        and cfg.hnc_fallback_mixing_scheme is not None
    ):
        requested_scheme = str(cfg.hnc_mixing_scheme).strip().lower()
        continuation_scheme = (
            "newton_krylov" if requested_scheme == "auto" else requested_scheme
        )
        try:
            (
                g_matrix,
                s_matrix,
                h_matrix,
                c_matrix,
                residual_history,
                stage_meta,
            ) = hnc_solver_multicomponent_continuation(
                r,
                k,
                np.asarray(qoz.vii_r, dtype=float)[None, None, :],
                transform,
                np.asarray(
                    [1.0 / float(species_entry["volume_bohr3"])],
                    dtype=float,
                ),
                ion_temperature_ha,
                potential_scales=tuple(float(val) for val in cfg.hnc_potential_scales),
                closure_transform_tol=cfg.resolved_hnc_closure_tol,
                mix=float(cfg.hnc_mix),
                tol=float(cfg.hnc_tol),
                max_iter=int(cfg.hnc_max_iter),
                mixing_scheme=continuation_scheme,
                tail_points=int(cfg.hnc_tail_points),
                c_map_clip=float(cfg.hnc_nodal_clip),
                enforce_h_tail_zero=bool(cfg.hnc_enforce_nodal_tail_zero),
                s_min_floor=1.0e-8,
                s_max_ceil=1.0e6,
                s_projection_mode=str(cfg.hnc_s_projection_mode),
                adaptive=bool(cfg.hnc_adaptive_continuation),
                min_scale_step=float(cfg.hnc_min_scale_step),
                max_stage_attempts=int(cfg.hnc_max_stage_attempts),
                require_converged=bool(cfg.hnc_require_converged),
                fallback_mixing_scheme=cfg.hnc_fallback_mixing_scheme,
                newton_max_iter=int(cfg.hnc_newton_max_iter),
            )
        except RuntimeError as exc:
            if bool(cfg.hnc_require_converged):
                raise RuntimeError(
                    "One-component OZ/HNC direct solve failed and its "
                    f"potential-strength continuation failed: {exc}"
                ) from exc
        else:
            g_r = np.asarray(g_matrix[0, 0], dtype=float)
            s_k = np.asarray(s_matrix[0, 0], dtype=float)
            h_r = np.asarray(h_matrix[0, 0], dtype=float)
            c_r = np.asarray(c_matrix[0, 0], dtype=float)
            fallback_used = True
            hnc_solver_path = (
                f"direct_{direct_mixing_scheme}->continuation_" f"{continuation_scheme}"
            )

    hnc_solve_s = time.perf_counter() - t_hnc
    final_hnc = _diagnose_one_component_hnc(g_r, s_k, residual_history)
    closure_transform_max_abs = float(final_hnc["closure_transform_max_abs"])
    hnc_best_residual = float(final_hnc["best_residual"])
    hnc_s_min = float(final_hnc["s_min"])
    hnc_s_max = float(final_hnc["s_max"])
    hnc_g_min = float(final_hnc["g_min"])
    hnc_g_tail_mean = float(final_hnc["g_tail_mean"])
    hnc_converged = bool(final_hnc["converged"])
    if bool(cfg.hnc_require_converged) and not hnc_converged:
        raise RuntimeError(
            "One-component OZ/HNC did not reach a physical fixed point: "
            f"best residual={hnc_best_residual:.3e} "
            f"(tol={float(cfg.hnc_tol):.3e}), "
            f"min S(k)={hnc_s_min:.3e}, max S(k)={hnc_s_max:.3e}, "
            f"min g(r)={hnc_g_min:.3e}, tail mean g(r)={hnc_g_tail_mean:.6f}, "
            f"closure mismatch={closure_transform_max_abs:.3e} "
            f"(limit={closure_tol:.3e}). "
            "The returned iterate would only be a diagnostic map, not a "
            "production HNC solution. Set hnc_require_converged=False only "
            "for explicit diagnostic output."
        )
    gij_r = np.asarray(g_r, dtype=float)[None, None, :]
    sij_k = np.asarray(s_k, dtype=float)[None, None, :]
    hij_r = np.asarray(h_r, dtype=float)[None, None, :]
    cij_r = np.asarray(c_r, dtype=float)[None, None, :]
    vij_r = np.asarray(qoz.vii_r, dtype=float)[None, None, :]
    vij_k = np.asarray(qoz.vii_k, dtype=float)[None, None, :]
    return {
        "kind": "one_component",
        "sij_convention": "ashcroft_langreth",
        "species": [str(species_entry["element"])],
        "r": r,
        "k": k,
        "n_scr_r": np.asarray(charge_fix.n_scr_r, dtype=float),
        "n_scr_k": np.asarray(qoz.n_scr_k, dtype=float),
        "q_k": np.asarray(qoz.n_scr_k, dtype=float),
        "n_ion_r": n_ion_r,
        "n_ion_k": n_ion_k,
        "f_k": n_ion_k,
        "screening_density_source": str(screening_density_source),
        "zbar": float(zbar_qoz),
        "zbar_qoz": float(zbar_qoz),
        "zbar_partition": float(zbar_partition),
        "zbar_screening_integral_raw": float(q_scr_native_raw),
        "zbar_aa_ws": float(zbar_electronic),
        "zbar_electronic": float(zbar_electronic),
        "qoz_zbar_mode": str(cfg.qoz_zbar_mode),
        "qoz_response_chi0_model": str(cfg.qoz_response_chi0_model),
        "qoz_response_lfc_model": str(cfg.qoz_response_lfc_model),
        "hnc_bridge_model": bridge_model,
        "bridge_r": (
            np.zeros_like(r)
            if vmhnc_result is None
            else np.asarray(vmhnc_result.bridge_r, dtype=float)
        ),
        "hnc_effective_potential_r": (
            np.asarray(qoz.vii_r, dtype=float)
            if vmhnc_result is None
            else np.asarray(vmhnc_result.effective_potential_r, dtype=float)
        ),
        "vmhnc_eta": (None if vmhnc_result is None else float(vmhnc_result.eta)),
        "vmhnc_sigma_bohr": (
            None if vmhnc_result is None else float(vmhnc_result.sigma_bohr)
        ),
        "vmhnc_variational_residual": (
            None if vmhnc_result is None else float(vmhnc_result.variational_residual)
        ),
        "vmhnc_eta_history": (
            []
            if vmhnc_result is None
            else [dict(item) for item in vmhnc_result.eta_history]
        ),
        "n_i": float(1.0 / float(species_entry["volume_bohr3"])),
        "gii_r": np.asarray(g_r, dtype=float),
        "sii_k": np.asarray(s_k, dtype=float),
        "gij_r": gij_r,
        "sij_k": sij_k,
        "hii_r": np.asarray(h_r, dtype=float),
        "cii_r": np.asarray(c_r, dtype=float),
        "hij_r": hij_r,
        "cij_r": cij_r,
        "vii_r": np.asarray(qoz.vii_r, dtype=float),
        "vii_k": np.asarray(qoz.vii_k, dtype=float),
        "vij_r": vij_r,
        "vij_k": vij_k,
        "v_ie_k": np.asarray(v_ie_k, dtype=float),
        "v_ei_k": np.asarray(v_ie_k, dtype=float),
        "v_ee_k": np.asarray(v_ee_k, dtype=float),
        "c_ie_k": np.asarray(c_ie_k, dtype=float),
        "c_ee_k": np.asarray(c_ee_k, dtype=float),
        "v_ie_r": v_ie_r,
        "v_ei_r": v_ie_r,
        "v_ee_r": v_ee_r,
        "c_ie_r": c_ie_r,
        "c_ee_r": c_ee_r,
        "chi_ee_k": np.asarray(qoz.chi_ee_k, dtype=float),
        "chi0_k": np.asarray(qoz.chi0_k, dtype=float),
        "G_ee_k": np.asarray(qoz.gee_k, dtype=float),
        # Compatibility aliases for G_ee_k.
        "gee_k": np.asarray(qoz.gee_k, dtype=float),
        "g_ee_k": np.asarray(qoz.gee_k, dtype=float),
        "qoz_build_s": float(qoz_build_s),
        "hnc_solve_s": float(hnc_solve_s),
        "hnc_iters": int(len(residual_history)),
        "hnc_converged": bool(hnc_converged),
        "hnc_best_residual": float(hnc_best_residual),
        "hnc_output_residual": float(hnc_best_residual),
        "hnc_s_min": float(hnc_s_min),
        "hnc_s_max": float(hnc_s_max),
        "hnc_g_min": float(hnc_g_min),
        "hnc_g_tail_mean": float(hnc_g_tail_mean),
        "hnc_require_converged": bool(cfg.hnc_require_converged),
        "hnc_solver_path": str(hnc_solver_path),
        "hnc_fallback_used": bool(fallback_used),
        "hnc_primary_converged": bool(primary_hnc["converged"]),
        "hnc_primary_best_residual": float(primary_hnc["best_residual"]),
        "hnc_primary_s_min": float(primary_hnc["s_min"]),
        "hnc_primary_s_max": float(primary_hnc["s_max"]),
        "hnc_primary_closure_transform_max_abs": float(
            primary_hnc["closure_transform_max_abs"]
        ),
        "stage_meta": [dict(stage) for stage in stage_meta],
        "ion_total_s": float(qoz_build_s + hnc_solve_s),
        "residual_history": list(residual_history),
        "closure_transform_max_abs": float(closure_transform_max_abs),
        "closure_transform_tol": float(closure_tol),
        "hnc_mixing_scheme": str(hnc_solver_path),
        "hnc_nodal_clip": float(cfg.hnc_nodal_clip),
        "hnc_enforce_nodal_tail_zero": bool(cfg.hnc_enforce_nodal_tail_zero),
        "charge_fix": {
            "q_scr_raw": float(charge_fix.q_scr_raw),
            "q_scr_used": float(charge_fix.q_scr_used),
            "q_scr_rel": float(charge_fix.q_scr_rel),
            "normalization_measure": str(charge_fix.normalization_measure),
            "scale_factor": float(charge_fix.scale_factor),
            "total_scale_factor": float(charge_fix.scale_factor),
            "q_scr_trapz_raw": float(charge_fix.q_scr_trapz_raw),
            "q_scr_trapz_used": float(charge_fix.q_scr_trapz_used),
            "q_scr_dst_raw": float(charge_fix.q_scr_dst_raw),
            "q_scr_dst_used": float(charge_fix.q_scr_dst_used),
            "zbar_target": float(zbar_qoz),
            "zbar_partition": float(zbar_partition),
            "q_scr_native_raw": float(q_scr_native_raw),
            "pa_charge_residual_native": float(q_scr_native_raw - zbar_partition),
            "zbar_aa_ws": float(zbar_electronic),
            "zbar_electronic": float(zbar_electronic),
            "zbar_target_source": str(cfg.qoz_zbar_mode),
        },
    }


@dataclass(frozen=True)
class PreparedMulticomponentIonStructure:
    """Reusable, ion-temperature-independent input to mixture HNC solves.

    The electronic response, screening transforms, and effective pair
    potential are fixed by the electronic state at ``T_e``.  Only the HNC
    coupling ``V_ij / T_i`` and the electron-ion direct correlation change
    across an ion-temperature scan.  Keeping this intermediate object out of
    the exported state format avoids duplicating large arrays on disk.
    """

    qoz_signature: tuple[Any, ...]
    electronic_signature: tuple[Any, ...]
    species: tuple[str, ...]
    r: np.ndarray
    k: np.ndarray
    transform: Any
    n_scr_r: np.ndarray
    n_ion_r: np.ndarray
    n_ion_k: np.ndarray
    screening_density_source: tuple[str, ...]
    zbar: np.ndarray
    zbar_partition: np.ndarray
    q_scr_native_raw: np.ndarray
    zbar_electronic: np.ndarray
    n_i: np.ndarray
    charge_fix: Any
    qoz: Any
    v_ie_r: np.ndarray
    v_ee_r: np.ndarray
    preparation_s: float


def _multicomponent_qoz_signature(cfg: PlasmaWorkflowConfig) -> tuple[Any, ...]:
    """Return the controls that determine a prepared mixture QOZ state."""
    return (
        float(cfg.temperature_ev),
        float(cfg.rho_g_cc),
        int(cfg.qoz_linear_n_points),
        float(cfg.qoz_pad_factor),
        str(cfg.qoz_zbar_mode),
        bool(cfg.qoz_renormalize_nscr_to_zbar),
        str(cfg.qoz_response_chi0_model),
        str(cfg.qoz_response_lfc_model),
        (
            None
            if cfg.qoz_high_k_taper_start_frac is None
            else float(cfg.qoz_high_k_taper_start_frac)
        ),
    )


def _multicomponent_electronic_signature(
    species_entries: list[dict[str, Any]],
) -> tuple[Any, ...]:
    """Identify the converged species states used to prepare QOZ arrays."""

    def _digest(values: np.ndarray) -> str:
        canonical = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
        return hashlib.sha256(canonical.tobytes()).hexdigest()

    signature: list[tuple[Any, ...]] = []
    for entry in species_entries:
        result = dict(entry["result"])
        r_native = np.asarray(result["r"], dtype=float)
        n_scr_native, screening_source = _screening_density_for_qoz(result)
        n_ion_native = np.asarray(result["n_ion"], dtype=float)
        partition = float(result.get("zbar_partition", np.nan))
        signature.append(
            (
                str(entry["element"]),
                float(entry["x"]),
                float(entry["volume_bohr3"]),
                float(entry["r_ws_bohr"]),
                float(result["mu"]),
                int(r_native.size),
                float(r_native[-1]),
                float(result["zbar"]),
                partition if np.isfinite(partition) else None,
                entry.get("Z"),
                str(screening_source),
                _digest(r_native),
                _digest(n_scr_native),
                _digest(n_ion_native),
            )
        )
    return tuple(signature)


def _prepare_multicomponent_ion_structure(
    cfg: PlasmaWorkflowConfig,
    *,
    species_entries: list[dict[str, Any]],
) -> PreparedMulticomponentIonStructure:
    """Build the part of mixture QOZ/HNC that is invariant under ``T_i``."""
    started = time.perf_counter()
    common_rmax = max(
        float(np.asarray(sp["result"]["r"], dtype=float)[-1]) for sp in species_entries
    )
    r_work = _build_qoz_linear_grid(
        r_max=float(common_rmax),
        n_linear=int(cfg.qoz_linear_n_points),
        pad_factor=float(cfg.qoz_pad_factor),
    )
    transform = precompute_dst_lattice_transform_like(r_work)
    r = np.asarray(transform.r, dtype=float)
    k = np.asarray(transform.k, dtype=float)

    n_species = len(species_entries)
    n_scr = np.zeros((n_species, r.size), dtype=float)
    n_ion_r = np.zeros((n_species, r.size), dtype=float)
    zbar = np.zeros(n_species, dtype=float)
    zbar_partition = np.zeros(n_species, dtype=float)
    q_scr_native_raw = np.zeros(n_species, dtype=float)
    screening_density_source: list[str] = []
    zbar_electronic = np.zeros(n_species, dtype=float)
    n_i = np.zeros(n_species, dtype=float)
    x = np.asarray([float(sp["x"]) for sp in species_entries], dtype=float)
    volumes = np.asarray(
        [float(sp["volume_bohr3"]) for sp in species_entries], dtype=float
    )
    n_mix = 1.0 / max(float(np.sum(x * volumes)), 1.0e-300)
    symbols = tuple(str(sp["element"]) for sp in species_entries)

    for idx, sp in enumerate(species_entries):
        final = dict(sp["result"])
        r_native = np.asarray(final["r"], dtype=float)
        n_scr_native, source = _screening_density_for_qoz(final)
        screening_density_source.append(str(source))
        n_scr[idx] = _interp_profile_linear(
            r_src=r_native,
            y_src=n_scr_native,
            r_dst=r,
            right_value=0.0,
        )
        n_ion_r[idx] = _interp_profile_linear(
            r_src=r_native,
            y_src=np.asarray(final["n_ion"], dtype=float),
            r_dst=r,
            right_value=0.0,
        )
        zbar_electronic[idx] = float(final["zbar"])
        q_scr_native_raw[idx] = float(radial_charge_trapezoid(r_native, n_scr_native))
        if "zbar_partition" in final and np.isfinite(float(final["zbar_partition"])):
            zbar_partition[idx] = float(final["zbar_partition"])
        elif "n_ion" in final and "Z" in sp:
            zbar_partition[idx] = float(sp["Z"]) - float(
                radial_charge_trapezoid(
                    r_native,
                    np.asarray(final["n_ion"], dtype=float),
                )
            )
        else:
            mode_key = str(cfg.qoz_zbar_mode).strip().lower().replace("-", "_")
            if mode_key in {
                "pseudoatom_partition",
                "partition",
                "pa_partition",
                "z_minus_qion_all",
            }:
                raise ValueError(
                    "The pseudoatom_partition QOZ convention requires zbar_partition "
                    "or both Z and the native n_ion profile; this electronic cache is incompatible."
                )
            zbar_partition[idx] = np.nan
        zbar[idx] = float(
            qoz_zbar_from_nscr(
                r_native,
                n_scr_native,
                partition_zbar=float(zbar_partition[idx]),
                electronic_zbar=float(zbar_electronic[idx]),
                mode=str(cfg.qoz_zbar_mode),
            )
        )
        n_i[idx] = float(x[idx] * n_mix)

    charge_fix = enforce_screening_charge_consistency_many(
        r,
        n_scr,
        zbar=zbar,
        renormalize=bool(cfg.qoz_renormalize_nscr_to_zbar),
        transform=transform,
    )
    n_ion_k = np.asarray(radial_forward(n_ion_r, transform), dtype=float)
    electron_temperature_ha = float(cfg.temperature_ev) * EV_TO_HA
    qoz = build_effective_vij_from_nscr(
        r=r,
        n_scr=charge_fix.n_scr_r,
        zbar=zbar,
        n_i=n_i,
        # V_ij is independent of this beta.  T_e supplies a deterministic
        # placeholder for the compatibility c_ie field in the result object.
        ion_temperature_ha=electron_temperature_ha,
        k=k,
        transform=transform,
        options=QOZPotentialOptions(
            response=QOZResponseOptions(
                chi0_model=str(cfg.qoz_response_chi0_model),
                lfc_model=str(cfg.qoz_response_lfc_model),
                electron_temperature_ha=electron_temperature_ha,
            ),
            high_k_taper_start_frac=(
                None
                if cfg.qoz_high_k_taper_start_frac is None
                else float(cfg.qoz_high_k_taper_start_frac)
            ),
        ),
    )
    v_ie_k, v_ee_k, _, _ = _qoz_electron_channels(
        qoz,
        k=k,
        electron_temperature_ha=electron_temperature_ha,
        ion_temperature_ha=electron_temperature_ha,
    )
    v_ie_r = np.asarray(radial_inverse(v_ie_k, transform), dtype=float)
    v_ee_r = np.asarray(radial_inverse(v_ee_k, transform), dtype=float)
    return PreparedMulticomponentIonStructure(
        qoz_signature=_multicomponent_qoz_signature(cfg),
        electronic_signature=_multicomponent_electronic_signature(species_entries),
        species=symbols,
        r=r,
        k=k,
        transform=transform,
        n_scr_r=np.asarray(charge_fix.n_scr_r, dtype=float),
        n_ion_r=n_ion_r,
        n_ion_k=n_ion_k,
        screening_density_source=tuple(screening_density_source),
        zbar=zbar,
        zbar_partition=zbar_partition,
        q_scr_native_raw=q_scr_native_raw,
        zbar_electronic=zbar_electronic,
        n_i=n_i,
        charge_fix=charge_fix,
        qoz=qoz,
        v_ie_r=v_ie_r,
        v_ee_r=v_ee_r,
        preparation_s=float(time.perf_counter() - started),
    )


def _multicomponent_ion_structure(
    cfg: PlasmaWorkflowConfig,
    *,
    species_entries: list[dict[str, Any]],
    preparation: PreparedMulticomponentIonStructure | None = None,
) -> dict[str, Any]:
    """Run multicomponent QOZ/HNC from one mixture full+ext result."""
    reused_preparation = preparation is not None
    prepared = (
        _prepare_multicomponent_ion_structure(
            cfg,
            species_entries=species_entries,
        )
        if preparation is None
        else preparation
    )
    if prepared.qoz_signature != _multicomponent_qoz_signature(cfg):
        raise ValueError(
            "Prepared multicomponent QOZ controls do not match the requested workflow."
        )
    if prepared.electronic_signature != _multicomponent_electronic_signature(
        species_entries
    ):
        raise ValueError(
            "Prepared multicomponent QOZ state does not match the supplied electronic result."
        )

    r = prepared.r
    k = prepared.k
    transform = prepared.transform
    n_species = len(species_entries)
    symbols = list(prepared.species)
    n_ion_r = prepared.n_ion_r
    n_ion_k = prepared.n_ion_k
    zbar = prepared.zbar
    zbar_partition = prepared.zbar_partition
    q_scr_native_raw = prepared.q_scr_native_raw
    screening_density_source = prepared.screening_density_source
    zbar_electronic = prepared.zbar_electronic
    n_i = prepared.n_i
    charge_fix = prepared.charge_fix
    qoz = prepared.qoz

    ion_temperature_ha = float(cfg.ion_temperature_ev) * EV_TO_HA
    v_ie_k, v_ee_k, c_ie_k, c_ee_k = _qoz_electron_channels(
        qoz,
        k=k,
        electron_temperature_ha=float(cfg.temperature_ev) * EV_TO_HA,
        ion_temperature_ha=ion_temperature_ha,
    )
    v_ie_r = prepared.v_ie_r
    v_ee_r = prepared.v_ee_r
    c_ie_r = -v_ie_r / max(ion_temperature_ha, 1.0e-12)
    c_ee_r = -v_ee_r / max(float(cfg.temperature_ev) * EV_TO_HA, 1.0e-12)
    qoz_build_s = 0.0 if reused_preparation else float(prepared.preparation_s)
    t_hnc = time.perf_counter()
    g_r, s_k, h_r, c_r, residual_history, stage_meta = (
        hnc_solver_multicomponent_continuation(
            r,
            k,
            qoz.vij_r,
            transform,
            n_i,
            ion_temperature_ha,
            potential_scales=tuple(float(val) for val in cfg.hnc_potential_scales),
            closure_transform_tol=cfg.resolved_hnc_closure_tol,
            mix=float(cfg.hnc_mix),
            tol=float(cfg.hnc_tol),
            max_iter=int(cfg.hnc_max_iter),
            mixing_scheme=(
                "newton_krylov"
                if str(cfg.hnc_mixing_scheme).strip().lower() == "auto"
                else str(cfg.hnc_mixing_scheme)
            ),
            tail_points=int(cfg.hnc_tail_points),
            c_map_clip=float(cfg.hnc_nodal_clip),
            enforce_h_tail_zero=bool(cfg.hnc_enforce_nodal_tail_zero),
            s_min_floor=1.0e-8,
            s_max_ceil=1.0e6,
            s_projection_mode=str(cfg.hnc_s_projection_mode),
            adaptive=bool(cfg.hnc_adaptive_continuation),
            min_scale_step=float(cfg.hnc_min_scale_step),
            max_stage_attempts=int(cfg.hnc_max_stage_attempts),
            require_converged=bool(cfg.hnc_require_converged),
            fallback_mixing_scheme=cfg.hnc_fallback_mixing_scheme,
            newton_max_iter=int(cfg.hnc_newton_max_iter),
        )
    )
    hnc_solve_s = time.perf_counter() - t_hnc
    sqrt_n = np.sqrt(np.outer(n_i, n_i))
    s_from_g = np.eye(n_species, dtype=float)[:, :, np.newaxis] + sqrt_n[
        :, :, np.newaxis
    ] * radial_forward(np.asarray(g_r, dtype=float) - 1.0, transform)
    closure_transform_max_abs = float(
        np.max(np.abs(np.asarray(s_k, dtype=float) - np.asarray(s_from_g, dtype=float)))
    )
    residual_arr = np.asarray(residual_history, dtype=float)
    hnc_best_residual = float(
        np.min(residual_arr[np.isfinite(residual_arr)])
        if np.any(np.isfinite(residual_arr))
        else np.inf
    )
    s_arr = np.asarray(s_k, dtype=float)
    s_symmetric = 0.5 * (s_arr + np.swapaxes(s_arr, 0, 1))
    if np.all(np.isfinite(s_symmetric)):
        s_eigenvalues = np.linalg.eigvalsh(np.moveaxis(s_symmetric, 2, 0))
        hnc_s_min = float(np.min(s_eigenvalues))
        hnc_s_max = float(np.max(s_eigenvalues))
    else:
        hnc_s_min = -np.inf
        hnc_s_max = np.inf
    final_stage = dict(stage_meta[-1]) if stage_meta else {}
    hnc_output_residual = float(final_stage.get("res_final", hnc_best_residual))
    hnc_converged = bool(
        final_stage.get("converged", False)
        and final_stage.get("potential_scale") == 1.0
        and np.isfinite(hnc_output_residual)
        and 0.0 <= hnc_output_residual <= float(cfg.hnc_tol)
        and closure_transform_max_abs <= cfg.resolved_hnc_closure_tol
    )
    if cfg.hnc_require_converged and not hnc_converged:
        raise RuntimeError(
            "Mixture HNC did not converge at full potential strength "
            f"(scale={final_stage.get('potential_scale')}, "
            f"residual={hnc_output_residual:.3e}, "
            f"closure={closure_transform_max_abs:.3e})."
        )
    gii = np.asarray([g_r[idx, idx] for idx in range(n_species)], dtype=float)
    sii = np.asarray([s_k[idx, idx] for idx in range(n_species)], dtype=float)
    return {
        "kind": "multicomponent",
        "sij_convention": "ashcroft_langreth",
        "species": symbols,
        "r": r,
        "k": k,
        "n_scr_r": np.asarray(charge_fix.n_scr_r, dtype=float),
        "n_scr_k": np.asarray(qoz.n_scr_k, dtype=float),
        "q_k": np.asarray(qoz.n_scr_k, dtype=float),
        "n_ion_r": n_ion_r,
        "n_ion_k": n_ion_k,
        "f_k": n_ion_k,
        "screening_density_source": list(screening_density_source),
        "zbar": np.asarray(zbar, dtype=float),
        "zbar_qoz": np.asarray(zbar, dtype=float),
        "zbar_partition": np.asarray(zbar_partition, dtype=float),
        "zbar_screening_integral_raw": np.asarray(q_scr_native_raw, dtype=float),
        "zbar_aa_ws": np.asarray(zbar_electronic, dtype=float),
        "zbar_electronic": np.asarray(zbar_electronic, dtype=float),
        "qoz_zbar_mode": str(cfg.qoz_zbar_mode),
        "qoz_response_chi0_model": str(cfg.qoz_response_chi0_model),
        "qoz_response_lfc_model": str(cfg.qoz_response_lfc_model),
        "n_i": np.asarray(n_i, dtype=float),
        "gii_r": gii,
        "sii_k": sii,
        "gij_r": np.asarray(g_r, dtype=float),
        "sij_k": np.asarray(s_k, dtype=float),
        "hij_r": np.asarray(h_r, dtype=float),
        "cij_r": np.asarray(c_r, dtype=float),
        "vij_r": np.asarray(qoz.vij_r, dtype=float),
        "vij_k": np.asarray(qoz.vij_k, dtype=float),
        "v_ie_k": np.asarray(v_ie_k, dtype=float),
        "v_ei_k": np.asarray(v_ie_k, dtype=float),
        "v_ee_k": np.asarray(v_ee_k, dtype=float),
        "c_ie_k": np.asarray(c_ie_k, dtype=float),
        "c_ee_k": np.asarray(c_ee_k, dtype=float),
        "v_ie_r": v_ie_r,
        "v_ei_r": v_ie_r,
        "v_ee_r": v_ee_r,
        "c_ie_r": c_ie_r,
        "c_ee_r": c_ee_r,
        "chi_ee_k": np.asarray(qoz.chi_ee_k, dtype=float),
        "chi0_k": np.asarray(qoz.chi0_k, dtype=float),
        "G_ee_k": np.asarray(qoz.gee_k, dtype=float),
        # Compatibility aliases for G_ee_k.
        "gee_k": np.asarray(qoz.gee_k, dtype=float),
        "g_ee_k": np.asarray(qoz.gee_k, dtype=float),
        "qoz_build_s": float(qoz_build_s),
        "qoz_preparation_s": float(prepared.preparation_s),
        "qoz_preparation_reused": bool(reused_preparation),
        "hnc_solve_s": float(hnc_solve_s),
        "hnc_iters": int(len(residual_history)),
        "hnc_converged": bool(hnc_converged),
        "hnc_best_residual": float(hnc_best_residual),
        "hnc_output_residual": float(hnc_output_residual),
        "hnc_s_min": float(hnc_s_min),
        "hnc_s_max": float(hnc_s_max),
        "ion_total_s": float(qoz_build_s + hnc_solve_s),
        "residual_history": list(residual_history),
        "stage_meta": [dict(stage) for stage in stage_meta],
        "closure_transform_max_abs": float(closure_transform_max_abs),
        "closure_transform_tol": cfg.resolved_hnc_closure_tol,
        "hnc_mixing_scheme": (
            "newton_krylov"
            if str(cfg.hnc_mixing_scheme).strip().lower() == "auto"
            else str(cfg.hnc_mixing_scheme)
        ),
        "hnc_s_projection_mode": str(cfg.hnc_s_projection_mode),
        "hnc_nodal_clip": float(cfg.hnc_nodal_clip),
        "hnc_require_converged": bool(cfg.hnc_require_converged),
        "hnc_enforce_nodal_tail_zero": bool(cfg.hnc_enforce_nodal_tail_zero),
        "charge_fix": {
            "q_scr_raw": np.asarray(charge_fix.q_scr_raw, dtype=float),
            "q_scr_used": np.asarray(charge_fix.q_scr_used, dtype=float),
            "q_scr_rel": np.asarray(charge_fix.q_scr_rel, dtype=float),
            "normalization_measure": str(charge_fix.normalization_measure),
            "scale_factor": np.asarray(charge_fix.scale_factor, dtype=float),
            "total_scale_factor": np.asarray(charge_fix.scale_factor, dtype=float),
            "q_scr_trapz_raw": np.asarray(charge_fix.q_scr_trapz_raw, dtype=float),
            "q_scr_trapz_used": np.asarray(charge_fix.q_scr_trapz_used, dtype=float),
            "q_scr_dst_raw": np.asarray(charge_fix.q_scr_dst_raw, dtype=float),
            "q_scr_dst_used": np.asarray(charge_fix.q_scr_dst_used, dtype=float),
            "zbar_target": np.asarray(zbar, dtype=float),
            "zbar_partition": np.asarray(zbar_partition, dtype=float),
            "q_scr_native_raw": np.asarray(q_scr_native_raw, dtype=float),
            "pa_charge_residual_native": np.asarray(
                q_scr_native_raw - zbar_partition, dtype=float
            ),
            "zbar_aa_ws": np.asarray(zbar_electronic, dtype=float),
            "zbar_electronic": np.asarray(zbar_electronic, dtype=float),
            "zbar_target_source": str(cfg.qoz_zbar_mode),
        },
    }


def solve_plasma_workflow(cfg: PlasmaWorkflowConfig) -> dict[str, Any]:
    """
    Solve one unified plasma workflow from one composition specification.

    Parameters
    ----------
    cfg
        Unified workflow configuration.

    Returns
    -------
    dict
        Top-level payload containing parsed composition, electronic structure,
        and optional ion-structure outputs. ``result["electronic"]["species"]``
        is always a list in ``species_symbols`` order; each entry's ``result``
        is the native AA dictionary for that species. The legacy
        ``result["electronic"]["result"]`` layout remains available.
        When the ion stage is requested,
        ``result["ion"]`` includes ``v_ie_k`` (with ``v_ei_k`` as an alias),
        ``v_ee_k``, ``c_ie_k``, and ``c_ee_k`` on the returned ``k`` grid.
        Species profiles (q, f, V_ie, C_ie) have shape ``(Ns, Nk)`` even
        for ``Ns=1``; pair fields have shape ``(Ns, Ns, Ngrid)``. Charges
        and ion densities have shape ``(Ns,)``. Common electron response
        fields remain ``(Nk,)``. ``electronic`` also exposes charge and
        AA-cell density vectors without requiring an ionic stage.
    """
    started = time.perf_counter()
    symbols, counts = resolve_plasma_composition(
        formula=cfg.formula,
        elements=cfg.elements,
        counts=cfg.counts,
        number_fraction=cfg.number_fraction,
    )
    report = bool(cfg.show_progress or cfg.show_mu_progress or cfg.debug or cfg.verbose)
    if report:
        composition = (
            symbols[0]
            if len(symbols) == 1
            else " ".join(
                f"{symbol}:{float(count):g}" for symbol, count in zip(symbols, counts)
            )
        )
        ti = (
            "--"
            if cfg.ion_temperature_ev is None
            else f"{float(cfg.ion_temperature_ev):g} eV"
        )
        electronic_label = str(cfg.electronic_model).upper()
        calculation = (
            f"{electronic_label} electronic structure"
            if cfg.ion_temperature_ev is None
            else f"{electronic_label} -> QOZ/HNC"
        )
        print(f"Otter {__version__}")
        print(
            f"[run] {composition} | rho={float(cfg.rho_g_cc):g} g/cm^3 | "
            f"Te={float(cfg.temperature_ev):g} eV | Ti={ti} | {calculation}"
        )

    electronic_kind, electronic_result = _solve_electronic_structure(
        cfg,
        symbols=symbols,
        counts=counts,
    )
    mixture_ion = electronic_kind == "mixture" and cfg.ion_temperature_ev is not None
    if report and mixture_ion:
        print("\n[ion] QOZ/HNC", flush=True)
    result = continue_plasma_workflow_from_electronic_result(
        cfg,
        electronic_kind=electronic_kind,
        electronic_result=electronic_result,
    )
    elapsed = time.perf_counter() - started
    result["runtime_s"] = float(elapsed)
    if report:
        ion = result.get("ion")
        if isinstance(ion, dict):
            hnc_status = ""
            if mixture_ion:
                status = "converged" if ion["hnc_converged"] else "unconverged"
                hnc_status = f"{status} | residual={ion['hnc_output_residual']:.3e} | "
            print(
                f"[ion] HNC {hnc_status}iterations={int(ion.get('hnc_iters', 0))}  "
                f"QOZ={float(ion.get('qoz_build_s', 0.0)):.3f} s  "
                f"HNC={float(ion.get('hnc_solve_s', 0.0)):.3f} s"
            )
        print(f"[done] total time={elapsed:.3f} s")
    return result


def _validate_common_mu(cfg, electronic_result, entries):
    """Recheck the recorded root and the returned AA chemical potentials in Ha."""
    trials = []
    for entry in entries:
        # Fixed mu is intentional in the external and SC steps. The original
        # full-only trial retains the evidence for the IS root.
        trial = entry.get("full_only_result")
        if trial is None and "final_run_mode" not in electronic_result.get("meta", {}):
            trial = entry["result"]
        trials.append(trial or entry["result"])
        trial_meta = (trial or {}).get("meta", {})
        fixed_mu = trial_meta.get("full_fixed_mu_ha")
        if trial_meta.get("fixed_is_mu_used") or (
            fixed_mu is not None and np.isfinite(fixed_mu)
        ):
            raise ValueError(
                f"{entry['element']}: common-mu root used a fixed chemical potential."
            )
    meta = electronic_result.get("meta", {})
    if all("mu" in trial for trial in trials):
        root_mu = np.asarray([trial["mu"] for trial in trials], dtype=float)
        mean_mu = float(np.mean(root_mu))
        for record in (electronic_result, meta):
            if "mu_common_ha" in record and not (
                abs(float(record["mu_common_ha"]) - mean_mu) <= cfg.mu_e_tol
            ):
                raise RuntimeError("Recorded common-mu differs from the IS AA mean.")
        if not cfg.allow_unconverged_root and not (
            np.max(np.abs(root_mu - root_mu[-1])) <= cfg.mu_e_tol
        ):
            raise RuntimeError("Returned AA common-mu residual exceeds tolerance.")
    if cfg.allow_unconverged_root:
        return
    for flag, field, label in (
        ("root_success", "mu_residual_max_ha", "unconverged mixture common-mu state"),
        ("final_mu_root_success", "final_mu_residual_max_ha",
         "final full+external rerun lost common-mu closure"),
    ):
        residual = float(meta.get(field, 0.0))
        if not meta.get(flag, True) or not 0.0 <= residual <= cfg.mu_e_tol:
            raise RuntimeError(
                f"Refusing to continue: {label}, {field}={residual:.6e} Ha "
                f"(limit={cfg.mu_e_tol:.6e} Ha)."
            )
    if all("mu" in entry["result"] for entry in entries):
        values = np.asarray([entry["result"]["mu"] for entry in entries])
        residual = np.max(np.abs(values[:-1] - values[-1]))
        if not residual <= cfg.mu_e_tol:
            raise RuntimeError(
                f"Returned AA common-mu residual {residual:.6e} Ha "
                f"exceeds {cfg.mu_e_tol:.6e} Ha."
            )


def _validate_electronic_for_ion_structure(
    cfg: PlasmaWorkflowConfig,
    *,
    electronic_kind: str,
    electronic_result: dict[str, Any],
    species_entries: list[dict[str, Any]],
) -> None:
    """Require common mu and eligible full/external densities before QOZ."""
    if electronic_kind == "mixture":
        _validate_common_mu(cfg, electronic_result, species_entries)
    convergence_issues = _electronic_convergence_issues(
        species_entries,
        require_external=True,
        screening_charge_rel_tol=float(cfg.qoz_screening_charge_rel_tol),
    )
    if convergence_issues and not bool(cfg.allow_unconverged_aa):
        raise RuntimeError(
            "Refusing to continue an unqualified electronic state into QOZ/HNC: "
            + "; ".join(convergence_issues)
            + ". Set allow_unconverged_aa=True only for an explicit diagnostic continuation."
        )


def prepare_multicomponent_ion_structure_from_electronic_result(
    cfg: PlasmaWorkflowConfig,
    *,
    electronic_kind: str,
    electronic_result: dict[str, Any],
) -> PreparedMulticomponentIonStructure:
    """Prepare one mixture QOZ state for reuse across several ion temperatures.

    ``cfg.ion_temperature_ev`` is intentionally not part of the preparation.
    Each subsequent workflow continuation rebuilds the beta-scaled channels
    and solves HNC at its requested ``T_i``.
    """
    symbols, counts = resolve_plasma_composition(
        formula=cfg.formula,
        elements=cfg.elements,
        counts=cfg.counts,
        number_fraction=cfg.number_fraction,
    )
    electronic_result = _electronic_result_with_qoz_safe_threshold_tails(
        electronic_kind,
        electronic_result,
    )
    species_entries = _species_entries_from_electronic(
        cfg, symbols=symbols,
        counts=counts,
        electronic_kind=electronic_kind,
        electronic_result=electronic_result,
    )
    if str(electronic_kind) != "mixture" or len(species_entries) < 2:
        raise ValueError(
            "Multicomponent QOZ preparation requires a mixture with at least two species."
        )
    _validate_electronic_for_ion_structure(
        cfg,
        electronic_kind=electronic_kind,
        electronic_result=electronic_result,
        species_entries=species_entries,
    )
    return _prepare_multicomponent_ion_structure(
        cfg,
        species_entries=[dict(sp) for sp in species_entries],
    )


def continue_plasma_workflow_from_electronic_result(
    cfg: PlasmaWorkflowConfig,
    *,
    electronic_kind: str,
    electronic_result: dict[str, Any],
    multicomponent_preparation: PreparedMulticomponentIonStructure | None = None,
) -> dict[str, Any]:
    """
    Continue the unified workflow from an already available electronic result.

    Parameters
    ----------
    cfg
        Unified workflow configuration. The composition and thermodynamic state
        must match the supplied electronic payload.
    electronic_kind
        Either `"single_species"` or `"mixture"`.
    electronic_result
        Previously solved electronic payload in the same shape returned by the
        workflow electronic stage.
    multicomponent_preparation
        Optional reusable QOZ preparation returned by
        :func:`otter.workflows.prepare_multicomponent_ion_structure_from_electronic_result`.
        It skips all ion-temperature-independent QOZ work; HNC is still solved
        independently at the requested ``T_i``.

    Returns
    -------
    dict
        Top-level workflow payload with optional ion-structure results and the
        same ``electronic["species"]`` access as :func:`solve_plasma_workflow`.
        Each entry references the final AA dictionary in the legacy payload;
        no profile arrays are copied to provide the additional access path.

    Notes
    -----
    Reuses the electronic result while recalculating QOZ/HNC with the
    requested ionic controls.
    """
    symbols, counts = resolve_plasma_composition(
        formula=cfg.formula,
        elements=cfg.elements,
        counts=cfg.counts,
        number_fraction=cfg.number_fraction,
    )
    electronic_result = _electronic_result_with_qoz_safe_threshold_tails(
        electronic_kind,
        electronic_result,
    )
    species_entries = _species_entries_from_electronic(
        cfg, symbols=symbols,
        counts=counts,
        electronic_kind=electronic_kind,
        electronic_result=electronic_result,
    )

    if cfg.ion_temperature_ev is not None:
        _validate_electronic_for_ion_structure(
            cfg,
            electronic_kind=electronic_kind,
            electronic_result=electronic_result,
            species_entries=species_entries,
        )
    elif multicomponent_preparation is not None:
        raise ValueError("multicomponent_preparation requires cfg.ion_temperature_ev.")
    elif electronic_kind == "mixture":
        _validate_common_mu(cfg, electronic_result, species_entries)

    ion_result: dict[str, Any] | None = None
    if cfg.ion_temperature_ev is not None:
        if len(species_entries) == 1:
            if multicomponent_preparation is not None:
                raise ValueError(
                    "multicomponent_preparation cannot be used for a single species."
                )
            ion_result = _one_component_ion_structure(
                cfg,
                species_entry=dict(species_entries[0]),
            )
        else:
            ion_result = _multicomponent_ion_structure(
                cfg,
                species_entries=[dict(sp) for sp in species_entries],
                preparation=multicomponent_preparation,
            )

    # Publish aliases to the final payload, not the solver's working copies.
    # Keep the list outside the raw AA dictionary to avoid reference cycles.
    if str(electronic_kind) == "single_species":
        species_entries[0]["result"] = electronic_result
    else:
        species_entries = electronic_result["species"]

    electronic_vectors = electronic_species_vectors(species_entries)
    if ion_result is not None:
        ion_result = ionic_species_axes(
            ion_result, n_species=len(species_entries),
            electronic_vectors=electronic_vectors,
        )

    result = {
        "otter_version": __version__,
        "formula": (None if cfg.formula is None else str(cfg.formula)),
        "species_symbols": list(symbols),
        "species_counts": [float(val) for val in counts],
        "temperature_ev": float(cfg.temperature_ev),
        "rho_g_cc": float(cfg.rho_g_cc),
        "ion_temperature_ev": (
            None if cfg.ion_temperature_ev is None else float(cfg.ion_temperature_ev)
        ),
        "electronic": {
            "kind": str(electronic_kind),
            "result": electronic_result,
            "species": species_entries,
            **electronic_vectors,
        },
        "ion": ion_result,
        "configuration": asdict(cfg),
        "citation_keys": list(cfg.citation_keys),
    }
    saved_paths = electronic_result.get("saved_paths", None)
    if saved_paths is not None:
        result["saved_paths"] = dict(saved_paths)
    if bool(cfg.save_state_npz):
        from otter.io.state import StateExportOptions, save_plasma_state

        if cfg.save_state_path is None:
            species_label = "-".join(str(symbol) for symbol in symbols)
            temperature_label = f"Te{float(cfg.temperature_ev):.6g}"
            if cfg.ion_temperature_ev is not None:
                temperature_label += f"_Ti{float(cfg.ion_temperature_ev):.6g}"
            filename = (
                f"{species_label}_rho{float(cfg.rho_g_cc):.6g}_"
                f"{temperature_label}_state.npz"
            )
            state_path = Path(cfg.save_output_dir) / filename
        else:
            state_path = Path(cfg.save_state_path)
        saved_state = save_plasma_state(
            state_path,
            result,
            options=StateExportOptions(
                profile=str(cfg.state_export_profile),
                include_groups=tuple(cfg.state_include_groups),
                r_max_bohr=float(cfg.state_r_max_bohr),
                k_max_bohr_inv=float(cfg.state_k_max_bohr_inv),
            ),
        )
        result.setdefault("saved_paths", {})
        result["saved_paths"]["state_npz"] = str(saved_state)
    return result


def run_formula_workflow(
    formula: str,
    temperature_ev: float,
    rho_g_cc: float,
    *,
    ion_temperature_ev: float | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper around `PlasmaWorkflowConfig` + `solve_plasma_workflow`."""
    cfg = PlasmaWorkflowConfig(
        formula=str(formula),
        temperature_ev=float(temperature_ev),
        rho_g_cc=float(rho_g_cc),
        ion_temperature_ev=(
            None if ion_temperature_ev is None else float(ion_temperature_ev)
        ),
        **kwargs,
    )
    return solve_plasma_workflow(cfg)


__all__ = [
    "PlasmaWorkflowConfig",
    "PreparedMulticomponentIonStructure",
    "continue_plasma_workflow_from_electronic_result",
    "parse_formula_composition",
    "prepare_multicomponent_ion_structure_from_electronic_result",
    "resolve_plasma_composition",
    "run_formula_workflow",
    "solve_plasma_workflow",
]
