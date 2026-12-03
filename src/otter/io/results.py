"""
otter/io/results.py

I/O helpers for saving full/external electronic-structure runs.

This module writes one self-contained NPZ file that includes:
- radial profiles (n_ion, n_cont, n_full, ...),
- optional SC feedback profiles (g_ii_background, v_corr_full, v_corr_ext),
- serialized metadata (`meta_json`),
- selected scalar metadata entries as `meta_<key>` fields.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import json
import re

import numpy as np

from otter._workflow_results import electronic_result_diagnostics
from otter.io._npz import save_npz_atomic


SCF_DOS_FIELDS = (
    "dos_energy_ha",
    "dos_bound",
    "dos_bound_fd",
    "dos_bound_ws",
    "dos_cont_ideal",
    "dos_cont_ideal_fd",
    "dos_cont_energy_ha",
    "dos_cont_scattering",
    "dos_cont_scattering_fd",
    "dos_cont_fd",
    "dos_cont_ws_energy_ha",
    "dos_cont_ws",
    "dos_cont_ws_fd",
    "dos_cont_ws_occupied_weights_ha",
)


def _to_jsonable(value: Any) -> Any:
    """
    Convert nested objects to JSON-serializable values.

    Notes
    -----
    - numpy scalars/arrays are converted to Python scalars/lists.
    - tuples are converted to lists.
    """
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    return str(value)


def _electronic_convergence(
    result: Mapping[str, Any], metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect recorded diagnostics for one species on its native SCF grid."""
    meta = {**(metadata or {}), **(result.get("meta") or {})}
    ext = result.get("ext_status") or {}
    enabled = ext.get("enabled", meta.get("ext_enabled"))
    if enabled is None and meta.get("run_mode") == "full":
        enabled = False
    keys = (
        "stage1_converged", "stage2_converged", "stage1_iters", "stage2_iters",
        "threshold_state_status", "threshold_state_representation",
        "threshold_state_refine_retry_applied", "full_resonance_method",
        "full_resonance_peaks", "full_resonance_undersampled_l", "scf_resonance_retry",
        "cont_e_min", "cont_e_tol",
        "r_max_bohr", "full_r_dft_max_bohr", "b3_tail_model", "citation_keys",
        "veff_asymptotic_source_charge_residual_e", "runtime_s",
    )
    summary = {k: result.get(k, meta.get(k)) for k in keys}
    summary.update(electronic_result_diagnostics(result))
    summary["bound_spectrum_check"] = (result.get("bound_state_diagnostics") or {}).get(
        "spectrum_check", meta.get("bound_spectrum_check", {})
    )
    summary["cont_stage2_e_max_final"] = result.get(
        "stage2_cont_e_max_final", meta.get("cont_stage2_e_max_final")
    )
    summary["mu_charge_residual_e"] = (result.get("mu_root_diagnostics") or {}).get(
        "charge_residual_e", meta.get("mu_charge_residual_e")
    )
    summary["ext_enabled"] = enabled
    summary["external_converged"] = ext.get("converged", meta.get("ext_converged"))
    summary["ext_iters"] = ext.get("iters", meta.get("ext_iters"))
    for key in ("ext_r_dft_max_bohr", "q_pa_all", "q_scr_all", "pa_charge_residual"):
        summary[key] = result.get(key, meta.get(key))
    for branch, history in (
        ("full", result.get("history")), ("ext", ext.get("history")),
    ):
        last = history[-1] if history else {}
        for change in ("dn_rel", "dv_rel"):
            key = f"{branch}_final_{change}"
            summary[key] = last.get(change, meta.get(key))
    if enabled is not None and not enabled:
        # A full-only solve may carry placeholder external arrays.
        for key in (
            "external_converged", "ext_iters", "ext_r_dft_max_bohr",
            "ext_final_dn_rel", "ext_final_dv_rel",
            "q_pa_all", "q_scr_all", "pa_charge_residual",
        ):
            summary[key] = None
    return summary


def _safe_token(text: str) -> str:
    """Return a filename-safe token."""
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip())
    token = token.strip("._")
    return token or "run"


def _metadata_scalar_array(value: Any) -> np.ndarray:
    """Return a scalar NPZ value without ever creating an object dtype."""
    if value is None:
        return np.asarray("null")
    return np.asarray(value)


def _metadata_arrays(metadata: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Store native JSON metadata and the existing flat scalar aliases."""
    values = _to_jsonable(metadata)
    arrays = {
        f"meta_{key}": _metadata_scalar_array(value)
        for key, value in values.items()
        if isinstance(value, (int, float, bool, str)) or value is None
    }
    arrays["meta_json"] = np.array(
        json.dumps(values, ensure_ascii=False, sort_keys=True, indent=2)
    )
    return arrays


def _history_array(values: list[Any]) -> np.ndarray:
    """Encode one history column as float data or fixed-width JSON strings."""
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        encoded = [
            json.dumps(
                _to_jsonable(value),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for value in values
        ]
        return np.asarray(encoded, dtype=str)


def _resonance_window_arrays(window: Mapping[str, Any]) -> dict[str, Any]:
    local = window["spectrum"]
    arrays = {key: window[key] for key in (
        "l", "r_ws_bohr", "mu_ha", "temperature_ha", "peak_ha", "half_height_ha",
        "fwhm_ha", "cumulative_electrons",
        "electrons", "three_point_electrons",
    )}
    if "turning_points_bohr" in window:
        arrays["turning_points_bohr"] = window["turning_points_bohr"]
    arrays.update(
        energy_ha=local["energy_ha"],
        partial_dos_per_ha=window["partial_dos"],
        channel_dos_per_ha=local["partial_spectrum_per_ha"][:, 0, :],
        phase_shift_rad=local["phase_shift_rad"],
        phase_derivative_rad_per_ha=local["phase_derivative_rad_per_ha"],
    )
    return arrays


def save_resonance_window(path: str | Path, window: Mapping[str, Any]) -> Path:
    """Save a measured WS resonance window to a pickle-free NPZ.

    The window returned by compute_resonance_window contains energy in Ha,
    partial DOS in states/Ha, phases in radians and occupied electrons.
    Channel-resolved arrays have axes (energy, l). Return the written path.
    """
    return save_npz_atomic(path, _resonance_window_arrays(window))


def save_full_external_data(
    *,
    output_dir: str | Path,
    element_symbol: str,
    z: int,
    temperature_ev: float,
    rho_g_cc: float,
    suffix: str = "",
    result: Mapping[str, Any],
    metadata: Mapping[str, Any],
    resonance_spectrum: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """
    Save one full/external run to disk.

    Parameters
    ----------
    output_dir
        Output directory. Independent full-system spectra use its ``dos/`` subdirectory.
    element_symbol
        Chemical symbol (e.g. "Al").
    z
        Atomic number.
    temperature_ev
        Electron temperature in eV.
    rho_g_cc
        Mass density in g/cm³.
    suffix
        Optional user suffix appended to filename.
    result
        Solver result dictionary returned by the high-level API.
    metadata
        Metadata dictionary (input settings + derived state scalars).
    resonance_spectrum : mapping, optional
        Independent WS continuum spectrum from solve_resonance_spectrum.
        energy_ha and dos_per_ha are the plotted total. Each resonance_i_
        prefix identifies a peak on its own energy mesh (i starts at zero).

    Returns
    -------
    dict
        Paths of written files.
    """
    out_dir = Path(output_dir).resolve()
    symbol_tok = _safe_token(str(element_symbol))
    te_tok = _safe_token(f"{float(temperature_ev):.6g}")
    rho_tok = _safe_token(f"{float(rho_g_cc):.6g}")
    suffix_tok = _safe_token(str(suffix)) if str(suffix).strip() else ""
    stem = f"{symbol_tok}Z{int(z)}_Te{te_tok}_rho{rho_tok}"
    if suffix_tok:
        stem = f"{stem}_{suffix_tok}"
    if resonance_spectrum is not None:
        out_dir = out_dir / "dos"
        stem += "_dos"
    data_path = out_dir / f"{stem}.npz"

    # Core radial arrays requested by the workflow. Missing keys are skipped
    # so the same function works for full-only or full+external runs.
    key_order = (
        "r",
        "zstar",
        "n_ion",
        "n_cont",
        "n_full",
        "v_scf",
        "v_xc",
        "v_H",
        # Optional Starrett--Saumon Sec. 2.4 SC inputs retained separately
        # from the Hartree/XC decomposition.
        "g_ii_background",
        "v_corr_full",
        "v_corr_ext",
        "n_ext",
        "n_scr",
        "v_ext",
        # Bound-state tables.
        "bound_l_list",
        "bound_n_index",
        "bound_energy_ha",
        "bound_fd",
        "bound_m",
        "bound_fdm",
        "bound_occ_deg_fd",
        "bound_occ_deg_fdm",
        "bound_q_ion_ws",
        *SCF_DOS_FIELDS,
    )
    arrays: dict[str, np.ndarray] = {}
    for key in key_order:
        if key not in result:
            continue
        arr = np.asarray(result[key], dtype=float)
        if arr.ndim > 2:
            continue
        arrays[key] = arr

    # Preserve final solver diagnostics even when an older caller supplies
    # only configuration metadata. Do not invent checks for legacy results.
    combined_metadata = dict(metadata)
    combined_metadata.update({
        key: value for key, value in _electronic_convergence(result, metadata).items()
        if value is not None
    })
    enabled = combined_metadata.get("ext_enabled")
    if enabled is not None and not enabled:
        for key in (
            "q_ext_ws", "q_scr_all", "q_pa_all", "pa_charge_residual",
            "ext_r_dft_max_bohr",
        ):
            if key in combined_metadata:
                combined_metadata[key] = float("nan")
    payload = {**arrays, **_metadata_arrays(combined_metadata)}

    if resonance_spectrum is not None:
        payload["energy_ha"] = resonance_spectrum["energy_ha"]
        payload["dos_per_ha"] = resonance_spectrum["dos_per_ha"]
        windows = resonance_spectrum["resonances"]
        payload["resonance_count"] = len(windows)
        for i, window in enumerate(windows):
            prefix = f"resonance_{i}_"
            payload.update({prefix + key: value for key, value in
                            _resonance_window_arrays(window).items()})

    save_npz_atomic(data_path, payload)
    return {"data_npz": str(data_path)}


def _interp_profile_linear(
    *,
    r_src: np.ndarray,
    y_src: np.ndarray,
    r_dst: np.ndarray,
    right_value: float | None = None,
) -> np.ndarray:
    """Interpolate one radial profile to a common linear grid."""
    r_src = np.asarray(r_src, dtype=float)
    y_src = np.asarray(y_src, dtype=float)
    r_dst = np.asarray(r_dst, dtype=float)
    if r_src.ndim != 1 or y_src.ndim != 1 or r_src.size != y_src.size:
        raise ValueError("Expected one-dimensional radial profile arrays.")
    if r_src.size == 0:
        return np.zeros_like(r_dst)
    left = float(y_src[0])
    right = float(y_src[-1]) if right_value is None else float(right_value)
    return np.interp(r_dst, r_src, y_src, left=left, right=right)


def save_mixture_data(
    *,
    output_dir: str | Path,
    mixture_label: str,
    temperature_ev: float,
    rho_g_cc: float,
    result: Mapping[str, Any],
    suffix: str = "",
    save_common_linear_grid: bool = True,
    linear_n_points: int = 4096,
) -> dict[str, str]:
    """
    Save one multicomponent mixture AA run to disk.

    Parameters
    ----------
    output_dir
        Target directory for output files.
    mixture_label
        Compact composition label such as `C1H2O1`.
    temperature_ev
        Mixture temperature in eV.
    rho_g_cc
        Total mass density in g/cm³.
    result
        Mixture solver result returned by `solve_mixture_full_then_ext`.
    suffix
        Optional filename suffix.
    save_common_linear_grid
        If True, interpolate all species profiles to one shared linear grid.
    linear_n_points
        Number of points on the optional shared linear grid.

    Returns
    -------
    dict
        Paths of written files.

    Notes
    -----
    The payload iterates over an arbitrary number of species stored in
    `result["species"]`.
    """
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mix_tok = _safe_token(str(mixture_label))
    te_tok = _safe_token(f"{float(temperature_ev):.6g}")
    rho_tok = _safe_token(f"{float(rho_g_cc):.6g}")
    suffix_tok = _safe_token(str(suffix)) if str(suffix).strip() else ""
    stem = f"mixture_{mix_tok}_Te{te_tok}_rho{rho_tok}"
    if suffix_tok:
        stem = f"{stem}_{suffix_tok}"
    data_path = out_dir / f"{stem}.npz"

    payload: dict[str, Any] = {}
    meta = dict(result.get("meta", {}))

    hist = list(result.get("history", []))
    if hist:
        keys = sorted({str(k) for row in hist for k in row.keys()})
        for key in keys:
            vals = [row.get(key, np.nan) for row in hist]
            payload[f"history_{key}"] = _history_array(vals)

    species_entries = list(result.get("species", []))
    if len(species_entries) < 2:
        raise ValueError("save_mixture_data expects at least two species entries.")

    meta["electronic_convergence"] = {
        sp["element"]: _electronic_convergence(sp["result"]) for sp in species_entries
    }
    native_profiles: dict[str, dict[str, Any]] = {}
    common_rmax = 0.0
    common_rmin = np.inf
    for sp in species_entries:
        symbol = _safe_token(str(sp["element"]))
        final = dict(sp["result"])
        native_profiles[symbol] = final
        r = np.asarray(final["r"], dtype=float)
        payload[f"{symbol}_r_native"] = r
        common_rmax = max(common_rmax, float(r[-1]))
        common_rmin = min(common_rmin, float(r[0]))
        for key in (
            "n_ion",
            "n_cont",
            "n_full",
            "n_ext",
            "n_scr",
            "v_scf",
            "v_H",
            "v_xc",
            "v_ext",
            "g_ii_background",
            "v_corr_full",
            "v_corr_ext",
        ):
            if key in final:
                payload[f"{symbol}_{key}_native"] = np.asarray(final[key], dtype=float)
        for key in SCF_DOS_FIELDS:
            if key in final:
                payload[f"{symbol}_{key}"] = np.asarray(final[key], dtype=float)
        for scalar_key in (
            "mu",
            "n0",
            "zbar",
            "zstar",
            "q_full_ws",
            "q_cont_ws",
            "q_ext_ws",
            "r_ws",
        ):
            if scalar_key in final:
                payload[f"{symbol}_{scalar_key}"] = np.array(final[scalar_key])
        payload[f"{symbol}_count"] = np.array(sp["count"])
        payload[f"{symbol}_x"] = np.array(sp["x"])
        payload[f"{symbol}_volume_bohr3"] = np.array(sp["volume_bohr3"])
        payload[f"{symbol}_r_ws_bohr"] = np.array(sp["r_ws_bohr"])

    if save_common_linear_grid:
        r_linear = np.linspace(
            float(common_rmin), float(common_rmax), int(linear_n_points)
        )
        payload["r_linear_common"] = r_linear
        for symbol, final in native_profiles.items():
            n0_val = float(final.get("n0", 0.0))
            interp_rules = {
                "n_ion": 0.0,
                "n_scr": 0.0,
                "n_cont": n0_val,
                "n_full": n0_val,
                "n_ext": n0_val,
                "v_scf": 0.0,
                "v_H": 0.0,
                "v_xc": 0.0,
                "v_ext": 0.0,
                "g_ii_background": 1.0,
                "v_corr_full": 0.0,
                "v_corr_ext": 0.0,
            }
            r_src = np.asarray(final["r"], dtype=float)
            for key, right_value in interp_rules.items():
                if key not in final:
                    continue
                payload[f"{symbol}_{key}_linear"] = _interp_profile_linear(
                    r_src=r_src,
                    y_src=np.asarray(final[key], dtype=float),
                    r_dst=r_linear,
                    right_value=right_value,
                )

    payload.update(_metadata_arrays(meta))
    save_npz_atomic(data_path, payload)
    return {"data_npz": str(data_path)}
