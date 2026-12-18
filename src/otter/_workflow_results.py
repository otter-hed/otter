"""Shared helpers for plasma workflow results.

Validate electronic state identity and HNC continuation endpoints, collect
AA diagnostics and expose species-resolved arrays without changing the
native solver values.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import numpy as np

from otter.data.elements import element as element_info
from otter.data.helpers import ion_density_bohr3


def hnc_at_full_strength(ion: Mapping) -> bool:
    """Check the endpoint when a continuation history was recorded."""
    if "stage_meta" not in ion:
        return True
    stages = ion["stage_meta"]
    return bool(stages) and stages[-1].get("potential_scale") == 1.0


def validate_electronic_state_identity(
    symbols: list[str], counts, entries: list[dict[str, Any]],
    electronic: Mapping,
    *, temperature_ev: float, rho_g_cc: float,
) -> None:
    """Check all recorded composition and state labels, including legacy metadata."""
    meta = electronic.get("meta", {})
    counts = np.asarray(counts, dtype=float)
    if np.any(counts <= 0.0) or not np.isfinite(counts.sum()):
        raise ValueError("Species counts must be finite and positive.")
    fractions = counts / counts.sum()
    if len(entries) != len(symbols) or list(meta.get("species", symbols)) != symbols:
        raise ValueError("Electronic species order does not match the composition.")

    def check(field, recorded, expected):
        array = np.asarray(recorded)
        if array.shape != np.shape(expected) or not np.allclose(
            array, expected, rtol=1e-12, atol=0.0
        ):
            raise ValueError(f"Electronic {field} does not match the requested state.")

    def check_counts(recorded):
        values = np.asarray(recorded, dtype=float)
        if np.any(values <= 0.0) or not np.isfinite(values.sum()):
            raise ValueError("Electronic counts must be finite and positive.")
        check("counts", values / values.sum(), fractions)

    if "counts" in meta:
        check_counts(meta["counts"])
    if "fractions" in meta:
        check("fractions", meta["fractions"], fractions)
    if all("count" in entry for entry in entries):
        check_counts([entry["count"] for entry in entries])
    for key, expected in (("temperature_ev", temperature_ev), ("rho_g_cc", rho_g_cc)):
        if key in meta:
            check(key, meta[key], expected)
    for symbol, fraction, entry in zip(symbols, fractions, entries, strict=True):
        aa = entry["result"]
        if "r_ws" in aa and "r_ws_bohr" in entry:
            check("ion-sphere radius", aa["r_ws"], entry["r_ws_bohr"])
        if len(entries) > 1 and "volume_bohr3" in entry:
            volume = float(entry["volume_bohr3"])
            if not 0.0 < volume < np.inf:
                raise ValueError("Electronic AA volume must be finite and positive.")
            radius = np.cbrt(3.0 * volume / (4.0 * np.pi))
            for record in (entry, aa, aa.get("meta", {})):
                for field in ("r_ws_bohr", "r_ws"):
                    if field in record:
                        check("radius inferred from volume", record[field], radius)
                for field in ("n_i", "n_i_bohr3"):
                    if field in record:
                        check("AA ion density", record[field], 1.0 / volume)
        if "x" in entry:
            check("number fraction", entry["x"], fraction)
        for record in (entry, aa, aa.get("meta", {})):
            if record.get("element", symbol) != symbol:
                raise ValueError(f"Electronic species order does not match {symbol}.")
            if "Z" in record:
                check("nuclear charge", record["Z"], element_info(symbol).z)
            for key, expected in (
                ("temperature_ev", temperature_ev), ("rho_g_cc", rho_g_cc),
            ):
                if key in record:
                    check(key, record[key], expected)

    if len(entries) > 1 and all("volume_bohr3" in sp for sp in entries):
        partial = fractions * np.asarray([sp["volume_bohr3"] for sp in entries])
        mean_volume = float(np.sum(partial))
        for record in (meta, electronic):
            if "vbar_bohr3" in record:
                check("mean volume", record["vbar_bohr3"], mean_volume)
            if "volume_weights" in record:
                check("volume weights", record["volume_weights"], partial / mean_volume)
        if "rho_g_cc" in meta:
            masses = [element_info(symbol).atomic_mass for symbol in symbols]
            density = ion_density_bohr3(rho_g_cc, float(fractions @ masses))
            check("mass density from AA volumes", 1.0 / mean_volume, density)


def electronic_result_diagnostics(result: Mapping[str, Any]) -> dict[str, Any]:
    """Copy final matching and bound-search evidence without certifying it.

    Direct result fields take precedence over metadata. The separate external
    solve's status takes precedence for its own input/output matching flags.
    Missing evidence stays None; an early failed SCF iterate is not a final
    failure. No acceptance threshold is inferred from a raw map residual.
    """
    meta = result.get("meta", {})
    meta = meta if isinstance(meta, Mapping) else {}
    keys = (
        "continuum_matching_window_full_valid",
        "continuum_matching_window_ext_valid",
        "continuum_matching_window_ext_output_valid",
        "final_state_map_error",
        "bound_basis_mode",
        "bound_basis_l_list",
        "bound_basis_n_states_by_l",
        "bound_basis_saturated",
        "bound_basis_radial_saturated_l",
        "bound_basis_angular_saturated",
        "bound_auto_search",
    )
    recorded = {
        key: result[key] if result.get(key) is not None else meta.get(key)
        for key in keys
    }
    external = result.get("ext_status", {})
    if isinstance(external, Mapping):
        for key in (
            "continuum_matching_window_ext_valid",
            "continuum_matching_window_ext_output_valid",
        ):
            if external.get(key) is not None:
                recorded[key] = external[key]
    return deepcopy(recorded)


def aa_ion_density(entry: Mapping[str, Any]) -> float:
    """Return the AA-cell ion density, never the mixture's partial density."""
    aa = entry["result"]
    for key in ("n_i", "n_i_bohr3"):
        if key in aa:
            return float(aa[key])
    meta = aa.get("meta", {})
    if isinstance(meta, Mapping) and "n_i_bohr3" in meta:
        return float(meta["n_i_bohr3"])
    if "volume_bohr3" in entry:
        return 1.0 / float(entry["volume_bohr3"])
    r_ws = aa.get("r_ws", entry.get("r_ws_bohr"))
    if r_ws is not None and np.isfinite(float(r_ws)) and float(r_ws) > 0.0:
        return float(3.0 / (4.0 * np.pi * float(r_ws)**3))
    raise ValueError(
        f"Species {entry.get('element', '?')!r} lacks n_i, volume, and Rws data."
    )


def electronic_species_vectors(entries: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Collect available AA summary fields in the workflow species order."""
    results = [entry["result"] for entry in entries]
    out = {"n_i_aa": np.asarray([aa_ion_density(entry) for entry in entries])}
    for key in ("zbar_partition", "n0", "mu"):
        if all(key in aa for aa in results):
            out[key] = np.asarray([aa[key] for aa in results], dtype=float)
    if all("zbar_ws" in aa or "zbar" in aa for aa in results):
        out["zbar_aa_ws"] = np.asarray([
            aa.get("zbar_ws", aa.get("zbar")) for aa in results
        ], dtype=float)
    if all("zstar" in aa or "n0" in aa for aa in results):
        out["zstar"] = np.asarray([
            float(aa["zstar"]) if "zstar" in aa
            else float(aa["n0"]) / out["n_i_aa"][i]
            for i, aa in enumerate(results)
        ])
    return out


_SPECIES_PROFILES = (
    "n_scr_r", "n_scr_k", "q_k", "n_ion_r", "n_ion_k", "f_k",
    "v_ie_k", "v_ei_k", "v_ie_r", "v_ei_r", "c_ie_k", "c_ie_r",
    "gii_r", "sii_k",
)
_SPECIES_SCALARS = (
    "zbar", "zbar_qoz", "zbar_partition", "zbar_aa_ws", "zbar_electronic",
    "zbar_screening_integral_raw", "n_i",
)
_PAIR_PROFILES = (
    "gij_r", "sij_k", "hij_r", "cij_r", "vij_r", "vij_k",
    "bridge_r", "hnc_effective_potential_r",
)
_CHARGE_SCALARS = (
    "q_scr_raw", "q_scr_used", "q_scr_rel", "scale_factor", "total_scale_factor",
    "q_scr_trapz_raw", "q_scr_trapz_used", "q_scr_dst_raw", "q_scr_dst_used",
    "zbar_target", "zbar_partition", "q_scr_native_raw", "pa_charge_residual_native",
    "zbar_aa_ws", "zbar_electronic",
)


def _species_array(value: Any, n_species: int, rank: int, key: str) -> np.ndarray:
    array = np.asarray(value)
    # Scalars have one species axis; profiles additionally have a grid axis.
    if n_species == 1 and array.ndim == (0 if rank == 1 else 1):
        array = array.reshape((1,) * (rank - array.ndim) + array.shape)
    prefix = array.shape if rank == 1 else array.shape[:-1]
    expected = (n_species,) * (1 if rank == 1 else rank - 1)
    if array.ndim != rank or prefix != expected:
        raise ValueError(f"{key} has shape {array.shape}; expected species axes {expected} "
                         f"and {rank} dimensions.")
    return array


def ionic_species_axes(
    ion: dict[str, Any],
    *,
    n_species: int,
    electronic_vectors: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Return QOZ/HNC fields with explicit species axes, including Ns=1."""
    out = dict(ion)
    for keys, rank in ((_SPECIES_SCALARS, 1), (_SPECIES_PROFILES, 2), (_PAIR_PROFILES, 3)):
        for key in keys:
            if key in ion:
                out[key] = _species_array(ion[key], n_species, rank, key)
    # AA-cell densities and bulk partial ion densities are distinct in mixtures.
    for key in ("zstar", "n_i_aa"):
        if key in electronic_vectors:
            out[key] = electronic_vectors[key]
    if "charge_fix" in ion:
        charge = dict(ion["charge_fix"])
        for key in _CHARGE_SCALARS:
            if key in charge:
                charge[key] = _species_array(charge[key], n_species, 1, key)
        out["charge_fix"] = charge
    return out
