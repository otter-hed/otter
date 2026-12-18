"""Fast contract tests for portable q/f/g/S state files."""

from __future__ import annotations

import json

import numpy as np
import pytest

from otter import __version__
from otter._workflow_results import ionic_species_axes
from otter.data import element
from otter.io.state import (
    STATE_SCHEMA_VERSION,
    StateExportOptions,
    build_state_arrays,
    load_plasma_state,
    save_plasma_state,
    validate_state_arrays,
)
from otter.numerics.transforms import (
    precompute_dst_lattice_transform_like,
    radial_forward,
)
from otter.workflows import (
    PlasmaWorkflowConfig,
    continue_plasma_workflow_from_electronic_result,
)


@pytest.mark.parametrize("n_species", [1, 2, 3, 4])
@pytest.mark.parametrize("profile", ["complete", "electronic_summary", "ion_structure"])
def test_unified_access_does_not_change_portable_export(tmp_path, n_species, profile):
    workflow = _synthetic_workflow(n_species)
    options = StateExportOptions(profile=profile)
    before = build_state_arrays(workflow, options=options)
    continued = continue_plasma_workflow_from_electronic_result(
        PlasmaWorkflowConfig(elements=workflow["species_symbols"],
                             counts=workflow["species_counts"],
                             temperature_ev=10.0, rho_g_cc=1.0,
                             save_state_npz=False),
        electronic_kind=workflow["electronic"]["kind"],
        electronic_result=workflow["electronic"]["result"],
    )
    workflow["electronic"] = continued["electronic"]
    workflow["ion"] = ionic_species_axes(
        workflow["ion"], n_species=n_species,
        electronic_vectors=continued["electronic"],
    )
    save_plasma_state(tmp_path / "state.npz", workflow, options=options)
    after = load_plasma_state(tmp_path / "state.npz")
    assert before.keys() == after.keys()
    for key in before:
        np.testing.assert_array_equal(before[key], after[key], err_msg=key)


@pytest.mark.parametrize("n_species", [1, 2])
def test_orbital_wavefunctions_and_form_factors_roundtrip(tmp_path, n_species):
    workflow = _synthetic_workflow(n_species)
    entries = ([{"result": workflow["electronic"]["result"]}] if n_species == 1
               else workflow["electronic"]["result"]["species"])
    for entry in entries:
        aa = entry["result"]
        aa["r_bound"] = np.linspace(0.001, 8.0, 91)
        aa["bound_wavefunction_r"] = np.zeros((2, 2, 91))
        aa["bound_wavefunction_r"][0, 0] = np.exp(-aa["r_bound"])
        aa["bound_wavefunction_r"][1, 0] = -aa["r_bound"] * np.exp(-aa["r_bound"])
    options = StateExportOptions(r_max_bohr=1.0, k_max_bohr_inv=5.0)
    arrays = build_state_arrays(workflow, options=options)
    save_plasma_state(tmp_path / "orbitals.npz", workflow, options=options)
    saved = load_plasma_state(tmp_path / "orbitals.npz")
    for i, entry in enumerate(entries):
        prefix = f"species_{i}_"
        aa = entry["result"]
        mask = aa["r_bound"] < 1.0
        np.testing.assert_array_equal(saved[prefix + "bound_wavefunction_r"],
                                      aa["bound_wavefunction_r"][:, 0, :][:, mask])
        # Cropping real space must not truncate the input to the transform.
        np.testing.assert_allclose(saved[prefix + "ion_orbital_density_k"].sum(axis=0),
                                   saved["f_k"][i], atol=1e-13)
        np.testing.assert_array_equal(saved[prefix + "orbital_k_bohr_inv"], saved["k_bohr_inv"])
        np.testing.assert_array_equal(arrays[prefix + "bound_wavefunction_r"], saved[prefix + "bound_wavefunction_r"])
    small = build_state_arrays(workflow, options=StateExportOptions(profile="electronic_summary"))
    assert not any("wavefunction" in key or "orbital_density" in key for key in small)
    invalid = dict(arrays)
    invalid["species_0_bound_wavefunction_r"] = np.zeros((1, 1))
    with pytest.raises(ValueError, match="orbital/grid shape"):
        validate_state_arrays(invalid)


def _synthetic_workflow(n_species: int = 1) -> dict:
    transform = precompute_dst_lattice_transform_like(np.linspace(1.0e-4, 32.0, 257))
    r = np.asarray(transform.r)
    k = np.asarray(transform.k)
    symbols = ["C", "H", "O", "N"][:n_species]
    counts = [float(i + 1) for i in range(n_species)]

    entries = []
    n_ion = np.empty((n_species, r.size))
    n_scr = np.empty((n_species, r.size))
    for idx, symbol in enumerate(symbols):
        n_ion[idx] = (0.3 + 0.1 * idx) * np.exp(-(0.8 + idx) * r)
        n_scr[idx] = (0.2 + 0.05 * idx) * np.exp(-(0.5 + idx) * r)
        result = {
            "element": symbol,
            "Z": element(symbol).z,
            "r": r,
            "r_ws": np.cbrt(3.0 / (4.0 * np.pi * (0.05 + 0.01 * idx))),
            "mu": 0.2,
            "n_i": 0.05 + 0.01 * idx,
            "n0": 0.1 + 0.02 * idx,
            "n_full": 0.1 + n_ion[idx] + n_scr[idx],
            "n_bound": n_ion[idx],
            "n_cont": 0.1 + n_scr[idx],
            "n_free": 0.1 + n_scr[idx],
            "n_ext": np.full_like(r, 0.1),
            "n_pa": n_ion[idx] + n_scr[idx],
            "n_ion": n_ion[idx],
            "n_scr": n_scr[idx],
            "v_full": -np.exp(-r) / r,
            "v_scf": -np.exp(-r) / r,
            "v_ext": 0.05 * np.exp(-r),
            "v_nuc": -element(symbol).z / r,
            "v_H": np.exp(-r) / r,
            "v_xc": -0.01 * np.exp(-r),
            "zbar": 2.0 if symbol == "C" else 1.0,
            "zbar_partition": 1.9 if symbol == "C" else 0.9,
            "zbar_ws": 2.0 if symbol == "C" else 1.0,
            "bound_energy_cut_ha": 0.0,
            "bound_l_list": np.asarray([0, 1]),
            "bound_energy_ha": np.asarray([[-1.0, np.inf], [-0.2, np.inf]]),
            "bound_fd": np.asarray([[0.9, 0.0], [0.6, 0.0]]),
            "bound_m": np.asarray([[1.0, 0.0], [0.8, 0.0]]),
            "bound_fdm": np.asarray([[0.9, 0.0], [0.48, 0.0]]),
            "bound_occ_deg_fd": np.asarray([[1.8, 0.0], [3.6, 0.0]]),
            "bound_occ_deg_fdm": np.asarray([[1.8, 0.0], [2.88, 0.0]]),
            "bound_q_ion_ws": np.asarray([[1.7, np.nan], [2.5, np.nan]]),
            "bound_orbital_density_r": np.asarray(
                [
                    [0.6 * n_ion[idx], np.zeros_like(r)],
                    [0.4 * n_ion[idx], np.zeros_like(r)],
                ]
            ),
            "ion_orbital_density_r": np.asarray(
                [
                    [0.7 * n_ion[idx], np.zeros_like(r)],
                    [0.3 * n_ion[idx], np.zeros_like(r)],
                ]
            ),
        }
        entries.append(
            {
                "element": symbol,
                "Z": result["Z"],
                "count": counts[idx],
                "x": counts[idx] / sum(counts),
                "volume_bohr3": 1.0 / result["n_i"],
                "r_ws_bohr": result["r_ws"],
                "mu_ha": result["mu"],
                "result": result,
            }
        )

    q_k = radial_forward(n_scr, transform)
    temperature_ha = 10.0 / 27.211386245988
    chi_ee_k = -np.ones_like(k)
    v_ie_k = q_k / chi_ee_k
    c_ie_k = -v_ie_k / temperature_ha
    v_ee_k = 4.0 * np.pi / k**2
    c_ee_k = -v_ee_k / temperature_ha
    gij = np.ones((n_species, n_species, r.size))
    hij = np.zeros_like(gij)
    cij = np.zeros_like(gij)
    vij_r = np.ones_like(gij)
    vij_k = np.ones((n_species, n_species, k.size))
    sij = np.zeros((n_species, n_species, k.size))
    for i in range(n_species):
        sij[i, i] = 1.0

    if n_species == 1:
        electronic = {
            "kind": "single_species",
            "result": entries[0]["result"],
        }
        n_scr_r_out = n_scr[0]
        n_scr_k_out = q_k[0]
        gij_out = gij[0, 0]
        sij_out = sij[0, 0]
        zbar_out = 2.0
        n_i_out = 0.05
        v_ie_k_out = v_ie_k[0]
        c_ie_k_out = c_ie_k[0]
    else:
        electronic = {
            "kind": "mixture",
            "result": {"species": entries},
        }
        n_scr_r_out = n_scr
        n_scr_k_out = q_k
        gij_out = gij
        sij_out = sij
        zbar_out = np.asarray([entry["result"]["zbar"] for entry in entries])
        n_i_out = 0.02 * np.arange(1, n_species + 1)
        v_ie_k_out = v_ie_k
        c_ie_k_out = c_ie_k

    return {
        "configuration": {
            "temperature_ev": 10.0,
            "rho_g_cc": 1.0,
            "qoz_response_lfc_model": "chabrier1990",
        },
        "citation_keys": ["StarrettSaumon2014", "Chabrier1990"],
        "formula": None,
        "species_symbols": symbols,
        "species_counts": counts,
        "temperature_ev": 10.0,
        "ion_temperature_ev": 10.0,
        "rho_g_cc": 1.0,
        "electronic": electronic,
        "ion": {
            "kind": "one_component" if n_species == 1 else "multicomponent",
            "sij_convention": "ashcroft_langreth",
            "r": r,
            "k": k,
            "n_scr_r": n_scr_r_out,
            "n_scr_k": n_scr_k_out,
            "v_ie_k": v_ie_k_out,
            "v_ei_k": v_ie_k_out,
            "v_ee_k": v_ee_k,
            "c_ie_k": c_ie_k_out,
            "c_ee_k": c_ee_k,
            "chi0_k": -2.0 * np.ones_like(k),
            "chi_ee_k": chi_ee_k,
            "gee_k": 0.2 * np.ones_like(k),
            "gij_r": gij_out,
            "sij_k": sij_out,
            "hij_r": hij[0, 0] if n_species == 1 else hij,
            "cij_r": cij[0, 0] if n_species == 1 else cij,
            "vij_r": vij_r[0, 0] if n_species == 1 else vij_r,
            "vij_k": vij_k[0, 0] if n_species == 1 else vij_k,
            "zbar": zbar_out,
            "n_i": n_i_out,
            "hnc_converged": True,
            "hnc_best_residual": 1.0e-7,
            "closure_transform_max_abs": 2.0e-8,
            "qoz_zbar_mode": "pseudoatom_partition",
            "qoz_response_chi0_model": "lindhard_fd",
            "qoz_response_lfc_model": "chabrier1990",
            "charge_fix": {"q_scr_rel": [1.0e-8] * n_species},
            "residual_history": [1.0e-3, 1.0e-7],
        },
    }


@pytest.mark.parametrize("n_species", [1, 2])
def test_state_arrays_preserve_q_f_g_s_contract(n_species: int) -> None:
    arrays = build_state_arrays(_synthetic_workflow(n_species))
    assert arrays["schema_version"].item() == STATE_SCHEMA_VERSION
    assert arrays["q_k"].shape[0] == n_species
    assert arrays["f_k"].shape[0] == n_species
    assert arrays["gij_r"].shape[:2] == (n_species, n_species)
    assert arrays["sij_k"].shape[:2] == (n_species, n_species)
    assert arrays["v_ie_k"].shape[0] == n_species
    np.testing.assert_array_equal(arrays["v_ie_k"], arrays["v_ei_k"])
    assert arrays["c_ie_k"].shape[0] == n_species
    assert arrays["v_ee_k"].ndim == 1
    assert arrays["c_ee_k"].ndim == 1
    assert arrays["G_ee_k"].shape == arrays["k_bohr_inv"].shape
    np.testing.assert_array_equal(arrays["G_ee_k"], arrays["gee_k"])
    np.testing.assert_array_equal(arrays["G_ee_k"], arrays["g_ee_k"])
    assert arrays["chi0_k"].shape == arrays["k_bohr_inv"].shape
    assert arrays["chi_ee_k"].shape == arrays["k_bohr_inv"].shape
    assert arrays["vij_r"].shape[:2] == (n_species, n_species)
    assert arrays["vij_k"].shape[:2] == (n_species, n_species)
    assert arrays["species_0_bound_energy_ha"].shape == (2,)
    np.testing.assert_array_equal(arrays["species_0_bound_principal_n"], [1, 2])
    assert arrays["species_0_bound_orbital_density_r"].shape[0] == 2
    assert arrays["species_0_ion_orbital_density_r"].shape[0] == 2
    assert arrays["mu_ha"].shape == (n_species,)
    assert arrays["zstar"].shape == (n_species,)
    np.testing.assert_array_equal(arrays["q_k"], arrays["n_scr_k"])
    np.testing.assert_array_equal(arrays["f_k"], arrays["n_ion_k"])
    assert float(np.max(arrays["r_bohr"])) < 20.0
    assert float(np.max(arrays["k_bohr_inv"])) < 20.0
    metadata = json.loads(str(arrays["metadata_json"].item()))
    assert metadata["producer_version"] == __version__
    assert metadata["model"]["structure_model"] == "IS"
    assert metadata["model"]["lfc_model"] == "chabrier1990"
    assert metadata["units"]["q_k"] == "electron number"
    assert metadata["units"]["v_ie_k"] == "Hartree Bohr^3"
    assert metadata["units"]["v_ei_k"] == metadata["units"]["v_ie_k"]
    assert metadata["units"]["v_ei_r"] == metadata["units"]["v_ie_r"] == "Hartree"
    assert metadata["units"]["c_ee_k"] == "Bohr^3"
    assert metadata["units"]["G_ee_k"] == "dimensionless"
    assert metadata["configuration"]["rho_g_cc"] == 1.0
    assert metadata["configuration_nondefault"] == {
        "temperature_ev": 10.0,
        "rho_g_cc": 1.0,
    }
    assert metadata["citation_keys"] == [
        "StarrettSaumon2014",
        "Chabrier1990",
    ]
    assert metadata["convergence"]["electronic"][0]["species"] == "C"


@pytest.mark.parametrize("n_species", [1, 2])
@pytest.mark.parametrize("profile", ["electronic_summary", "ion_structure", "complete"])
def test_zstar_direct_export_and_legacy_fallback(tmp_path, n_species, profile):
    workflow = _synthetic_workflow(n_species)
    entries = ([{"result": workflow["electronic"]["result"]}] if n_species == 1
               else workflow["electronic"]["result"]["species"])
    if profile == "electronic_summary":
        workflow["ion"] = None
    options = StateExportOptions(profile=profile)
    legacy = build_state_arrays(workflow, options=options)
    np.testing.assert_array_equal(legacy["zstar"], legacy["n0_bohr3"] / legacy["n_i_bohr3"])
    expected = []
    for index, entry in enumerate(entries):
        # A distinguishable rounding bit checks that exports use the stored value.
        value = np.nextafter(legacy["zstar"][index], np.inf)
        entry["result"]["zstar"] = value
        expected.append(value)
    path = save_plasma_state(tmp_path / "explicit.npz", workflow, options=options)
    saved = load_plasma_state(path)
    np.testing.assert_array_equal(saved["zstar"], expected)
    for index, value in enumerate(expected):
        assert saved[f"species_{index}_zstar"] == value
    entries[0]["result"]["zstar"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        build_state_arrays(workflow, options=options)


def test_legacy_zstar_uses_aa_metadata_density_not_bulk_partial_density():
    workflow = _synthetic_workflow(2)
    for index, entry in enumerate(workflow["electronic"]["result"]["species"]):
        aa = entry["result"]
        aa.pop("n_i", None)
        aa.pop("n_i_bohr3", None)
        aa.setdefault("meta", {})["n_i_bohr3"] = 0.3 + index * 0.1
        volume = 1.0 / aa["meta"]["n_i_bohr3"]
        entry["volume_bohr3"] = volume
        entry["r_ws_bohr"] = aa["r_ws"] = np.cbrt(3.0 * volume / (4.0 * np.pi))
        aa["meta"]["Z"] = aa.pop("Z")
        entry.pop("Z", None)
    arrays = build_state_arrays(workflow, options=StateExportOptions(profile="electronic_summary"))
    np.testing.assert_allclose(arrays["n_i_bohr3"], [0.3, 0.4])
    np.testing.assert_array_equal(arrays["species_nuclear_charge"], [6, 1])
    np.testing.assert_array_equal(arrays["zstar"], arrays["n0_bohr3"] / arrays["n_i_bohr3"])


@pytest.mark.parametrize("enable_field", ["ext_status", "meta", "legacy_run_mode"])
def test_disabled_external_placeholders_do_not_claim_a_computed_stage(enable_field):
    workflow = _synthetic_workflow(1)
    workflow["ion"] = None
    aa = workflow["electronic"]["result"]
    # TF retains placeholder n_ext and an ext_status even in full-only mode.
    if enable_field == "ext_status":
        aa["ext_status"] = {"enabled": False, "converged": True}
    elif enable_field == "meta":
        aa.setdefault("meta", {})["ext_enabled"] = False
    else:
        aa.setdefault("meta", {})["run_mode"] = "full"
    aa["pa_charge_residual"] = 1e3
    arrays = build_state_arrays(workflow, options=StateExportOptions(profile="electronic_summary"))
    meta = json.loads(str(arrays["metadata_json"].item()))
    assert meta["export"]["computed_stages"] == ["electronic.full"]
    evidence = meta["convergence"]["electronic"][0]
    assert evidence["pa_charge_residual"] is None
    assert evidence["external_converged"] is None


def test_state_guide_save_and_numpy_read_examples_match(tmp_path, monkeypatch):
    from pathlib import Path
    import re
    import otter

    guide = (Path(__file__).resolve().parents[1] / "docs/source/user_guide/state_exports.rst").read_text()
    blocks = re.findall(r"\.\. code-block:: python\n\n((?:   [^\n]*\n|\n)+)", guide)
    blocks = ["\n".join(line[3:] if line.startswith("   ") else line
                         for line in block.splitlines()) for block in blocks]
    save_example = next(block for block in blocks if 'save_state_path="outputs/ch1p36_state.npz"' in block)
    read_example = next(block for block in blocks if 'with np.load("outputs/ch1p36_state.npz"' in block)
    monkeypatch.chdir(tmp_path)

    def solve(config):
        workflow = _synthetic_workflow(2)
        path = save_plasma_state(config.save_state_path, workflow, options=StateExportOptions(
            profile=config.state_export_profile, include_groups=config.state_include_groups,
        ))
        workflow["saved_paths"] = {"state_npz": str(path)}
        return workflow

    monkeypatch.setattr(otter, "solve_plasma_workflow", solve)
    namespace = {}
    exec(compile(save_example, "state_exports:save", "exec"), namespace)
    exec(compile(read_example, "state_exports:numpy", "exec"), namespace)
    assert namespace["Zstar"].shape == (2,)
    assert namespace["S"].shape[:2] == (2, 2)
    assert "G_ee_k" not in namespace["state"]


def test_electronic_summary_is_full_only_and_minimal() -> None:
    workflow = _synthetic_workflow(1)
    workflow["ion"] = None
    result = workflow["electronic"]["result"]
    result["final_state_map_error"] = 2e-7
    result["bound_state_diagnostics"] = {"spectrum_check": {
        "status": "no_additional_pole_in_window", "max_binding_ha": .01}}
    arrays = build_state_arrays(
        workflow,
        options=StateExportOptions(profile="electronic_summary"),
    )
    assert set(arrays) == {
        "schema_version",
        "species_symbols",
        "species_counts",
        "species_number_fraction",
        "species_nuclear_charge",
        "zbar",
        "zbar_partition",
        "zbar_aa_ws",
        "zstar",
        "mu_ha",
        "r_ws_bohr",
        "n0_bohr3",
        "n_i_bohr3",
        "species_0_bound_energy_cut_ha",
        "species_0_bound_energy_ha",
        "species_0_bound_fd",
        "species_0_bound_fdm",
        "species_0_bound_l",
        "species_0_bound_m",
        "species_0_bound_n_index",
        "species_0_bound_occ_deg_fd",
        "species_0_bound_occ_deg_fdm",
        "species_0_bound_principal_n",
        "species_0_bound_q_ion_ws",
        "species_0_mu_ha",
        "species_0_n0_bohr3",
        "species_0_n_i_bohr3",
        "species_0_nuclear_charge",
        "species_0_r_ws_bohr",
        "species_0_zbar_aa",
        "species_0_zbar_partition",
        "species_0_zbar_ws",
        "species_0_zstar",
        "metadata_json",
    }
    metadata = json.loads(str(arrays["metadata_json"].item()))
    electronic = metadata["convergence"]["electronic"][0]
    assert electronic["final_state_map_error"] == 2e-7
    assert electronic["bound_spectrum_check"] == result["bound_state_diagnostics"]["spectrum_check"]
    assert metadata["export"]["profile"] == "electronic_summary"
    assert metadata["export"]["included_groups"] == [
        "bound_levels",
        "electronic_summary",
    ]
    assert metadata["export"]["computed_stages"] == [
        "electronic.full",
        "electronic.external",
    ]
    assert metadata["export"]["restart_capable"] is False


def test_electronic_levels_is_a_compatible_summary_alias() -> None:
    workflow = _synthetic_workflow(1)
    workflow["ion"] = None
    summary = build_state_arrays(
        workflow,
        options=StateExportOptions(profile="electronic_summary"),
    )
    levels = build_state_arrays(
        workflow,
        options=StateExportOptions(profile="electronic_levels"),
    )
    assert set(levels) == set(summary)
    for key in set(levels).difference({"metadata_json"}):
        np.testing.assert_array_equal(levels[key], summary[key])
    assert "species_0_bound_energy_ha" in levels
    assert "species_0_bound_m" in levels
    assert "species_0_r_bohr" not in levels
    assert not any("density_r" in key for key in levels)
    assert not any("v_full_r" in key for key in levels)
    assert "r_bohr" not in levels and "k_bohr_inv" not in levels


def test_ion_structure_profile_omits_qoz_intermediates_and_potentials() -> None:
    arrays = build_state_arrays(
        _synthetic_workflow(2),
        options=StateExportOptions(profile="ion_structure"),
    )
    assert {
        "schema_version",
        "species_symbols",
        "species_counts",
        "species_number_fraction",
        "species_nuclear_charge",
        "zbar",
        "zbar_qoz",
        "zbar_partition",
        "zbar_aa_ws",
        "zstar",
        "mu_ha",
        "r_ws_bohr",
        "n0_bohr3",
        "n_i_bohr3",
        "r_bohr",
        "k_bohr_inv",
        "f_k",
        "q_k",
        "n_ion_k",
        "n_scr_k",
        "gij_r",
        "sij_k",
        "metadata_json",
    } <= set(arrays)
    for species_index in range(2):
        assert f"species_{species_index}_bound_energy_ha" in arrays
        assert f"species_{species_index}_bound_m" in arrays
    assert "chi0_k" not in arrays
    assert "chi_ee_k" not in arrays
    assert "G_ee_k" not in arrays
    assert "vij_r" not in arrays
    assert "species_0_n_full_r" not in arrays
    assert "species_1_n_full_r" not in arrays


def test_include_groups_adds_only_requested_optional_data() -> None:
    workflow = _synthetic_workflow(1)
    ion_only = build_state_arrays(
        workflow,
        options=StateExportOptions(profile="ion_structure"),
    )
    with_potential = build_state_arrays(
        workflow,
        options=StateExportOptions(
            profile="ion_structure",
            include_groups=("pair_potential",),
        ),
    )
    assert set(with_potential).difference(ion_only) == {"vij_r", "vij_k"}
    for key in ion_only:
        if key != "metadata_json":
            np.testing.assert_array_equal(with_potential[key], ion_only[key])


def test_ion_structure_can_include_qoz_electron_response() -> None:
    arrays = build_state_arrays(
        _synthetic_workflow(2),
        options=StateExportOptions(
            profile="ion_structure",
            include_groups=("qoz_response",),
        ),
    )
    for key in (
        "chi0_k",
        "chi_ee_k",
        "G_ee_k",
        "v_ie_k",
        "c_ie_k",
        "v_ee_k",
        "c_ee_k",
        "gij_r",
        "sij_k",
    ):
        assert key in arrays
    assert "vij_k" not in arrays
    assert "hij_r" not in arrays
    assert "species_0_n_full_r" not in arrays


def test_electronic_summary_is_materially_smaller_than_complete(tmp_path) -> None:
    workflow = _synthetic_workflow(2)
    summary = save_plasma_state(
        tmp_path / "summary.npz",
        workflow,
        options=StateExportOptions(profile="electronic_summary"),
    )
    complete = save_plasma_state(tmp_path / "complete.npz", workflow)
    assert summary.stat().st_size < complete.stat().st_size / 4


@pytest.mark.parametrize("n_species", [1, 2, 3, 4])
def test_state_file_round_trips_without_pickle(tmp_path, n_species) -> None:
    path = save_plasma_state(
        tmp_path / "state.npz",
        _synthetic_workflow(n_species),
    )
    loaded = load_plasma_state(path)
    with np.load(path, allow_pickle=False) as raw:
        assert all(raw[key].dtype.kind != "O" for key in raw.files)
    np.testing.assert_allclose(loaded["q_k"], loaded["n_scr_k"])
    np.testing.assert_allclose(loaded["f_k"], loaded["n_ion_k"])
    units = json.loads(loaded["metadata_json"].item())["units"]
    for space, coordinate, unit in (("k", "k_bohr_inv", "Hartree Bohr^3"), ("r", "r_bohr", "Hartree")):
        assert loaded[f"v_ei_{space}"].shape == (n_species, loaded[coordinate].size)
        np.testing.assert_array_equal(loaded[f"v_ei_{space}"], loaded[f"v_ie_{space}"])
        assert units[f"v_ei_{space}"] == units[f"v_ie_{space}"] == unit


def test_ws_spectrum_preserves_its_count_through_state_export(tmp_path):
    workflow = _synthetic_workflow(1)
    spectrum = {
        "dos_cont_ws_energy_ha": np.array([0.1, 0.2, 0.3]),
        "dos_cont_ws": np.array([1.0, 3.0, 2.0]),
        "dos_cont_ws_fd": np.array([0.9, 1.8, 0.4]),
        "dos_cont_ws_occupied_weights_ha": np.array([0.03, 0.08, 0.01]),
    }
    workflow["electronic"]["result"].update(spectrum)
    loaded = load_plasma_state(save_plasma_state(tmp_path / "spectrum", workflow))
    for key, value in spectrum.items():
        np.testing.assert_array_equal(loaded["species_0_" + key], value)
    units = json.loads(loaded["metadata_json"].item())["units"]
    assert units["dos_cont_ws"] == "states Hartree^-1 per WS sphere"
    assert units["dos_cont_ws_occupied_weights_ha"] == "Hartree"
    assert (
        loaded["species_0_dos_cont_ws"]
        @ loaded["species_0_dos_cont_ws_occupied_weights_ha"]
    ) == pytest.approx(0.29)


def test_state_export_preserves_vmhnc_bridge_and_variational_parameters() -> None:
    workflow = _synthetic_workflow(1)
    ion = workflow["ion"]
    r = np.asarray(ion["r"], dtype=float)
    ion.update(
        {
            "hnc_bridge_model": "rosenfeld_ashcroft",
            "bridge_r": -0.1 * np.exp(-r),
            "hnc_effective_potential_r": 1.0 + 0.1 * np.exp(-r),
            "vmhnc_eta": 0.4,
            "vmhnc_sigma_bohr": 2.1,
            "vmhnc_variational_residual": 2.0e-5,
        }
    )
    arrays = build_state_arrays(workflow)
    metadata = json.loads(str(arrays["metadata_json"].item()))

    assert arrays["bridge_r"].shape[:2] == (1, 1)
    assert arrays["hnc_effective_potential_r"].shape == arrays["bridge_r"].shape
    assert arrays["vmhnc_eta"].item() == pytest.approx(0.4)
    assert arrays["vmhnc_sigma_bohr"].item() == pytest.approx(2.1)
    assert metadata["model"]["hnc_bridge_model"] == "rosenfeld_ashcroft"
    assert metadata["convergence"]["vmhnc_variational_residual"] == pytest.approx(
        2.0e-5
    )


def test_single_species_state_recovers_ion_density_from_rws() -> None:
    workflow = _synthetic_workflow(1)
    result = workflow["electronic"]["result"]
    result.pop("n_i")
    arrays = build_state_arrays(workflow)
    expected = 3.0 / (4.0 * np.pi * float(result["r_ws"]) ** 3)
    np.testing.assert_allclose(arrays["n_i_bohr3"], [expected])


def test_state_validator_accepts_legacy_v1_without_interaction_channels() -> None:
    arrays = build_state_arrays(_synthetic_workflow(1))
    legacy = {
        key: value
        for key, value in arrays.items()
        if key not in {"v_ie_k", "v_ei_k", "v_ee_k", "c_ie_k", "c_ee_k", "zstar"}
    }
    legacy["schema_version"] = np.asarray("otter_state_v1")
    metadata = json.loads(str(legacy["metadata_json"].item()))
    metadata["schema_version"] = "otter_state_v1"
    legacy["metadata_json"] = np.asarray(json.dumps(metadata))
    validate_state_arrays(legacy)


def test_state_validator_accepts_legacy_v3_without_canonical_lfc_key() -> None:
    arrays = build_state_arrays(_synthetic_workflow(1))
    legacy = {key: value for key, value in arrays.items() if key != "G_ee_k"}
    legacy["schema_version"] = np.asarray("otter_state_v3")
    metadata = json.loads(str(legacy["metadata_json"].item()))
    metadata["schema_version"] = "otter_state_v3"
    metadata["fields"] = sorted(set(metadata["fields"]) - {"G_ee_k"})
    legacy["metadata_json"] = np.asarray(json.dumps(metadata))
    validate_state_arrays(legacy)


def test_state_validator_accepts_complete_legacy_v4_archive() -> None:
    arrays = build_state_arrays(_synthetic_workflow(1))
    legacy = dict(arrays)
    legacy["schema_version"] = np.asarray("otter_state_v4")
    metadata = json.loads(str(legacy["metadata_json"].item()))
    metadata["schema_version"] = "otter_state_v4"
    legacy["metadata_json"] = np.asarray(json.dumps(metadata))
    validate_state_arrays(legacy)


def test_state_validator_rejects_inconsistent_lfc_compatibility_alias() -> None:
    arrays = build_state_arrays(_synthetic_workflow(1))
    inconsistent = dict(arrays)
    inconsistent["gee_k"] = np.array(arrays["gee_k"], copy=True)
    inconsistent["gee_k"][0] += 1.0e-6
    with pytest.raises(ValueError, match="alias of G_ee_k"):
        validate_state_arrays(inconsistent)


def test_state_save_adds_npz_suffix_and_leaves_no_temporary_file(tmp_path) -> None:
    path = save_plasma_state(tmp_path / "state", _synthetic_workflow(1))
    assert path == tmp_path / "state.npz"
    assert path.is_file()
    assert not list(tmp_path.glob(".state.npz.*.tmp"))


def test_state_export_respects_custom_exclusive_window() -> None:
    arrays = build_state_arrays(
        _synthetic_workflow(1),
        options=StateExportOptions(
            r_max_bohr=8.0,
            k_max_bohr_inv=5.0,
        ),
    )
    assert float(np.max(arrays["r_bohr"])) < 8.0
    assert float(np.max(arrays["k_bohr_inv"])) < 5.0


def test_state_validation_uses_metadata_window_and_rejects_nonfinite_data() -> None:
    arrays = build_state_arrays(
        _synthetic_workflow(1),
        options=StateExportOptions(r_max_bohr=8.0, k_max_bohr_inv=5.0),
    )
    bad_window = dict(arrays)
    metadata = json.loads(str(arrays["metadata_json"].item()))
    metadata["window"]["r_max_bohr_exclusive"] = float(arrays["r_bohr"][-1])
    bad_window["metadata_json"] = np.asarray(json.dumps(metadata))
    with pytest.raises(ValueError, match=r"contains r >="):
        validate_state_arrays(bad_window)

    bad_q = dict(arrays)
    bad_q["q_k"] = np.array(arrays["q_k"], copy=True)
    bad_q["n_scr_k"] = np.array(arrays["n_scr_k"], copy=True)
    bad_q["q_k"][0, 0] = np.nan
    bad_q["n_scr_k"][0, 0] = np.nan
    with pytest.raises(ValueError, match="q_k contains non-finite"):
        validate_state_arrays(bad_q)

    missing_configuration = dict(arrays)
    metadata = json.loads(str(arrays["metadata_json"].item()))
    del metadata["configuration"]
    missing_configuration["metadata_json"] = np.asarray(json.dumps(metadata))
    with pytest.raises(ValueError, match="workflow configuration"):
        validate_state_arrays(missing_configuration)


def test_state_export_rejects_missing_or_unconverged_ion_stage() -> None:
    missing = _synthetic_workflow(1)
    missing["ion"] = None
    with pytest.raises(ValueError, match="ion-structure stage"):
        build_state_arrays(missing)

    unconverged = _synthetic_workflow(1)
    unconverged["ion"]["hnc_converged"] = False
    with pytest.raises(ValueError, match="missing or unconverged HNC"):
        build_state_arrays(unconverged)

    unknown = _synthetic_workflow(1)
    del unknown["ion"]["hnc_converged"]
    with pytest.raises(ValueError, match="missing or unconverged HNC"):
        build_state_arrays(unknown)

    sc_unconverged = _synthetic_workflow(1)
    sc_unconverged["structure_model"] = "SC"
    sc_unconverged["sc_feedback"] = {"converged": False}
    with pytest.raises(ValueError, match="unconverged SC-feedback"):
        build_state_arrays(sc_unconverged)


def test_workflow_state_save_requires_ion_temperature_only_for_ion_profiles() -> None:
    with pytest.raises(ValueError, match="save_state_npz requires"):
        PlasmaWorkflowConfig(
            elements=["C"],
            temperature_ev=10.0,
            rho_g_cc=1.0,
            save_state_npz=True,
        )

    config = PlasmaWorkflowConfig(
        elements=["C"],
        temperature_ev=10.0,
        rho_g_cc=1.0,
        run_mode="full",
        save_state_npz=True,
        state_export_profile="electronic_levels",
    )
    assert config.ion_temperature_ev is None
    assert config.state_export_profile == "electronic_levels"


def test_single_species_rayleigh_weight_on_a_common_grid():
    from otter import rayleigh_weight

    f = np.array([3., 1., 0.])
    q = np.array([1., -1., 2.])
    sii = np.array([0.25, 2., 1.])
    np.testing.assert_array_equal(rayleigh_weight(f, q, sii), [4., 0., 4.])
    with pytest.raises(ValueError, match="wavenumber"):
        rayleigh_weight(f, q[:, None], sii)
    with pytest.raises(ValueError, match="finite"):
        rayleigh_weight(f, q, [1., 1., np.nan])


def test_export_and_reload_reject_species_axis_corruption():
    workflow = _synthetic_workflow(3)
    arrays = build_state_arrays(workflow)
    workflow["species_symbols"] = ["O", "C", "H"]
    with pytest.raises(ValueError, match="species order"):
        build_state_arrays(workflow)
    with pytest.raises(ValueError, match="nuclear charges"):
        validate_state_arrays({**arrays, "species_symbols": np.array(["O", "C", "H"])})
    with pytest.raises(ValueError, match="species_0_nuclear_charge"):
        validate_state_arrays({**arrays, "species_0_nuclear_charge": np.asarray(8.)})
    with pytest.raises(ValueError, match="fractions do not match counts"):
        validate_state_arrays({**arrays, "species_number_fraction":
                               np.roll(arrays["species_number_fraction"], 1)})
