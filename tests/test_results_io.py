"""Regression tests for pickle-free, atomic electronic-result archives."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from otter.io.results import save_full_external_data, save_mixture_data


def _assert_pickle_free(path: Path) -> None:
    with np.load(path, allow_pickle=False) as payload:
        assert payload.files
        assert all(payload[key].dtype.kind != "O" for key in payload.files)


def test_full_external_archive_is_pickle_free_with_none_metadata(tmp_path) -> None:
    r = np.linspace(0.01, 2.0, 16)
    written = save_full_external_data(
        output_dir=tmp_path,
        element_symbol="C",
        z=6,
        temperature_ev=10.0,
        rho_g_cc=3.0,
        result={
            "r": r,
            "n_full": np.exp(-r),
            "meta": None,
            "ext_status": None,
            "mu_root_diagnostics": None,
            "zstar": 2.5,
            "bound_q_ion_ws": np.asarray(((1.2, 0.1), (0.2, np.nan))),
        },
        metadata={"optional": None, "converged": True},
    )
    path = Path(written["data_npz"])
    _assert_pickle_free(path)
    with np.load(path, allow_pickle=False) as payload:
        assert payload["zstar"].item() == 2.5
        assert payload["meta_optional"].item() == "null"
        np.testing.assert_allclose(
            payload["bound_q_ion_ws"],
            np.asarray(((1.2, 0.1), (0.2, np.nan))),
            equal_nan=True,
        )
    assert not list(tmp_path.glob(f".{path.name}.*.tmp"))


def test_mixture_archive_encodes_nonnumeric_history_without_objects(tmp_path) -> None:
    r = np.linspace(0.01, 2.0, 16)

    def species(symbol: str, count: float) -> dict:
        return {
            "element": symbol,
            "count": count,
            "x": count / 3.0,
            "volume_bohr3": 10.0,
            "r_ws_bohr": 1.0,
            "result": {
                "r": r,
                "n_full": np.exp(-r),
                "n0": 0.01,
                "zstar": 0.1,
                "mu": 0.1,
                "dos_cont_ws_energy_ha": np.arange(int(count)+2) * .1,
                "dos_cont_ws": np.arange(int(count)+2) * 1.5,
                "r_ws": 1.0,
                "stage2_cont_e_max_final": 7.0 * count,
                "full_resonance_peaks": [],
            },
        }

    written = save_mixture_data(
        output_dir=tmp_path,
        mixture_label="CH2",
        temperature_ev=10.0,
        rho_g_cc=1.0,
        result={
            "species": [species("C", 1.0), species("H", 2.0)],
            "history": [
                {"method": "bracket", "diagnostic": {"eligible": True}},
                {"method": "brentq", "diagnostic": None},
            ],
            "meta": {"root_detail": None},
        },
    )
    path = Path(written["data_npz"])
    _assert_pickle_free(path)
    with np.load(path, allow_pickle=False) as payload:
        entries = json.loads(payload["meta_json"].item())["electronic_convergence"]
        assert entries["C"]["cont_stage2_e_max_final"] == 7.0
        assert entries["H"]["cont_stage2_e_max_final"] == 14.0
        assert entries["H"]["full_resonance_peaks"] == []
        for symbol, size in (("C", 3), ("H", 4)):
            np.testing.assert_array_equal(payload[f"{symbol}_dos_cont_ws_energy_ha"], np.arange(size)*.1)
            np.testing.assert_array_equal(payload[f"{symbol}_dos_cont_ws"], np.arange(size)*1.5)
        assert payload["history_method"].tolist() == [
            '"bracket"',
            '"brentq"',
        ]
        assert payload["history_diagnostic"].dtype.kind == "U"
        assert payload["meta_root_detail"].item() == "null"
        assert payload["C_zstar"].item() == payload["H_zstar"].item() == 0.1
    assert not list(tmp_path.glob(f".{path.name}.*.tmp"))


def test_full_only_reexport_masks_legacy_pseudoatom_charge(tmp_path) -> None:
    saved = save_full_external_data(
        output_dir=tmp_path, element_symbol="Fe", z=26, temperature_ev=1.0,
        rho_g_cc=8.0, result={"ext_status": {"enabled": False}},
        metadata={"pa_charge_residual": 6886.0, "q_pa_all": 6912.0},
    )
    with np.load(saved["data_npz"], allow_pickle=False) as data:
        assert not data["meta_ext_enabled"].item()
        assert np.isnan(data["meta_q_pa_all"].item())
        assert np.isnan(json.loads(data["meta_json"].item())["pa_charge_residual"])


@pytest.mark.parametrize(
    ("suffix", "paired_suffix"), [("", ""), ("run", "run"), ("", "dos")]
)
def test_resonance_dos_round_trip_on_distinct_energy_grids(
    tmp_path, monkeypatch, suffix, paired_suffix
):
    from otter.electronic import spectra
    from otter.io import save_resonance_window

    native = np.array([.05, .2])
    state = dict(stage2_converged=True, threshold_state_status="resolved", meta={},
                 r=np.arange(1., 5.), r_ws=2., mu=.25, v_full=np.zeros(4),
                 stage2_cont_e_max_final=2., dos_cont_ws_energy_ha=native,
                 dos_cont_ws=np.array([1., 2.]),
                 full_resonance_peaks=[dict(l=1, peak_ha=center, fwhm_ha=.01)
                                       for center in (.3, .42)])
    cfg = spectra.FullExternalConfig(
        "Fe", 1., 8., save_data=True, save_output_dir=tmp_path, save_suffix=suffix,
    )
    paired_kwargs = dict(
        output_dir=tmp_path, element_symbol="Fe", z=26, temperature_ev=1.,
        rho_g_cc=8., suffix=paired_suffix, result={"n_ext": np.ones(4)},
        metadata={"ext_enabled": True},
    )
    paired = Path(save_full_external_data(**paired_kwargs)["data_npz"])
    paired_before = paired.read_bytes()

    def solve(config):
        assert not config.save_data  # The spectrum and SCF share a single write.
        return state.copy()

    def measure(aa, bounds, *, l, **kwargs):
        size = 7 if bounds[0] < .3 else 13
        e = np.linspace(*bounds, size)
        channels = e[:, None] * np.arange(1, 4)
        return dict(l=l, r_ws_bohr=aa["r_ws"], mu_ha=aa["mu"], temperature_ha=.04,
                    peak_ha=e[size//2], half_height_ha=e[[1, -2]], fwhm_ha=e[-2]-e[1],
                    partial_dos=channels[:, l], cumulative_electrons=e-e[0],
                    electrons=e[-1]-e[0], three_point_electrons=.06,
                    spectrum=dict(energy_ha=e, partial_spectrum_per_ha=channels[:, None, :],
                                  phase_shift_rad=channels/2, phase_derivative_rad_per_ha=channels/3))

    monkeypatch.setattr(spectra, "solve_full_only", solve)
    monkeypatch.setattr(spectra, "compute_resonance_window", measure)
    monkeypatch.setattr(spectra, "continuum_dos_in_sphere", lambda v, r, e, radius: np.sqrt(e))
    result = spectra.solve_resonance_spectrum(cfg)
    path = Path(result["saved_paths"]["data_npz"])
    assert paired.read_bytes() == paired_before
    assert paired.parent == tmp_path
    stem = "FeZ26_Te1_rho8" + (f"_{suffix}" if suffix else "")
    assert path == tmp_path / "dos" / f"{stem}_dos.npz"
    dos_before = path.read_bytes()
    save_full_external_data(**paired_kwargs)
    assert path.read_bytes() == dos_before
    assert result["state"]["saved_paths"] == result["saved_paths"]
    _assert_pickle_free(path)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["resonance_count"].item() == 2
        np.testing.assert_array_equal(archive["dos_cont_ws_energy_ha"], native)
        for key in ("energy_ha", "dos_per_ha"):
            np.testing.assert_array_equal(archive[key], result[key])
        for i, window in enumerate(result["resonances"]):
            prefix = f"resonance_{i}_"
            single = save_resonance_window(tmp_path / f"window_{i}.npz", window)
            with np.load(single, allow_pickle=False) as saved:
                for key in saved.files:
                    np.testing.assert_array_equal(archive[prefix + key], saved[key])
                np.testing.assert_array_equal(saved["energy_ha"], window["spectrum"]["energy_ha"])
                np.testing.assert_array_equal(saved["partial_dos_per_ha"], window["partial_dos"])
                np.testing.assert_array_equal(saved["channel_dos_per_ha"][:, window["l"]],
                                              saved["partial_dos_per_ha"])
                for key in ("phase_shift_rad", "phase_derivative_rad_per_ha"):
                    np.testing.assert_array_equal(saved[key], window["spectrum"][key])
        assert archive["resonance_0_energy_ha"].size != archive["resonance_1_energy_ha"].size

    state["full_resonance_peaks"] = []
    spectra.solve_resonance_spectrum(cfg)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["resonance_count"].item() == 0
        assert "resonance_0_l" not in archive
        assert archive["dos_per_ha"].size > 0

    state["stage2_converged"] = False
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="converge"):
        spectra.solve_resonance_spectrum(cfg)
    assert path.read_bytes() == before
