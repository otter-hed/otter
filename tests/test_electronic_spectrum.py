"""Positive finite-radius spectra, bound weights and qualified references."""

from copy import deepcopy

import numpy as np
import pytest

from otter import compute_electronic_spectrum
from otter.electronic import spectra
from otter.electronic.continuum.spectrum import compute_continuum_spectrum
from otter.numerics.grids import create_sqrt_grid


def atomic_state():
    r = create_sqrt_grid(10., 2048, rmin=1e-8).r
    waves = np.zeros((2, 2, r.size))
    waves[0, 0] = 2*np.exp(-r)
    waves[0, 1] = (2-r)*np.exp(-r/2)/(2*np.sqrt(2))
    waves[1, 0] = r*np.exp(-r/2)/(2*np.sqrt(6))
    return {
        "r": r, "r_bound": r, "r_ws": 1.5, "v_full": np.zeros_like(r),
        "converged": True, "threshold_state_status": "resolved",
        "bound_energy_ha": np.array([[-.5, -.125], [-.125, np.nan]]),
        "bound_l_list": np.array([0, 1]),
        "bound_wavefunction_r": waves,
        "bound_fd": np.array([[1., .7], [.3, 0.]]),
        "continuum_refinement_diagnostics": {"full": {"status": "unresolved"}},
        # Legacy fields must not be used to generate an independent spectrum.
        "dos_cont_scattering": np.array([-1e30]),
    }


def fake_continuum(monkeypatch):
    def sample(*args, **kwargs):
        return {"radii_bohr": np.asarray(kwargs["radii_bohr"]), "meta": {}}
    monkeypatch.setattr(spectra, "compute_continuum_spectrum", sample)


def test_bound_sticks_have_analytic_finite_radius_weights(monkeypatch):
    fake_continuum(monkeypatch)
    aa = atomic_state()
    original = deepcopy(aa)
    radii = np.array([1., 3., 8.])
    result = compute_electronic_spectrum(
        aa, np.array([.1, .2]), l_max=2, max_energy_step_ha=.1,
        radii_bohr=tuple(radii))
    exact_1s = 2*(1-np.exp(-2*radii)*(1+2*radii+2*radii**2))
    np.testing.assert_allclose(result["bound_weights"][0], exact_1s, rtol=8e-6)
    np.testing.assert_array_equal(result["bound_labels"], ["1s", "2s", "2p"])
    np.testing.assert_array_equal(result["bound_l"], [0, 0, 1])
    np.testing.assert_array_equal(result["bound_fd"], [1., .7, .3])
    assert np.all(np.diff(result["bound_weights"], axis=1) > 0)
    for key in aa:
        if isinstance(aa[key], np.ndarray):
            np.testing.assert_array_equal(aa[key], original[key])
        else:
            assert aa[key] == original[key]
    assert result["meta"]["input_scf"]["continuum_refinement"]["full"][
        "status"] == "unresolved"
    result["meta"]["input_scf"]["continuum_refinement"]["full"]["status"] = "test"
    assert aa["continuum_refinement_diagnostics"] == (
        original["continuum_refinement_diagnostics"])


def test_user_spectrum_matches_free_gas_and_ignores_legacy_phase_dos():
    aa = atomic_state()
    result = compute_electronic_spectrum(
        aa, np.array([.1, .2]), l_max=8, max_energy_step_ha=.05)
    expected = 4*np.pi*aa["r_ws"]**3/3*np.sqrt(2*result["energy_ha"])/np.pi**2
    np.testing.assert_allclose(result["spectrum_per_ha"][:, 0], expected, rtol=2e-6)
    assert result["meta"]["reference"] == "free"
    assert result["meta"]["legacy_scf_phase_cache"] == "not_used"


def test_no_bound_levels_retains_empty_level_axis(monkeypatch):
    fake_continuum(monkeypatch)
    aa = atomic_state()
    aa["bound_energy_ha"][:] = np.nan
    aa["threshold_state_status"] = "none"
    result = compute_electronic_spectrum(
        aa, np.array([.1, .2]), l_max=0, max_energy_step_ha=.1)
    assert result["bound_weights"].shape == (0, 1)
    assert result["bound_labels"].shape == (0,)


def test_no_bound_states_returns_a_positive_continuum_without_mutating_input():
    aa = atomic_state()
    aa["bound_energy_ha"][:] = np.nan
    aa["threshold_state_status"] = "none"
    result = compute_electronic_spectrum(
        aa, np.array([.1, .2]), l_max=8, max_energy_step_ha=.05)
    expected = 4*np.pi*aa["r_ws"]**3/3*np.sqrt(2*result["energy_ha"])/np.pi**2
    np.testing.assert_allclose(result["spectrum_per_ha"][:, 0], expected, rtol=2e-6)
    assert result["bound_weights"].shape == (0, 1)
    assert result["meta"]["input_scf"]["threshold_state_status"] == "none"
    assert np.all(np.isnan(aa["bound_energy_ha"]))
    assert aa["threshold_state_status"] == "none"


@pytest.mark.parametrize("key, value, message", [
    ("converged", False, "converged full"),
    ("threshold_state_status", "unresolved", "resolved bound"),
    ("threshold_state_status", "marginal", "resolved bound"),
    ("threshold_state_status", None, "resolved bound"),
    ("threshold_state_status", "none", "contradicts retained bound"),
    ("bound_l_list", [0, .5], "angular channels"),
    ("bound_fd", [[1., 2.], [.3, 0.]], "FD occupations"),
    ("r_bound", [1., 0.], "align"),
])
def test_invalid_bound_inputs_fail_before_continuum(monkeypatch, key, value, message):
    monkeypatch.setattr(spectra, "compute_continuum_spectrum",
                        lambda *args, **kwargs: pytest.fail("Must not propagate"))
    aa = atomic_state()
    aa[key] = value
    with pytest.raises(ValueError, match=message):
        compute_electronic_spectrum(
            aa, np.array([.1, .2]), l_max=0, max_energy_step_ha=.1)


@pytest.mark.parametrize("radii", [(), (0.,), (11.,), (np.nan,)])
def test_bound_probability_is_not_extrapolated(monkeypatch, radii):
    fake_continuum(monkeypatch)
    with pytest.raises(ValueError, match="bound-wave grid"):
        compute_electronic_spectrum(
            atomic_state(), np.array([.1, .2]), l_max=0,
            max_energy_step_ha=.1, radii_bohr=radii)


def test_resonance_electrons_against_symmetric_lorentzian(monkeypatch):
    # At mu=center the occupations of a symmetric energy pair sum to one.
    e = np.linspace(.5, 1.5, 1001)
    gamma = .02
    partial = 1 / (1 + ((e - 1) / gamma)**2)
    channels = np.stack([partial * 0, partial], axis=-1)[:, None, :]

    def sample(v_eff, r, seeds, **options):
        np.testing.assert_array_equal(seeds, [.5, 1., 1.5])
        return dict(energy_ha=e, partial_spectrum_per_ha=channels)

    monkeypatch.setattr(spectra, "compute_continuum_spectrum", sample)
    state = dict(v_full=None, r=None, r_ws=2., mu=1.)
    result = spectra.compute_resonance_window(
        state, (.5, 1.5), l=1, l_max=1, temperature_ha=.1, max_energy_step_ha=.01,
    )
    actual = gamma * np.arctan(.5/gamma)
    assert result["peak_ha"] == pytest.approx(1.)
    assert result["fwhm_ha"] == pytest.approx(2*gamma)
    assert result["electrons"] == pytest.approx(actual, rel=1e-9)
    assert result["cumulative_electrons"][-1] == pytest.approx(actual, rel=1e-9)
    assert result["three_point_electrons"] == pytest.approx((2+partial[0])/6)


def test_default_resonance_workflow_separates_peaks_in_one_channel(monkeypatch):
    cfg = spectra.FullExternalConfig("Fe", 1., 8.)
    aa = dict(stage2_converged=True, threshold_state_status="resolved", r=np.array([1., 2., 3., 4.]),
              r_ws=2., v_full=np.array([-2., -1., .2, -.3]), stage2_cont_e_max_final=7.,
              full_resonance_peaks=[dict(l=2, peak_ha=e, fwhm_ha=.01)
                                    for e in (.33, .3)])
    monkeypatch.setattr(spectra, "solve_full_only", lambda config: aa)
    monkeypatch.setattr(spectra, "continuum_dos_in_sphere",
                        lambda v, r, e, radius: np.ones_like(e))
    windows = []

    def measure(state, bounds, **kwargs):
        i = len(windows)
        windows.append(bounds)
        center = (.3, .33)[i]
        return dict(spectrum={"energy_ha": np.array(bounds)}, peak_ha=center,
                    half_height_ha=(center-.005, center+.005))

    monkeypatch.setattr(spectra, "compute_resonance_window", measure)
    result = spectra.solve_resonance_spectrum(cfg)
    assert [w["peak_ha"] for w in result["resonances"]] == [.3, .33]
    potential = aa["v_full"] + 3 / aa["r"]**2
    for window in result["resonances"]:
        turns = window["turning_points_bohr"]
        assert len(turns) == 3
        np.testing.assert_allclose(np.interp(turns, aa["r"], potential), window["peak_ha"])
    assert windows[0][1] == windows[1][0] == pytest.approx(.315)
    np.testing.assert_allclose(result["energy_ha"][[0,-1]], [cfg.cont_e_min,7.])
    assert result["state"] is aa

    aa["full_resonance_peaks"] = []
    result = spectra.solve_resonance_spectrum(cfg)
    assert result["resonances"] == []
    assert result["dos_per_ha"].shape == result["energy_ha"].shape
    del aa["full_resonance_peaks"]
    with pytest.raises(RuntimeError, match="search results"):
        spectra.solve_resonance_spectrum(cfg)
