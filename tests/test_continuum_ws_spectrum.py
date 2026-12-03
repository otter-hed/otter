"""Finite-volume spectra must reproduce the continuum WS electron count."""

import numpy as np
import pytest

from otter.electronic import full_external as fe, ks_dft as ks


def test_free_ws_spectrum_has_states_per_hartree_and_the_actual_energy_range():
    r = np.linspace(0.0, 3.0, 6001)
    energies = np.array([1e-5, 0.1, 0.2, 0.3, 12.0])
    ideal = np.sqrt(2 * energies) / np.pi**2
    basis = np.broadcast_to(ideal[:, None], (energies.size, r.size)).copy()
    r_ws = 1.37
    actual = ks._continuum_ws_spectrum(
        r, basis, energies, 0.2, 0.1, r_ws,
    )
    volume = 4 * np.pi * r_ws**3 / 3
    np.testing.assert_allclose(actual["dos_cont_ws"], volume * ideal, rtol=1e-7)
    np.testing.assert_array_equal(actual["dos_cont_ws_energy_ha"], energies)
    np.testing.assert_allclose(
        actual["dos_cont_ws_fd"],
        actual["dos_cont_ws"] * ks.fermi_dirac(energies, 0.2, 0.1),
    )
    assert not any(np.shares_memory(value, basis) for value in actual.values())


@pytest.mark.parametrize("exact_boundary", [False, True])
def test_spectrum_uses_the_same_occupied_panel_rule_and_ws_boundary(exact_boundary):
    r = np.linspace(0.0, 3.0, 61)
    energies = np.array([0.1, 0.4, 0.7])
    panels = [[0.1, 0.7]]
    basis = (1 + energies[:, None]**2) * np.exp(-r[None, :])
    original = basis.copy()
    weights = ks._occupied_simpson_weights(energies, panels, 0.2, 0.03)
    actual = ks._continuum_ws_spectrum(
        r, basis, energies, 0.2, 0.03, 1.37, panels=panels,
        interpolate_boundary=exact_boundary,
    )
    density = weights @ basis
    count = ks._electron_count(
        r, density, 1.37, interpolate_boundary=exact_boundary,
    )
    assert actual["dos_cont_ws"] @ actual["dos_cont_ws_occupied_weights_ha"] == pytest.approx(
        count, rel=1e-14, abs=1e-14,
    )
    np.testing.assert_array_equal(basis, original)
    # FD varies across the panel; endpoint FD times Simpson weights is a
    # different rule from integrating FD against the quadratic spectrum.
    naive = ks._trapz_weights(energies) * actual["dos_cont_ws_fd"]
    assert abs(naive.sum() - count) > 1e-3


def test_ws_spectrum_rejects_a_sphere_outside_the_solved_domain():
    with pytest.raises(ValueError, match="WS sphere"):
        ks._continuum_ws_spectrum(
            np.linspace(0, 1, 20), np.ones((3, 20)),
            np.array([0.1, 0.2, 0.3]), 0.2, 0.1, 1.1,
        )


def test_resonance_dos_and_density_use_identical_occupied_weights():
    r = np.linspace(0., 3., 61)
    x = np.polynomial.legendre.leggauss(8)[0]
    energies = np.r_[.1, .2, .3, .5+.2*x]
    basis = (1+energies[:, None]**2)*np.exp(-r[None, :])
    panels, gauss = [(.1, .3)], [(.3, .7)]
    weights = ks._occupied_simpson_weights(
        energies, panels, .4, .001, gauss_panels=gauss,
    )
    result = ks._continuum_ws_spectrum(
        r, basis, energies, .4, .001, 1.37, panels=panels, gauss_panels=gauss,
    )
    actual = result['dos_cont_ws'] @ result['dos_cont_ws_occupied_weights_ha']
    expected = ks._electron_count(r, weights @ basis, 1.37)
    assert actual == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("level_energy", [-0.5, -0.001])
def test_bound_and_continuum_ws_spectra_use_consistent_finite_volume_units(
    level_energy,
):
    r = np.linspace(1e-8, 10.0, 10001)
    # Normalized hydrogenic 1s orbital, R(r)=2 exp(-r), y=sqrt(r) R(r).
    vectors = (2 * np.sqrt(r) * np.exp(-r))[None, :, None]
    energies = np.array([[level_energy]])
    continuum_grid = np.array([1e-6, 0.1, 0.3, 6.0])
    actual = fe._build_bound_tables_and_dos(
        r=r, v_full=-1/r, l_list=np.array([0]), n_states=1,
        mu=0.1, temperature_ha=0.2, energy_cut=0.0, gamma=0.1, n_jobs=1,
        eigvals=energies, eigvecs=vectors, r_ws=1.37,
        continuum_energy_ha=continuum_grid,
    )
    enclosed_probability = 1 - np.exp(-2 * 1.37) * (1 + 2 * 1.37 + 2 * 1.37**2)
    assert np.trapezoid(actual["dos_bound_ws"], actual["dos_energy_ha"]) == pytest.approx(
        2 * enclosed_probability, rel=1e-6,
    )
    assert actual["dos_energy_ha"][-1] == 6.0
    assert all(e in actual["dos_energy_ha"] for e in continuum_grid)
    # Legacy whole-orbital weights retain their existing per-ion definition.
    assert np.trapezoid(actual["dos_bound"], actual["dos_energy_ha"]) == pytest.approx(2.0)
