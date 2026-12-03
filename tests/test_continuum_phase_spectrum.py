"""Analytic references for phase sampling and finite-radius spectra."""

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import spherical_jn, spherical_yn

from otter.electronic.continuum import scattering as sc
from otter.electronic.continuum.spectrum import (
    _refine_phase_grid,
    compute_continuum_spectrum,
)
from otter.numerics.grids import create_sqrt_grid


def test_seed_waves_reproduce_free_p_dos_and_phase_derivative():
    from scipy.integrate import simpson

    grid = create_sqrt_grid(16.0, 1500, rmin=1e-7)
    seeds = np.array([0.09, 0.16])
    ws = grid.r[849]
    data = compute_continuum_spectrum(
        np.zeros_like(grid.r), grid.r, seeds, l_max=1, wave_l=1,
        radii_bohr=(ws,), max_energy_step_ha=.015,
    )
    np.testing.assert_array_equal(data["wave_energy_ha"], seeds)
    assert data["wave_u"].shape == (len(seeds), len(grid.r))
    for e, u in zip(seeds, data["wave_u"]):
        k = np.sqrt(2*e)
        exact = np.sqrt(2*k/np.pi) * grid.r * spherical_jn(1, k*grid.r)
        np.testing.assert_allclose(abs(u), abs(exact), rtol=2e-5, atol=1e-7)
        index = np.searchsorted(data["energy_ha"], e)
        integral = simpson(np.r_[0., 6*u[:850]**2], x=np.r_[0., grid.r[:850]])
        assert integral == pytest.approx(data["partial_spectrum_per_ha"][index, 0, 1])
    np.testing.assert_allclose(data["phase_derivative_rad_per_ha"][:,1]*6/np.pi,
                               data["phase_excess_dos_per_ha"][:,1])


@pytest.mark.parametrize("ell", [-1, 2, 0.5, True])
def test_wave_channel_must_be_in_the_requested_spectrum(ell):
    grid = create_sqrt_grid(8., 100, rmin=1e-7)
    with pytest.raises(ValueError, match="wave_l"):
        compute_continuum_spectrum(np.zeros_like(grid.r), grid.r, [0.1, 0.2],
                                   l_max=1, wave_l=ell, max_energy_step_ha=.1)


@pytest.mark.parametrize("background", [0.0, np.pi / 4, np.pi / 2])
def test_resonance_sampling_is_independent_of_background_phase(background):
    """A Breit-Wigner phase has the same spectral weight on any background."""
    center, width = 0.53, 0.003

    def phase(e):
        value = background + np.arctan2(width, center - e)
        return np.array([0.5 * np.angle(np.exp(2j * value))])

    energies, phases = _refine_phase_grid(
        phase, np.array([0.1, 1.0]), max_energy_step_ha=width,
        phase_tol_rad=1e-5, max_nodes=10000,
    )
    expected = background + np.arctan2(width, center - energies)
    expected += np.round((phases[0, 0] - expected[0]) / np.pi) * np.pi
    np.testing.assert_allclose(phases[:, 0], expected, atol=2e-14, rtol=0)
    derivative = PchipInterpolator(energies, phases[:, 0]).derivative()(energies)
    exact = width / ((energies - center)**2 + width**2)
    assert np.max(np.abs(derivative - exact)) / exact.max() < 2e-3
    weight = np.sum(np.diff(phases[:, 0]))
    assert abs(weight - (expected[-1] - expected[0])) < 2e-14


def test_unresolved_phase_sampling_does_not_return_a_dos():
    with pytest.raises(RuntimeError, match="unresolved"):
        _refine_phase_grid(
            lambda e: np.array([e]), np.array([0.1, 1.0]),
            max_energy_step_ha=1e-3, phase_tol_rad=1e-4, max_nodes=10,
        )


@pytest.mark.parametrize("energies", [[0, 1], [1, 1], [2, 1], [1, np.nan]])
def test_phase_grid_requires_ordered_finite_positive_energies(energies):
    with pytest.raises(ValueError, match="strictly increasing"):
        _refine_phase_grid(
            lambda e: np.array([e]), np.array(energies),
            max_energy_step_ha=0.1, phase_tol_rad=1e-4, max_nodes=100,
        )


def test_missing_channels_are_not_interpreted_as_zero_phase():
    with pytest.raises(ValueError, match="same evaluated channels"):
        _refine_phase_grid(
            lambda e: np.zeros(1 if e < 0.5 else 2), np.array([0.1, 1]),
            max_energy_step_ha=0.1, phase_tol_rad=1e-4, max_nodes=100,
        )


def test_free_s_wave_spectrum_includes_exterior_probability():
    grid = create_sqrt_grid(10.0, 1000, rmin=1e-7)
    potential = np.zeros_like(grid.r)
    original = potential.copy()
    result = compute_continuum_spectrum(
        potential, grid.r, np.array([0.1, 0.2]),
        l_max=0, max_energy_step_ha=0.025, radii_bohr=(1.0, 3.0, 8.0),
    )
    k = np.sqrt(2 * result["energy_ha"])[:, None]
    radii = result["radii_bohr"][None, :]
    # 2 integral_0^R [sqrt(2/(pi*k))*sin(kr)]^2 dr.
    exact = 2 / (np.pi * k) * (radii - np.sin(2 * k * radii) / (2 * k))
    np.testing.assert_allclose(result["spectrum_per_ha"], exact, rtol=2e-5)
    assert np.all(np.diff(result["spectrum_per_ha"], axis=1) > 0)
    assert np.max(np.abs(result["phase_excess_dos_per_ha"])) < 2e-6
    np.testing.assert_array_equal(potential, original)
    assert result["meta"]["reference"] == "free"
    assert result["meta"]["evaluated_l"] == [0]
    assert result["meta"]["maximum_fit_relative_residual"] < 1e-7


def test_high_l_fit_residual_does_not_reconstruct_a_rounded_phase():
    grid = create_sqrt_grid(10.0, 1000, rmin=1e-7)
    result = compute_continuum_spectrum(
        np.zeros_like(grid.r), grid.r, np.array([1e-4, 2e-4]),
        l_max=8, max_energy_step_ha=1e-4,
    )
    assert result["meta"]["maximum_fit_relative_residual"] < 1e-6


def test_free_partial_spectra_sum_to_the_ideal_gas():
    grid = create_sqrt_grid(10.0, 1000, rmin=1e-7)
    result = compute_continuum_spectrum(
        np.zeros_like(grid.r), grid.r, np.array([0.1, 0.2]),
        l_max=10, max_energy_step_ha=0.05, radii_bohr=(1.0, 3.0),
    )
    partial = result["partial_spectrum_per_ha"]
    assert partial.shape == (len(result["energy_ha"]), 2, 11)
    assert np.all(partial >= 0)
    np.testing.assert_array_equal(partial.sum(axis=2), result["spectrum_per_ha"])
    volume = 4 * np.pi * result["radii_bohr"]**3 / 3
    ideal = np.sqrt(2 * result["energy_ha"][:, None]) * volume / np.pi**2
    np.testing.assert_allclose(result["spectrum_per_ha"], ideal, rtol=2e-6)


def test_phase_only_spectrum_retains_empty_radius_axes():
    grid = create_sqrt_grid(10.0, 256)
    result = compute_continuum_spectrum(
        np.zeros_like(grid.r), grid.r, np.array([0.1, 0.2]),
        l_max=2, max_energy_step_ha=0.1,
    )
    assert result["partial_spectrum_per_ha"].shape == (3, 0, 3)
    assert result["spectrum_per_ha"].shape == (3, 0)


def test_spectrum_rejects_a_nonfree_tail_without_fallback():
    grid = create_sqrt_grid(10.0, 256)
    with pytest.raises(ValueError, match="No free-reference"):
        compute_continuum_spectrum(
            -1 / grid.r, grid.r, np.array([0.1, 0.2]),
            l_max=1, max_energy_step_ha=0.01,
        )


def test_square_well_spectrum_retains_the_finite_radius_boundary_term():
    """Compare interior and exterior probability with an analytic s wave."""
    grid = create_sqrt_grid(8.0, 4000, rmin=1e-7)
    edge_index = np.searchsorted(grid.r, 1.0)
    edge = (grid.r[edge_index - 1] + grid.r[edge_index]) / 2
    depth = 1.2
    result = compute_continuum_spectrum(
        np.where(grid.r < edge, -depth, 0.0), grid.r,
        np.array([0.04, 0.05]), l_max=0, max_energy_step_ha=2e-4,
        radii_bohr=(1.5, 4.0),
    )
    energy = result["energy_ha"][:, None]
    k, q = np.sqrt(2 * energy), np.sqrt(2 * (energy + depth))
    x = q * edge
    phase = np.arctan2(k * np.sin(x), q * np.cos(x)) - k * edge
    norm2 = 2 / (np.pi * k * (np.sin(x)**2 + (q * np.cos(x) / k)**2))
    interior = norm2 * (edge / 2 - np.sin(2 * x) / (4 * q))
    radii = result["radii_bohr"][None, :]
    exterior = 2 / (np.pi * k) * (
        (radii - edge) / 2
        - (np.sin(2 * (k * radii + phase)) - np.sin(2 * (k * edge + phase)))
        / (4 * k)
    )
    exact = 2 * (interior + exterior)
    # The square-well step is represented on a finite radial grid.
    np.testing.assert_allclose(result["spectrum_per_ha"], exact, rtol=2e-4)
    boundary = -(
        np.sin(2 * k * radii + 2 * phase) - np.sin(2 * k * radii)
    ) / (np.pi * k**2)
    free = 2 / (np.pi * k) * (radii - np.sin(2 * k * radii) / (2 * k))
    phase_dos = result["phase_excess_dos_per_ha"][:, :1]
    np.testing.assert_allclose(free + phase_dos + boundary, exact, rtol=3e-4)


def test_postprocessor_window_is_energy_and_channel_independent():
    grid = create_sqrt_grid(30.0, 500)
    windows = []
    for energy in (0.0049, 0.0050, 0.0051, 0.1):
        for ell in (0, 1, 8):
            window, meta = sc._select_match_window(
                grid.r, 1e-5 * np.exp(-grid.r), energy, ell,
                None, 0.2, None, None, "r", None, 1e-4, 16,
            )
            assert not meta["fallback"]
            windows.append(window)
    assert len(set(windows)) == 1


@pytest.mark.parametrize("potential_tolerance", [None, 1e-4])
def test_scf_matching_retains_its_oscillatory_window(potential_tolerance):
    r = np.linspace(1, 30, 500)
    window, meta = sc._select_match_window(
        r, -1 / r if potential_tolerance is None else np.zeros_like(r), 0.01, 1,
        None, 0.4, None, None, "r", 3.0, potential_tolerance, 16,
    )
    assert not meta["fallback"]
    assert r[window[0]] >= 3 / np.sqrt(0.02)


@pytest.mark.parametrize("reference", ["free", "shifted", "coulomb"])
def test_matching_paths_share_the_physical_phase_convention(reference):
    r = np.linspace(30, 50, 100)
    energy, ell, expected = 0.5, 1, 0.35
    potential = (
        -0.5 / r if reference == "coulomb"
        else np.full_like(r, 0.05 if reference == "shifted" else 0)
    )
    window = (1, len(r))
    basis = sc._resolve_asymptotic_basis_meta(
        r[1:], potential[1:], energy, reference, 0, 0.1, True,
    )
    f, g = sc._build_asymptotic_basis_from_meta(r, energy, ell, basis)
    if reference == "coulomb":
        # Independent leading-order DLMF convention: F~sin, G~cos.
        ff, gg = sc._coulomb_asymptotic_basis(r, 1.0, ell, -0.5)
        raw = ff * np.cos(expected) + gg * np.sin(expected)
    else:
        raw = f * np.cos(expected) - g * np.sin(expected)
    wave, phase, _, meta = sc._match_scattering_u(
        raw, r, potential, energy, ell, match_slice=window,
        match_kr_min=None, match_v_tol=None, match_asymptotic=reference,
    )
    other, other_phase, _, _ = sc._match_scattering_u_preplanned(
        raw, r, energy, ell, window, {}, basis,
    )
    override, fast_phase, scale = sc._match_scattering_scale_preplanned(
        raw, r, energy, ell, window, False, basis,
    )
    assert meta["status"] == "ok" and override is None
    np.testing.assert_allclose([phase, other_phase, fast_phase], expected, atol=2e-14)
    np.testing.assert_allclose(other, wave, atol=2e-14)
    np.testing.assert_allclose(raw * scale, wave, atol=2e-14)


@pytest.mark.parametrize("ell", [1, 2, 3, 4])
def test_square_well_resonant_phase_converges_under_radial_refinement(ell):
    """Compare Numerov with analytic u/u' continuity at a square-well edge.

    A step potential gives second-order radial convergence. The narrow g
    resonance is intentionally sensitive to this error; energy refinement
    alone cannot remove it. The reference is independent of the window fit.
    """
    errors = []
    for nodes in (4096, 8192):
        grid = create_sqrt_grid(8.0, nodes, rmin=1e-7)
        r = grid.r
        index = np.searchsorted(r, 1.0)
        edge = (r[index - 1] + r[index]) / 2
        energy, k = 1.0, np.sqrt(2)
        z = k * edge
        matrix = np.array([
            [z * spherical_jn(ell, z), z * spherical_yn(ell, z)],
            [k * (spherical_jn(ell, z) + z * spherical_jn(ell, z, True)),
             k * (spherical_yn(ell, z) + z * spherical_yn(ell, z, True))],
        ])

        def coefficients(depth):
            x = np.sqrt(2 * (energy + depth)) * edge
            return np.linalg.solve(matrix, [
                edge * spherical_jn(ell, x),
                spherical_jn(ell, x) + x * spherical_jn(ell, x, True),
            ])

        zero = brentq(lambda x: spherical_jn(ell - 1, x), ell + 0.5, ell + 3.8)
        threshold = zero**2 / (2 * edge**2)
        depth = brentq(lambda v: coefficients(v)[0], 0.5 * threshold, threshold)
        a, b = coefficients(depth)
        reference = np.arctan2(-b, a)
        assert np.cos(2 * reference) == pytest.approx(-1.0, abs=1e-12)
        potential = np.where(r < edge, -depth, 0.0)
        raw = sc._numerov_propagate_sqrt(r, potential, energy, ell, grid.dxi)
        _, phase, _, meta = sc._match_scattering_u(
            raw, r, potential, energy, ell, match_kr_min=None,
            match_v_tol=0.0, match_asymptotic="free", match_fallback="raise",
        )
        assert meta["status"] == "ok"
        errors.append(abs(0.5 * np.angle(np.exp(2j * (phase - reference)))))
    assert errors[1] < 0.27 * errors[0]
    assert errors[1] < 5e-3  # Radians; the g-wave step is the limiting case.


def test_small_absolute_tail_does_not_certify_a_free_wave_fit():
    r = create_sqrt_grid(100., 1024).r
    with pytest.raises(RuntimeError, match="Free-reference fit unresolved"):
        compute_continuum_spectrum(
            np.full_like(r, 5e-5), r, np.array([1e-4, 1e-3]),
            l_max=1, max_energy_step_ha=1e-3)


@pytest.mark.parametrize("controls", [
    {"max_energy_step_ha": 0.}, {"phase_tol_rad": -1.},
    {"max_nodes": 2}, {"spectrum_tol": 1.}, {"match_fit_tol": -1.},
])
def test_invalid_controls_fail_before_propagation(monkeypatch, controls):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid input reached propagation.")
    monkeypatch.setattr(sc, "_numerov_propagate_sqrt_compensated", unexpected)
    r = create_sqrt_grid(8, 256).r
    with pytest.raises(ValueError):
        compute_continuum_spectrum(np.zeros_like(r), r, np.array([.1, .2]),
            **{"l_max": 0, "max_energy_step_ha": .1, **controls})


def test_seed_grid_exceeding_budget_fails_before_evaluation():
    def unexpected(energy):
        pytest.fail("An over-budget seed grid was evaluated.")
    with pytest.raises(RuntimeError, match="seed grid"):
        _refine_phase_grid(unexpected, np.linspace(.1, 1., 10),
            max_energy_step_ha=.1, phase_tol_rad=1e-4, max_nodes=5)
