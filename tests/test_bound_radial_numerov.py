"""Radial Numerov checks independent of plasma model and SCF convergence."""

import numpy as np
import pytest
from scipy.integrate import simpson

from benchmarks.runners.check_bound_numerov import _moments, check_orbital
from otter.electronic.solvers import bound


@pytest.mark.parametrize("inner", [1e-10, 0.1])
def test_matrix_residual_matches_scalar_recurrence_including_boundaries(inner):
    x = np.linspace(np.sqrt(inner), 2.0, 51)
    dx = x[1] - x[0]
    charge = 4.0
    potential = -charge / x**2 + 0.3 * x**2
    ell = 1
    energy = -0.75
    h, mass, ratios = bound._numerov_matrices(potential, x, dx, ell, charge)
    np.testing.assert_array_equal(mass.toarray(), mass.T.toarray())
    np.linalg.cholesky(mass.toarray())

    first = len(ratios)
    u = np.sin(x)
    u[:first] = ratios * u[first]
    u[-1] = 0.0
    z = (4 * x**2 * u)[first:-1]
    # The complete transformed source at each of the three radial samples.
    source = (
        4 * x**2 * (potential - energy) + (3 / 8 + 2 * ell * (ell + 1)) / x**2
    ) * u
    expected = -0.5 * np.diff(u, n=2) / dx**2
    expected += (source[:-2] + 10 * source[1:-1] + source[2:]) / 12
    np.testing.assert_allclose(
        h @ z - energy * (mass @ z), expected[first - 1:], atol=2e-12, rtol=2e-12
    )


def coulomb(charge, points, inner=1e-5):
    x = np.linspace(np.sqrt(inner), np.sqrt(44.8516), points)
    r = x**2
    dx = x[1] - x[0]
    energies, y = bound.solve_bound_states_sparse_numerov(
        -charge / r, r, dx, np.arange(3), n_states=3, nuclear_charge=charge
    )
    return r, dx, energies, y


@pytest.mark.parametrize("charge", [4.0, 13.0])
def test_hydrogenic_levels_orthogonality_and_kinetic_energy(charge):
    r, dx, energy, y = coulomb(charge, 4096)
    for ell, states in enumerate(y):
        n = ell + np.arange(1, 4)
        exact = -0.5 * (charge / n)**2
        np.testing.assert_allclose(energy[ell], exact, rtol=0, atol=2e-5)
        weights = 2 * r**1.5 * dx
        overlap = states.T @ (weights[:, None] * states)
        np.testing.assert_allclose(overlap, np.eye(3), atol=2e-7, rtol=0)
        np.testing.assert_array_equal(states[-1], 0.0)
        # Coulomb virial theorem, with P^2 = r y^2 and K = <E - V>.
        kinetic = simpson(
            (energy[ell] * r[:, None] + charge) * states**2, x=r, axis=0
        )
        np.testing.assert_allclose(kinetic, -exact, atol=5e-5, rtol=0)


def test_refinement_at_fixed_inner_radius_and_near_zero_start():
    errors = []
    # The inner coordinate crosses two mesh steps between 4234 and 4235.
    for points in (2048, 4096, 4234, 4235, 8192):
        _, _, energy, _ = coulomb(13.0, points)
        errors.append(abs(energy[0, 0] + 84.5))
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 2e-6
    _, _, energy, _ = coulomb(13.0, 4096, inner=1e-10)
    assert abs(energy[0, 0] + 84.5) < 2e-5


def test_regular_oscillator_without_nuclear_pole():
    x = np.linspace(1e-4, np.sqrt(12.0), 1024)
    r = x**2
    angular = np.arange(3)
    energy, _ = bound.solve_bound_states_sparse_numerov(
        0.5 * r**2 - 10, r, x[1] - x[0], angular, n_states=3
    )
    exact = 2 * np.arange(3) + angular[:, None] + 1.5 - 10
    np.testing.assert_allclose(energy, exact, atol=2e-7, rtol=0)


def test_coarse_shift_preserves_coulomb_pole_and_constant_offset():
    x = np.linspace(0.001, np.sqrt(15.0), 1024)
    r = x**2
    shifts = [
        bound._coarse_sigma_guess(
            -4 / r + offset, r, x[1] - x[0], 0, nuclear_charge=4.0
        )
        for offset in (0.0, 2.0)
    ]
    assert abs(shifts[0] + 8.0) < 2e-3
    assert shifts[1] - shifts[0] == pytest.approx(2.0, abs=1e-9)


def test_kinetic_identity_includes_both_finite_endpoints():
    # Hydrogen 1s on a truncated interval has r R' = -P at both ends.
    r = np.linspace(0.1, 0.8, 1025)
    p = 2 * r * np.exp(-r)
    result = _moments(r, -1 / r, 0, -0.5, p, 2 * (1 - r) * np.exp(-r))
    expected = (p[-1]**2 - p[0]**2) / (2 * result["norm"])
    assert result["spectral"] - result["gradient"] == pytest.approx(expected, abs=1e-12)
    assert abs(result["residual"]) < 1e-12


def test_collocation_resolves_the_hydrogenic_2s_node():
    r, _, energy, y = coulomb(4.0, 4096)
    trial, _, fine = check_orbital(
        r, -4 / r, 4, 0, 1, energy[0, 1], y[0, :, 1] / np.sqrt(r)
    )
    assert trial["nodes"] == fine["nodes"] == 1
    assert abs(fine["energy"] + 2.0) < 1e-8
    assert abs(fine["gradient"] - 2.0) < 1e-8


@pytest.mark.parametrize("count", [3, 5])
def test_returned_levels_satisfy_the_raw_generalized_equation(monkeypatch, count):
    solve = bound._eigs_shift_invert
    pairs = []

    def capture(h, mass, **options):
        values, z = solve(h, mass, **options)
        pairs.append((h, mass, values, z))
        return values, z

    monkeypatch.setattr(bound, "_eigs_shift_invert", capture)
    x = np.linspace(np.sqrt(1e-5), np.sqrt(44.8516), 4096)
    energies, _ = bound.solve_bound_states_sparse_numerov(
        -13 / x**2, x**2, x[1] - x[0], np.arange(3), count, nuclear_charge=13
    )
    assert len(pairs) == 3
    for returned, (h, mass, values, z) in zip(energies, pairs):
        # ARPACK also computes two guard pairs that never reach the density.
        keep = np.argsort(values)[:count]
        values, z = values[keep], z[:, keep]
        np.testing.assert_array_equal(values, returned)
        # Scale the residual before dividing out W or fitting the density core.
        residual = np.abs(h @ z - (mass @ z) * values).max(axis=0)
        scale = (abs(h) @ abs(z) + (mass @ abs(z)) * abs(values)).max(axis=0)
        assert np.all(residual / scale < 1e-10)
