"""A short continuum interval must recover before returning a neutral state."""

import numpy as np
import pytest

from otter.electronic import ks_dft as ks


def setup(monkeypatch, **overrides):
    calls = []

    def basis(potential, r, energies, *args, **kwargs):
        calls.append((float(energies[-1]), potential.copy()))
        return np.broadcast_to(np.sqrt(2 * energies[:, None]) / np.pi**2,
                               (len(energies), len(r))).copy()

    def bound(v, r, h, ls, n_states=1, **kwargs):
        return np.zeros((1, 0)), np.zeros((1, len(r), 0))

    monkeypatch.setattr(ks, 'continuum_density_scattering_basis', basis)
    monkeypatch.setattr(ks, 'solve_bound_states_sparse_numerov', bound)
    cfg = ks.KSDTFConfig(
        Z=1, temperature=.2, mu=.3, r_ws=1., rmax=4., n_points=48,
        l_list=np.array([0]), n_states=1, continuum_model='quantum',
        continuum_params=dict(e_min=1e-6, e_max=.5, n_e=128,
                              energy_mode='linear'),
        compute_external=False, mu_mode='neutral', mu_solver='brent',
        mu_bounds=(-10., 10.), mu_max_iter=100, mu_tol=1e-8,
        max_iter=1, bound_spectrum_check=False,
        exact_ws_boundary_quadrature=True, **overrides)
    return cfg, calls


def test_short_basis_recovers_at_the_same_potential(monkeypatch):
    cfg, calls = setup(monkeypatch)
    result = ks.solve_ks_dft_is(cfg)
    assert len(result['history']) == 1
    retries = result['continuum_energy_retries']
    assert retries and retries[0]['e_max_ha'] == .5
    assert retries[0]['charge_bounds_e'][1] < cfg.Z
    assert calls[1][0] == .5 + ks._CONT_E_MAX_RETRY_STEP_HA
    np.testing.assert_array_equal(calls[0][1], calls[1][1])
    assert abs(result['charge_ws'] - cfg.Z) <= cfg.mu_tol


def test_range_retry_budget_fails_without_an_scf_update(monkeypatch):
    cfg, calls = setup(monkeypatch)
    monkeypatch.setattr(ks, '_CONT_E_MAX_RETRY_MAX_TRIES', 1)
    with pytest.raises(RuntimeError, match='continuum interval'):
        ks.solve_ks_dft_is(cfg)
    assert len(calls) == 1


def test_strict_bracket_is_not_changed_by_range_recovery(monkeypatch):
    cfg, calls = setup(monkeypatch, mu_bounds_strict=True)
    with pytest.raises(ValueError, match='strict bounds'):
        ks.solve_ks_dft_is(cfg)
    assert len(calls) == 1


def test_mu_upper_bound_below_energy_ceiling_is_not_retried(monkeypatch):
    cfg, calls = setup(monkeypatch)
    cfg.mu_bounds = (-1., .25)
    with pytest.raises(RuntimeError, match='electron-count residual'):
        ks.solve_ks_dft_is(cfg)
    assert len(calls) == 1
