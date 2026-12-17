"""Finite-domain bound-capacity growth and its workflow contract."""
import numpy as np
import pytest

from otter.electronic import full_external as fe, ks_dft as ks
from otter.electronic.solvers.bound import complete_bound_basis
from otter.electronic.solvers.bound import solve_bound_states_sparse_numerov
from otter.numerics.grids import create_sqrt_grid


def spectrum(counts, calls):
    def solve(v, r, dx, angular, n_states, **options):
        calls.append((angular.copy(), n_states.copy()))
        values = np.full((len(angular), max(n_states)), np.inf)
        waves = np.zeros((len(angular), len(r), max(n_states)))
        for i, (ell, capacity) in enumerate(zip(angular, n_states)):
            n = min(counts.get(int(ell), 0), int(capacity))
            values[i, :n] = -np.arange(n, 0, -1.)
            waves[i, :, :n] = 1.
        return values, waves
    return solve


def test_growth_recovers_missing_radial_and_angular_levels_without_changing_inputs():
    angular, caps = np.array([0, 1]), np.array([2, 1])
    calls = []
    values, waves, actual_l, actual_caps, changes = complete_bound_basis(
        spectrum({0: 4, 1: 3, 2: 2}, calls), np.zeros(20), np.arange(1., 21.),
        .1, angular, caps, max_states=10, max_l=4)
    np.testing.assert_array_equal(angular, [0, 1])
    np.testing.assert_array_equal(caps, [2, 1])
    np.testing.assert_array_equal(actual_l, [0, 1, 2, 3])
    assert [sum(row < 0) for row in values] == [4, 3, 2, 0]
    assert all(values[i, cap-1] >= 0 for i, cap in enumerate(actual_caps))
    assert changes and waves.shape[:2] == (4, 20)


def test_sufficient_basis_is_returned_without_redundant_search():
    calls = []
    actual = complete_bound_basis(spectrum({0: 1}, calls), np.zeros(20),
        np.arange(1., 21.), .1, [0, 1], [2, 1])
    assert len(calls) == 1 and actual[-1] == []


@pytest.mark.parametrize('limits,message', [
    ({'max_states': 2, 'max_l': 8}, 'bound_auto_max_states'),
    ({'max_states': 8, 'max_l': 1}, 'bound_auto_l_max'),
])
def test_limits_fail_instead_of_returning_missing_levels(limits, message):
    with pytest.raises(RuntimeError, match=message):
        complete_bound_basis(spectrum({0: 3, 1: 2, 2: 1}, []), np.zeros(20),
            np.arange(1., 21.), .1, [0, 1], [2, 1], **limits)


@pytest.mark.parametrize('setting', [
    {'bound_auto_max_states': 0}, {'bound_auto_max_states': 2.5},
    {'bound_auto_l_max': -1}, {'bound_auto_l_max': True}, {'bound_auto_expand': 'yes'},
])
def test_invalid_public_controls(setting):
    with pytest.raises(ValueError, match='bound_auto'):
        fe.FullExternalConfig('Fe', 100., 1., **setting)


def test_low_level_capacity_and_reporting_use_the_expanded_basis(monkeypatch):
    calls = []
    monkeypatch.setattr(ks, 'solve_bound_states_sparse_numerov', spectrum({0: 3, 1: 2}, calls))
    cfg = ks.KSDTFConfig(Z=6, temperature=1., mu=0., r_ws=1., l_list=[0,1],
                         n_states_by_l=np.array([2,1]), bound_auto_expand=True)
    values, waves = ks._solve_configured_bound_states(cfg, np.zeros(20), np.arange(1.,21.), .1)
    info = ks._bound_search_result(cfg)
    assert info['bound_auto_search']['capacity_checked']
    assert info['bound_basis_l_list'].tolist() == [0,1,2]
    assert values.shape[0] == len(cfg.l_list)


def test_direct_ks_default_keeps_explicit_capacity(monkeypatch):
    calls=[]
    monkeypatch.setattr(ks, 'solve_bound_states_sparse_numerov', spectrum({0:4},calls))
    cfg=ks.KSDTFConfig(Z=1,temperature=1.,mu=0.,r_ws=1.,l_list=[0],n_states_by_l=[2])
    values,_=ks._solve_configured_bound_states(cfg,np.zeros(20),np.arange(1.,21.),.1)
    assert len(calls)==1 and values.shape==(1,2)


def test_coulomb_growth_matches_larger_explicit_basis_and_analytic_inner_levels():
    # In a finite sphere the shallow spectrum differs from infinite-domain
    # hydrogen. Only well-localized n=1,2 levels use the analytic -1/(2*n*n).
    grid = create_sqrt_grid(rmax=40., N=4096, rmin=1e-8)
    args = (-1./grid.r, grid.r, float(np.sqrt(grid.r[1])-np.sqrt(grid.r[0])))
    values, _, angular, caps, changes = complete_bound_basis(
        solve_bound_states_sparse_numerov, *args, [0], [1], nuclear_charge=1.)
    reference, _ = solve_bound_states_sparse_numerov(
        *args, np.arange(10), n_states=10, nuclear_charge=1.)
    assert changes and angular[-1] > 1
    np.testing.assert_allclose(values[np.isfinite(values)],
                               reference[np.isfinite(reference)], atol=2e-9, rtol=0)
    np.testing.assert_allclose(values[0, :2], [-.5, -.125], atol=3e-5, rtol=0)
    np.testing.assert_allclose(values[1, 0], -.125, atol=3e-5, rtol=0)
    assert all(values[i, cap-1] >= 0 for i, cap in enumerate(caps))


@pytest.mark.parametrize('options,enabled', [
    ({}, True), ({'bound_auto_expand': False}, False),
    ({'bound_basis_mode': 'manual'}, False), ({'l_list': [0, 1]}, False),
    ({'n_states': 9}, False),
])
def test_high_level_auto_policy_and_manual_compatibility(options, enabled):
    cfg = fe.FullExternalConfig('Fe', 100., 1., **options)
    low = fe._build_ks_config(
        cfg, z_nuc=26, temperature_ha=3.67, n_i=.01, r_ws=3., rmax=45.,
        mu_guess=-10., mu_bounds=(-100., 100.), max_iter=10,
        cont_params={}, compute_external=False)
    assert low.bound_auto_expand is enabled
    np.testing.assert_array_equal(low.l_list, cfg.resolved_l_list())
    np.testing.assert_array_equal(low.n_states_by_l, cfg.resolved_n_states_by_l())


def test_real_fixed_mu_scf_expands_before_density_and_preserves_input_config():
    cfg = ks.KSDTFConfig(
        Z=1, temperature=1., mu=0., r_ws=2., rmax=12., rmax_mult=None,
        n_points=256, l_list=np.array([0]), n_states_by_l=np.array([1]),
        bound_auto_expand=True, max_iter=1, mu_mode='fixed',
        continuum_model='ideal', compute_external=False,
        bound_spectrum_check=False,
    )
    result = ks.solve_ks_dft_is(cfg)
    np.testing.assert_array_equal(cfg.l_list, [0])
    np.testing.assert_array_equal(cfg.n_states_by_l, [1])
    assert cfg._bound_expansions == []
    actual_l = result['bound_basis_l_list']
    actual_caps = result['bound_basis_n_states_by_l']
    assert result['bound_auto_search']['expansions']
    assert result['_bound_eigvals'].shape == (len(actual_l), max(actual_caps))
    assert not fe._bound_basis_saturation(
        result['_bound_eigvals'], actual_l, actual_caps)['saturated']
    # The completed spectrum is the one used to build the returned density.
    np.testing.assert_allclose(result['n_bound'], ks._bound_density(
        result['r_bound'], result['_bound_eigvals'], result['_bound_eigvecs'],
        actual_l, cfg.mu, cfg.temperature, energy_cut=result['_bound_energy_cut']))


def test_growth_stops_at_the_actual_sparse_dimension():
    # 12 samples leave eight unknowns and at most six ARPACK pairs.
    grid = create_sqrt_grid(2., 12, rmin=1e-5)
    with pytest.raises(RuntimeError, match="exhausted"):
        complete_bound_basis(
            solve_bound_states_sparse_numerov, np.full(12, -1e5),
            grid.r, grid.dxi, [0], [5],
        )
