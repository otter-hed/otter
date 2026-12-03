"""Short Frobenius starts, isolated from the ordinary Numerov recurrence."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn

from otter.electronic.continuum import scattering as sc
from otter.electronic.continuum.origin import prepare_origin, wave_series
from otter.numerics.grids import create_sqrt_grid


@pytest.mark.parametrize("energy", [1e-6, .1, 100.])
@pytest.mark.parametrize("ell", [0, 1, 2, 8, 64, 256])
def test_series_free_regular_solution(energy, ell):
    r = np.linspace(1e-12, 1e-3, 16)
    coeff = np.zeros(8)
    actual = wave_series(r, energy, ell, r[-1], coeff)
    assert np.all(np.isfinite(actual)) and actual[-1] > 0
    if ell <= 8:
        k = np.sqrt(2*energy)
        exact = r*spherical_jn(ell, k*r)
        np.testing.assert_allclose(actual/actual[-1], exact/exact[-1],
                                   rtol=3e-14, atol=1e-14)


@pytest.mark.parametrize("charge", [0., 1., 6., 26.])
def test_series_independent_radial_equation(charge):
    # Analytic local potential V=-Z/r+0.7+0.2r; compare an independent IVP.
    r = np.linspace(1e-8, .002, 16)
    scale = r[-1]
    coeff = np.array([-charge*scale, .7*scale**2, .2*scale**3])
    for ell in (0, 1, 3):
        energy = .4
        u = wave_series(r, energy, ell, scale, coeff)
        h = 1e-11
        near = wave_series(np.array([r[0]-h, r[0]+h]), energy, ell, scale, coeff)
        du = (near[1]-near[0])/(2*h)
        def equation(x, y):
            return [y[1], (ell*(ell+1)/x**2+2*(-charge/x+.7+.2*x-energy))*y[0]]
        reference = solve_ivp(equation, (r[0], r[-1]), (u[0], du),
                              method="DOP853", rtol=2e-12, atol=1e-28,
                              t_eval=r).y[0]
        np.testing.assert_allclose(u/u[-1], reference/reference[-1],
                                   rtol=2e-9, atol=1e-11)


@pytest.mark.parametrize("charge", [0., 6., 26.])
def test_ordinary_scalar_batch_and_suffix(charge):
    grid = create_sqrt_grid(rmax=12., N=4096)
    r = grid.r.copy();r[0] = max(r[0], 1e-14)
    potential = -charge*np.exp(-r)/r
    before = potential.copy()
    geometry = sc._prepare_numerov_geometry(r, potential, 16, charge)
    energy = 1.
    channels = np.array([0, 1, 2, 8, 20], dtype=np.int64)
    seeds = sc.origin_seeds(r, energy, 20, geometry['origin'])[channels]
    args = (r, geometry['r_quarter'], geometry['inv_r'],
            geometry['r8']*energy+geometry['v_term'])
    step = np.sqrt(r[1])-np.sqrt(r[0])
    batch = sc._numerov_propagate_sqrt_wbase_batch_numba(
        *args, channels, step, origin_values=seeds)
    suffix = sc._numerov_propagate_sqrt_wbase_suffix_numba(
        *args, channels, step, origin_values=seeds)
    for j, ell in enumerate(channels):
        scalar = sc._numerov_propagate_sqrt_wbase_numba(
            *args, ell, step, origin_values=seeds[j])
        assert np.max(np.abs(batch[j]-scalar))/np.max(np.abs(scalar)) < 1e-11
        np.testing.assert_array_equal(suffix[j], scalar)
    np.testing.assert_array_equal(potential, before)


def test_public_basis_serial_cache_parallel():
    grid = create_sqrt_grid(rmax=12., N=4096)
    r = grid.r; potential = -np.exp(-r)/np.maximum(r, 1e-14)
    options = dict(e_grid=np.array([.2, .8]), l_max=12, free_completion=True,
                   origin_points=16, nuclear_charge=1., match_v_tol=None)
    cache = {}
    serial = sc.continuum_density_scattering_basis(potential, r, energy_cache=cache, **options)
    reused = sc.continuum_density_scattering_basis(potential, r, energy_cache=cache, **options)
    parallel = sc.continuum_density_scattering_basis(potential, r, n_jobs=2, **options)
    np.testing.assert_array_equal(reused, serial)
    np.testing.assert_array_equal(parallel, serial)
    with pytest.raises(ValueError, match='origin controls'):
        sc.continuum_density_scattering_basis(potential, r, energy_cache=cache,
                                              **dict(options, origin_points=0))
    with pytest.raises(ValueError, match='origin controls'):
        sc.continuum_density_scattering_basis(potential, r, energy_cache=cache,
                                              **dict(options, nuclear_charge=0.))


@pytest.mark.parametrize("points", [-1, 1, 8, 32, True, '16'])
def test_invalid_origin_controls(points):
    r = np.linspace(1e-10, .1, 100)
    with pytest.raises(ValueError, match='origin_points'):
        prepare_origin(r, np.zeros_like(r), points, 0.)


@pytest.mark.parametrize("points", [0, 16])
def test_config_branches_basis_discovery_and_restart(points):
    from otter.electronic import full_external as fe
    from otter.electronic import ks_dft as ks

    cfg = fe.FullExternalConfig('C', 20., 10., cont_origin_points=points)
    params = fe._build_continuum_params(
        cfg, l_max=50, r_ws=1., rmax=15., adaptive_mode='simpson',
        b3_stage_mode='in_scf', e_max_mode='fixed')
    full, external = ks._split_continuum_params_for_full_ext(params)
    assert full['nuclear_charge'] == 6. and external['nuclear_charge'] == 0.
    for branch in (full, external):
        controls = ks._adaptive_reuse_spectral_controls(branch)
        assert controls['origin_points'] == points
        assert controls['nuclear_charge'] == branch['nuclear_charge']
    candidate = {key: np.ones(2) for key in (
        'r', 'r_ws', 'mu', 'n0', 'g_ii', 'n_full', 'n_ion', 'v_full')}
    candidate.update(converged=True, scf_convergence_steps=3,
        meta={'cont_origin_points': 16 if points == 0 else 0,
              'cont_free_completion': True,
              'ws_charge_quadrature': 'exact_boundary_cubic'})
    restart = fe.FullExternalConfig('C', 20., 10., cont_origin_points=points,
                                   full_result_init=candidate)
    with pytest.raises(ValueError, match='different cont_origin_points'):
        fe.solve_full_then_external(restart)


def test_compiled_prefixes_preserve_the_existing_series():
    r = create_sqrt_grid(rmax=12., N=4096).r
    potential = -6*np.exp(-r)/r
    prepared = prepare_origin(r, potential, 16, 6.)
    expected = np.array([wave_series(r[:16], .7, ell, *prepared)
                         for ell in range(40)])
    np.testing.assert_array_equal(sc.origin_seeds(r, .7, 39, prepared), expected)


@pytest.mark.parametrize('mode', ['basis', 'linear', 'adaptive'])
def test_invalid_origin_fails_before_starting_workers(mode, monkeypatch):
    grid = create_sqrt_grid(rmax=12., N=4096)
    def no_pool(*args, **kwargs):
        pytest.fail('Invalid origin inputs must not start a worker pool.')
    monkeypatch.setattr(sc.mp, 'get_context', no_pool)
    options = dict(v_eff=np.zeros_like(grid.r), r=grid.r, l_max=12,
                   origin_points=16, n_jobs=2)
    with pytest.raises(ValueError, match='nuclear_charge'):
        if mode == 'basis':
            sc.continuum_density_scattering_basis(e_grid=np.array([.2, .8]), **options)
        elif mode == 'linear':
            sc.continuum_density_scattering(mu=.1, temperature=.3,
                                            e_grid=np.array([.2, .8]), **options)
        else:
            sc.continuum_density_scattering_adaptive(mu=.1, temperature=.3,
                                                     e_min=.2, e_max=.8, **options)
