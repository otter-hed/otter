"""Native dispatch for the existing local and pole response controls."""

import numpy as np
import pytest

from otter.electronic import FullExternalConfig
from otter.electronic.continuum.tail import apply_tail_match, tail_parameters
from otter.electronic.continuum.tail_response import (
    ResponsePoleError, axis_poles, derivatives,
)
from otter.electronic.ks_dft import _apply_paired_full_external_b3_tail


MU, TEMPERATURE, N0 = -.05505320343629346, .03674932217565499, .0001858740329640806


def data(potential_scale=1.):
    r = np.linspace(2., 15., 2401)
    v = potential_scale*1e-5/(1+r)
    chi, second = derivatives(MU, TEMPERATURE)
    p = -chi*v+.5*second*v*v
    a, b, k = tail_parameters(MU, TEMPERATURE)
    residual = 1e-5*np.exp(-k*r)/r
    residual += np.exp(-2*b*r)*(2e-6*np.sin(2*a*r)/r**2
                               -3e-6*np.cos(2*a*r)/r**3)
    return r, v, p, residual


@pytest.mark.parametrize('model', ['five', 'response_five', 'response_linear'])
def test_density_replay_without_pole(model):
    r, v, p, remainder = data()
    if model == 'response_linear':
        p = -float(derivatives(MU, TEMPERATURE)[0])*v
    density = N0+remainder+(p if model != 'five' else 0.)
    before = density.copy()
    cut = int(np.searchsorted(r, 5.5))
    result, meta = apply_tail_match(r, density, N0, MU, TEMPERATURE, cut,
        potential=v, quantum_rmax=7., local_fit_width=.6, fit_points=20,
        blend_points=10, model=model)
    np.testing.assert_array_equal(density, before)
    np.testing.assert_array_equal(result[:cut], density[:cut])
    np.testing.assert_allclose(result[cut+10:], density[cut+10:], atol=2e-17, rtol=0)
    assert meta['response']['kind'] == (
        {'five': 'none', 'response_five': 'local_fermi_taylor',
         'response_linear': 'local_fermi_linear'}[model])


def test_absent_pole_is_preserved_for_explicit_pole_control():
    r, v, p, remainder = data()
    assert axis_poles(MU, TEMPERATURE, N0)['status'] == 'no_imaginary_axis_pole'
    with pytest.raises(ResponsePoleError):
        apply_tail_match(r, N0+p+remainder, N0, MU, TEMPERATURE,
            int(np.searchsorted(r, 5.5)), potential=v, quantum_rmax=7.,
            local_fit_width=.6, model='response_pole')


@pytest.mark.parametrize('model', ['five', 'response_five', 'response_linear'])
def test_underflowed_background_has_a_regular_zero_response_limit(model):
    r = np.linspace(2., 80., 4001)
    density = 1e-26/r
    potential = -26/r
    mu, temperature = -37.47860138949, TEMPERATURE
    assert derivatives(mu, temperature) == (0., 0.)
    cut = int(np.searchsorted(r, 29.2))
    result, meta = apply_tail_match(r, density, 0., mu, temperature, cut,
        potential=potential, quantum_rmax=37., local_fit_width=3.18,
        fit_points=20, blend_points=10, model=model)
    np.testing.assert_array_equal(result[:cut], density[:cut])
    np.testing.assert_allclose(result[cut+10:], density[cut+10:],
                               atol=2e-40, rtol=0)
    assert np.all(result >= 0)
    assert meta['rank'] == 5


def test_paired_dispatch_uses_each_physical_potential():
    r, vf, pf, residual = data()
    _, ve, pe, _ = data(-.4)
    full, ext = N0+pf+residual, N0+pe+residual
    fitted, _, fitted_ext, _ = _apply_paired_full_external_b3_tail(
        r, full, ext, n0=N0, mu_id=MU, temperature=TEMPERATURE,
        params=dict(tail_model='response_five', v_eff=vf, density_rmax=7.,
                    tail_r_cut=5.5, tail_local_fit_width=.6, tail_fit_points=20,
                    tail_blend_points=10), external_potential=ve,
        source_electron_target_full=1., source_electron_target_ext=0.,
        source_charge_target_full=1., source_charge_target_ext=0.,
        charge_constrained=False)
    keep = r >= 6.5
    np.testing.assert_allclose(fitted[keep], full[keep], atol=2e-17, rtol=0)
    np.testing.assert_allclose(fitted_ext[keep], ext[keep], atol=2e-17, rtol=0)


@pytest.mark.parametrize(
    'model', ['five', 'response_five', 'response_linear', 'response_pole'])
def test_native_configuration_accepts_explicit_controls(model):
    cfg = FullExternalConfig('Fe', 1., 1., b3_tail_model=model)
    assert cfg.b3_tail_model == model
    assert cfg.initial_potential == 'tf'
    assert cfg.scf_dn_tol == cfg.scf_dv_tol == 1e-6


@pytest.mark.parametrize("model, expected", [("five_column", "response_linear"),
                                             ("three_column", "full"), ("starrett", "full")])
def test_public_matching_choices_select_density_and_keep_mixer(model, expected):
    from otter.electronic.full_external import _build_continuum_params
    from otter.electronic.scf_response import tail_mixing_target

    r, potential, _, residual = data()
    cut = int(np.searchsorted(r, 5.5))
    density = N0 + residual
    kwargs = dict(potential=potential, quantum_rmax=7., local_fit_width=.6,
                  fit_points=20, blend_points=10)
    reference, _ = apply_tail_match(r, density, N0, MU, TEMPERATURE, cut,
                                    model=expected, **kwargs)
    cfg = FullExternalConfig("C", 1., 1., b3_tail_model=model)
    for external in (False, True):
        params = _build_continuum_params(cfg, l_max=3, r_ws=1., rmax=15.,
                                         adaptive_mode="simpson", b3_stage_mode="in_scf",
                                         e_max_mode="fixed", for_external=external)
        selected, meta = apply_tail_match(r, density, N0, MU, TEMPERATURE, cut,
                                          model=params["tail_model"], **kwargs)
        np.testing.assert_array_equal(selected, reference)
        assert meta["model_selected"] == expected
        mapped = 2 * potential
        mix_args = (r, potential, mapped, MU, TEMPERATURE)
        target = tail_mixing_target(*mix_args, params)
        reference_target = tail_mixing_target(
            *mix_args, dict(params, tail_model="response_linear"))
        np.testing.assert_array_equal(target, reference_target)
        assert np.any(target != mapped)
        for overrides in ({"tail_response_precondition": False},
                          {"tail_mode": "post"}, {"tail_model": "full"}):
            assert tail_mixing_target(*mix_args, {**params, **overrides}) is mapped


def test_external_matching_override_is_independent():
    from otter.electronic.full_external import _build_continuum_params

    cfg = FullExternalConfig("C", 1., 1., b3_tail_model="starrett",
                             ext_b3_tail_model="five_column", scf_tail_response=False)
    args = dict(l_max=3, r_ws=1., rmax=15., adaptive_mode="simpson",
                b3_stage_mode="in_scf", e_max_mode="fixed")
    full = _build_continuum_params(cfg, **args)
    ext = _build_continuum_params(cfg, **args, for_external=True)
    assert full["tail_model"] == "three_column"
    assert ext["tail_model"] == "response_linear"
    assert not full["tail_response_precondition"] and not ext["tail_response_precondition"]


@pytest.mark.parametrize('xc', ['none', 'lda_pw'])
@pytest.mark.parametrize('field', ['b3_tail_model', 'ext_b3_tail_model'])
def test_pole_response_rejects_a_different_xc_kernel(xc, field):
    with pytest.raises(ValueError, match='requires Dirac'):
        FullExternalConfig('Fe', 1., 1., xc_model=xc, **{field: 'response_pole'})


@pytest.mark.parametrize('initial_model', [None, 'full'])
@pytest.mark.parametrize('mode', ['in_scf', 'post'])
def test_coarse_tail_selection_preserves_main_equations(monkeypatch, initial_model, mode):
    """Intercept both real stage handoffs without performing a KS solve."""
    from otter.electronic import full_external as fe

    calls, post_models = [], []

    class Checked(Exception):
        pass

    def solve(config):
        calls.append(config)
        if len(calls) == 2:
            raise Checked
        return dict(mu=.1, v_full=np.zeros(config.n_points),
                    history=[], converged=False)

    def post(result, config, **kwargs):
        post_models.append(config.b3_tail_model)
        return result

    monkeypatch.setattr(fe, 'solve_ks_dft_is', solve)
    monkeypatch.setattr(fe, '_apply_b3_post_to_full_result', post)
    cfg = FullExternalConfig('Fe', 1., 1., b3_tail_model='response_linear',
        b3_tail_stage1_model=initial_model, b3_tail_stage1_mode=mode, scf_mix=.3)
    with pytest.raises(Checked):
        fe.solve_full_then_external(cfg)
    expected = initial_model or 'response_linear'
    assert calls[0].continuum_params['tail_model'] == expected
    assert post_models == [expected]
    assert calls[1].continuum_params['tail_model'] == 'response_linear'
    assert cfg.b3_tail_model == 'response_linear'
    assert cfg.initial_potential == 'tf'
    assert cfg.stage1_max_iter == calls[0].max_iter == 5
    assert calls[0].mix == calls[1].mix == .3
    assert cfg.scf_dn_tol == cfg.scf_dv_tol == 1e-6
    assert cfg.ext_scf_dn_tol == cfg.ext_scf_dv_tol == 1e-6


def test_invalid_coarse_tail_and_inconsistent_pole_xc_rejected():
    with pytest.raises(ValueError, match='b3_tail_stage1_model'):
        FullExternalConfig('Fe', 1., 1., b3_tail_stage1_model='unknown')
    with pytest.raises(ValueError, match='requires Dirac'):
        FullExternalConfig('Fe', 1., 1., b3_tail_stage1_model='response_pole',
                           xc_model='none')
