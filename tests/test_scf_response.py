"""The preconditioner inverts the native discrete Hartree response."""

import numpy as np
import pytest

from otter.electronic.potential import spherical_hartree_potential
from otter.electronic.scf_response import screened_residual, tail_mixing_target


@pytest.mark.parametrize('tail_only', [False, True])
@pytest.mark.parametrize('scale', [.001, 1., 100.])
def test_banded_inverse_matches_independent_dense_hartree(tail_only, scale):
    r = np.linspace(.01, np.sqrt(15), 71)**2
    chi = scale * np.exp(-r/40)
    if tail_only:
        chi[r < 5] = 0
    residual = np.sin(r/2) + .4
    identity = np.eye(r.size)
    dense = identity + np.column_stack([
        spherical_hartree_potential(r, chi*column) for column in identity])
    actual = screened_residual(r, residual, chi)
    np.testing.assert_allclose(actual, np.linalg.solve(dense, residual),
                               rtol=2e-10, atol=2e-12)
    rebuilt = actual + spherical_hartree_potential(r, chi*actual)
    np.testing.assert_allclose(rebuilt, residual, rtol=2e-10, atol=2e-10)


def test_zero_response_and_zero_residual_preserve_the_fixed_point():
    r = np.linspace(.01, 15, 101)
    value = np.cos(r)
    np.testing.assert_array_equal(screened_residual(r, value, r*0), value)
    np.testing.assert_array_equal(screened_residual(r, r*0, r*0+1), r*0)


def test_disabled_and_original_tail_keep_the_same_target_object():
    r = np.linspace(.01, 15, 101)
    previous, mapped = r*0, np.cos(r)
    for params in ({}, dict(tail_response_precondition=True, tail_model='full'),
                   dict(tail_response_precondition=True,
                        tail_model='response_linear', tail_mode='off')):
        assert tail_mixing_target(r, previous, mapped, .2, .1, params) is mapped
    original = mapped.copy()
    result = tail_mixing_target(r, previous, mapped, .2, .1, dict(
        tail_response_precondition=True, tail_model='response_linear',
        tail_mode='in_scf', tail_r_cut=5))
    assert not np.allclose(result, mapped)
    np.testing.assert_array_equal(mapped, original)


def test_negative_susceptibility_is_rejected():
    r = np.linspace(.1, 15, 101)
    with pytest.raises(ValueError, match='nonnegative chi'):
        screened_residual(r, r*0, r*0-1)


def test_native_defaults_keep_the_qualified_initialization_and_stopping_rules():
    from otter.electronic.full_external import FullExternalConfig

    cfg = FullExternalConfig("Fe", 1., 1.)
    assert cfg.b3_tail_model == "response_linear"
    assert cfg.b3_tail_stage1_model == "full"
    assert cfg.scf_tail_response is True
    assert cfg.initial_potential == "tf"
    assert cfg.scf_mix == .3
    assert (cfg.cont_rmax_mult, cfg.b3_r_cut_mult, cfg.b3_r_fit_max_mult) == (7., 5.5, 6.5)
    assert cfg.b3_tail_local_fit_width_mult == .6
    assert cfg.scf_dn_tol == cfg.scf_dv_tol == 1e-6
    assert cfg.ext_scf_dn_tol == cfg.ext_scf_dv_tol == 1e-6
