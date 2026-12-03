"""A chemical-potential position test cannot certify electron neutrality."""

from dataclasses import replace

import numpy as np
import pytest

from otter.electronic import ks_dft as ks
from otter.electronic import full_external as fe


def config(**values):
    defaults = dict(Z=1, temperature=.5, mu=.2, r_ws=1., rmax=4.,
                    n_points=48, l_list=np.array([0]), n_states=1,
                    continuum_model="ideal", compute_external=False,
                    mu_mode="neutral", mu_bounds=(-10., 10.),
                    mu_max_iter=100, max_iter=1, bound_spectrum_check=False,
                    exact_ws_boundary_quadrature=True)
    return ks.KSDTFConfig(**(defaults | values))


def test_brent_polishes_position_convergence_that_fails_charge():
    cfg = config(mu_tol=1e-9, mu_xtol=1e-3)
    center = .123456789
    calls = []

    def charge(mu):
        calls.append(mu)
        return 1e6*np.expm1(mu-center)

    root, diagnostics = ks._neutral_mu_brent(charge, -1., 1., cfg)
    assert abs(charge(root)) <= cfg.mu_tol
    assert diagnostics["charge_refinement"]
    assert diagnostics["xtol_requested_ha"] == 1e-3
    assert diagnostics["xtol_used_ha"] < cfg.mu_xtol
    assert len(calls[:-1]) == len(set(calls[:-1]))


def test_discontinuous_charge_cannot_pass_a_position_only_root():
    cfg = config(mu_tol=1e-8)
    with pytest.raises(RuntimeError, match="electron-count residual"):
        ks._neutral_mu_brent(lambda mu: -1. if mu < .123 else 1., -1., 1., cfg)


@pytest.mark.parametrize("method", ["brent", "bracket", "secant"])
def test_inner_root_enforces_the_same_charge_tolerance(method):
    cfg = config(mu_solver=method, mu_tol=1e-8, mu_xtol=1e-3)
    result = ks.solve_ks_dft_is(cfg)
    residual = ks._electron_count(result["r"], result["n_full"], cfg.r_ws)-cfg.Z
    assert abs(residual) <= cfg.mu_tol
    diagnostics = result["mu_root_diagnostics"]
    assert diagnostics["charge_residual_e"] == pytest.approx(residual, abs=1e-14)
    assert diagnostics["charge_tolerance_e"] == cfg.mu_tol


def test_inner_bisection_exhaustion_cannot_return_a_non_neutral_state():
    with pytest.raises(RuntimeError, match="neutrality unresolved"):
        ks.solve_ks_dft_is(config(mu_solver="bracket", mu_max_iter=1, mu_tol=1e-8))


@pytest.mark.parametrize("method", ["bracket", "secant"])
def test_outer_iteration_exhaustion_checks_the_returned_state(monkeypatch, method):
    def fixed_mu(cfg, mu, **kwargs):
        return dict(charge_ws=cfg.Z+mu*mu-.37,
                    v_full=np.zeros(1), v_ext=np.zeros(1))

    monkeypatch.setattr(ks, "_scf_fixed_mu", fixed_mu)
    cfg = config(mu_strategy="outer", mu_solver=method, mu_bounds=(0., 1.),
                 mu_bracket_step=.1, mu_max_iter=1, mu_tol=1e-10)
    with pytest.raises(RuntimeError, match="neutrality unresolved"):
        ks.solve_ks_dft_is(cfg)


def test_outer_brent_uses_separate_position_tolerance_and_checks_charge(monkeypatch):
    import scipy.optimize

    requested = []

    def root(function, left, right, **options):
        requested.append(options["xtol"])
        function(0.)
        return 0.

    def fixed_mu(cfg, mu, **kwargs):
        return dict(charge_ws=cfg.Z+mu, v_full=np.zeros(1), v_ext=np.zeros(1))

    monkeypatch.setattr(ks, "_scf_fixed_mu", fixed_mu)
    monkeypatch.setattr(scipy.optimize, "brentq", root)
    cfg = config(mu_strategy="outer", mu_xtol=2e-7, mu_tol=1e-9)
    result = ks.solve_ks_dft_is(cfg)
    assert requested == [cfg.mu_xtol]
    assert result["mu_root_diagnostics"]["charge_residual_e"] == 0.


@pytest.mark.parametrize("field", ["mu_tol", "mu_xtol"])
@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf])
def test_invalid_mu_tolerances_fail_before_scf(monkeypatch, field, value):
    def unexpected(*args, **kwargs):
        pytest.fail("SCF must not start with invalid root tolerances")

    monkeypatch.setattr(ks, "_scf_neutral_inner", unexpected)
    with pytest.raises(ValueError, match=field):
        ks.solve_ks_dft_is(replace(config(), **{field: value}))


def test_high_level_keeps_position_accuracy_and_separates_charge_budget():
    cfg = fe.FullExternalConfig(element="C", temperature_ev=10., rho_g_cc=1.)
    low = fe._build_ks_config(
        cfg, z_nuc=6, temperature_ha=.5, n_i=.01, r_ws=1., rmax=15.,
        mu_guess=0., mu_bounds=(-10., 10.), max_iter=1, cont_params={},
        compute_external=False)
    assert low.mu_xtol == cfg.mu_xtol == 1e-10
    assert low.mu_tol == cfg.mu_charge_tol == 1e-8


@pytest.mark.parametrize("field", ["mu_charge_tol", "mu_xtol"])
@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf])
def test_high_level_rejects_invalid_mu_controls(field, value):
    with pytest.raises(ValueError, match=field):
        fe.FullExternalConfig(element="C", temperature_ev=10., rho_g_cc=1.,
                              **{field: value})


@pytest.mark.parametrize("value", [0, -1, 1.5, True, np.nan, np.inf])
def test_invalid_root_iteration_budget_fails_before_scf(monkeypatch, value):
    def unexpected(*args, **kwargs):
        pytest.fail("SCF must not start with an invalid root iteration budget")

    monkeypatch.setattr(ks, "_scf_neutral_inner", unexpected)
    with pytest.raises(ValueError, match="mu_max_iter"):
        ks.solve_ks_dft_is(config(mu_max_iter=value))


@pytest.mark.parametrize("method", ["brent", "bracket", "secant"])
def test_outer_root_checks_the_selected_neutrality_equation(monkeypatch, method):
    def fixed_mu(cfg, mu, **kwargs):
        return dict(
            charge_ws=cfg.Z + 5.,
            charge_neutral=cfg.Z + mu - .37,
            neutrality_mode="pa",
            v_full=np.zeros(1),
            v_ext=np.zeros(1),
        )

    monkeypatch.setattr(ks, "_scf_fixed_mu", fixed_mu)
    cfg = config(mu_strategy="outer", mu_solver=method, mu_bounds=(0., 1.),
                 mu=.2, mu_bracket_step=.1, mu_tol=1e-8)
    result = ks.solve_ks_dft_is(cfg)
    assert abs(result["charge_neutral"] - cfg.Z) <= cfg.mu_tol
    assert result["charge_ws"] - cfg.Z == 5.


def test_inner_unbracketed_scan_rejects_its_non_neutral_best_point(monkeypatch):
    monkeypatch.setattr(ks, "_electron_count", lambda *args, **kwargs: .5)
    with pytest.raises(RuntimeError, match="neutrality unresolved"):
        ks.solve_ks_dft_is(config())


def test_fixed_mu_does_not_enforce_a_neutrality_root(monkeypatch):
    expected = {"charge_ws": 2.}
    monkeypatch.setattr(ks, "_scf_fixed_mu", lambda *args, **kwargs: expected)
    result = ks.solve_ks_dft_is(config(mu_mode="fixed"))
    assert result is expected
    assert "mu_root_diagnostics" not in result
