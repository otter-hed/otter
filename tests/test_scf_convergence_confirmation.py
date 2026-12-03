"""QM SCF uses only consecutive density/potential change checks."""
import numpy as np
import pytest

from otter.electronic import ks_dft as ks
from otter.electronic.full_external import FullExternalConfig
from otter.electronic import full_external as fe


@pytest.mark.parametrize("mode", ["fixed", "neutral"])
@pytest.mark.parametrize("steps,budget,expected_iterations,converged", [
    (1, 8, 2, True), (3, 8, 4, True), (3, 3, 3, False)])
def test_actual_scf_loop_requires_consecutive_passes(
    monkeypatch, mode, steps, budget, expected_iterations, converged,
):
    # A failing map diagnostic must not reset otherwise passing dn/dv checks.
    errors = iter([0., 0., np.inf, 0., 0., 0., 0., 0.] if steps > 1 else [0.] * 8)
    monkeypatch.setattr(ks, "_gauge_aligned_map_error", lambda *a: next(errors))
    cfg = ks.KSDTFConfig(Z=1, temperature=.5, mu=0., mu_mode=mode,
        r_ws=1., rmax=4., n_points=48, l_list=np.array([0]), n_states=1,
        continuum_model="ideal", compute_external=False, mu_bounds=(-10., 10.), mu_max_iter=100,
        max_iter=budget, tol=1e6, dn_tol=1e6, dv_tol=1e6,
        convergence_steps=steps)
    result = ks.solve_ks_dft_is(cfg)
    assert result["iters"] == expected_iterations
    assert result["converged"] is converged
    assert result["scf_convergence_steps"] == steps
    if steps == 3:
        assert result["history"][2]["convergence_streak"] == 2


@pytest.mark.parametrize("value", [0, -1, 1.5, True, np.nan])
def test_reject_invalid_confirmation_count(value):
    with pytest.raises(ValueError, match="positive integer"):
        ks._validate_scf_convergence_steps(value)
    with pytest.raises(ValueError, match="positive integer"):
        FullExternalConfig(element="C", temperature_ev=10., rho_g_cc=1.,
                           scf_convergence_steps=value)


def test_qm_defaults_require_three_passes_and_matching_full_external_tolerances():
    cfg = FullExternalConfig(element="C", temperature_ev=10., rho_g_cc=1.)
    assert cfg.scf_convergence_steps == 3
    assert cfg.ext_scf_dn_tol == cfg.scf_dn_tol == 1e-6
    assert cfg.ext_scf_dv_tol == cfg.scf_dv_tol == 1e-6
    assert ks.KSDTFConfig(Z=1, temperature=.5, mu=0., r_ws=1.).convergence_steps == 3


def test_tf_retains_its_separate_stopping_policy():
    cfg = FullExternalConfig(element="C", temperature_ev=10., rho_g_cc=1.,
                             electronic_model="tf")
    assert cfg.scf_convergence_steps == 1
    with pytest.raises(ValueError, match="only for QM"):
        FullExternalConfig(element="C", temperature_ev=10., rho_g_cc=1.,
                           electronic_model="tf", scf_convergence_steps=3)


@pytest.mark.parametrize("steps", [1, 3])
def test_external_loop_honours_confirmation_count(monkeypatch, steps):
    class UniformContinuum:
        def density(self, r, *args, **kwargs):
            return np.full_like(r, .02)

    monkeypatch.setattr(ks, "_select_continuum_model", lambda _: UniformContinuum())
    monkeypatch.setattr(fe, "effective_potential_external", lambda r, *a, **kw: np.zeros_like(r))
    r = np.linspace(.01, 3., 48)
    _, _, status = fe._external_fixed_mu_scf(r=r, mu=0., temperature_ha=.5, n0=.02,
        g_ii=np.ones_like(r),
        ext_params_base=dict(source_closure=False, match_min_points=3),
        mix=.2, dn_tol=1e-5, dv_tol=1e-5, max_iter=4, adaptive_mix=False,
        mixing_scheme="linear", mixing_m=2, mixing_w0=1e-4, ext_b3_tail_mode="off",
        verbose=False, print_every=1, convergence_steps=steps)
    assert status["converged"] and status["iters"] == steps
    assert status["history"][-1]["convergence_streak"] == steps


def test_external_map_and_matching_are_diagnostic(monkeypatch):
    class UniformContinuum:
        def density(self, r, *args, **kwargs):
            return np.full_like(r, .02)

    monkeypatch.setattr(ks, "_select_continuum_model", lambda _: UniformContinuum())
    monkeypatch.setattr(fe, "effective_potential_external",
                        lambda r, *a, **kw: np.ones_like(r))
    monkeypatch.setattr(fe, "_continuum_matching_window_valid", lambda *a: False)
    monkeypatch.setattr(fe, "_guard_continuum_potential_mix",
                        lambda r, previous, *a: (previous.copy(), 14))
    r = np.linspace(.01, 3., 48)
    _, _, status = fe._external_fixed_mu_scf(
        r=r, mu=0., temperature_ha=.5, n0=.02, g_ii=np.ones_like(r),
        ext_params_base=dict(source_closure=False, match_min_points=3),
        mix=.2, dn_tol=1e-6, dv_tol=1e-6, max_iter=4, adaptive_mix=False,
        mixing_scheme="linear", mixing_m=2, mixing_w0=1e-4,
        ext_b3_tail_mode="off", verbose=False, print_every=1)
    assert status["converged"] and status["iters"] == 3
    assert status["map_err"] > 1e-6
    assert not status["continuum_matching_window_ext_valid"]
    assert not status["continuum_matching_window_ext_output_valid"]
    assert all(h["dn_rel"] == h["dv_rel"] == 0 for h in status["history"])


@pytest.mark.parametrize("budget,converged", [(6, False), (7, True)])
def test_external_density_change_resets_three_pass_confirmation(
    monkeypatch, budget, converged,
):
    class PulsedContinuum:
        def __init__(self):
            self.calls = 0

        def density(self, r, *args, **kwargs):
            self.calls += 1
            return np.full_like(r, .04 if self.calls == 3 else .02)

    continuum = PulsedContinuum()
    monkeypatch.setattr(ks, "_select_continuum_model", lambda _: continuum)
    monkeypatch.setattr(
        fe, "effective_potential_external", lambda r, *a, **kw: np.zeros_like(r),
    )
    r = np.linspace(.01, 3., 48)
    _, _, status = fe._external_fixed_mu_scf(
        r=r, mu=0., temperature_ha=.5, n0=.02, g_ii=np.ones_like(r),
        ext_params_base=dict(source_closure=False, match_min_points=3),
        mix=.2, dn_tol=1e-5, dv_tol=1e-5, max_iter=budget, adaptive_mix=False,
        mixing_scheme="linear", mixing_m=2, mixing_w0=1e-4, ext_b3_tail_mode="off",
        verbose=False, print_every=1,
    )
    assert status["converged"] is converged
    expected_streak = [1, 2, 0, 0, 1, 2, 3][:budget]
    assert [row["convergence_streak"] for row in status["history"]] == expected_streak
    assert status["history"][2]["dn_rel"] > 1e-5
    assert all(row["dv_rel"] == row["map_err"] == 0. for row in status["history"])


def test_reused_full_cannot_claim_a_confirmation_it_never_performed():
    candidate = {key: 1. for key in ("r", "r_ws", "mu", "n0", "g_ii", "n_full", "n_ion", "v_full")}
    candidate["converged"] = True
    cfg = FullExternalConfig(element="H", temperature_ev=10., rho_g_cc=1.,
        scf_convergence_steps=3, full_result_init=candidate)
    with pytest.raises(ValueError, match="confirmation count"):
        fe.solve_full_then_external(cfg)


@pytest.mark.parametrize("refresh_scale,map_passed", [(1., True), (2., False)])
def test_final_refresh_map_is_diagnostic(monkeypatch, refresh_scale, map_passed):
    calls = 0

    def potential(r, *args, **kwargs):
        nonlocal calls
        calls += 1
        return -(refresh_scale if calls > 2 else 1.) / r

    monkeypatch.setattr(ks, "effective_potential_full", potential)
    cfg = ks.KSDTFConfig(Z=1, temperature=.5, mu=0., mu_mode="neutral",
        r_ws=1., rmax=4., n_points=48, l_list=np.array([0]), n_states=1,
        continuum_model="ideal", compute_external=False, mu_bounds=(-10., 10.),
        mu_max_iter=100, max_iter=2, mix=1., mixing_scheme="linear",
        tol=1e-6, dn_tol=1e6, dv_tol=1e6, bound_spectrum_check=False,
        convergence_steps=1)
    result = ks.solve_ks_dft_is(cfg)
    assert calls == 3  # Two iterations, then the refreshed density's map.
    assert result["history"][-1]["convergence_streak"] == 1
    assert result["converged"]
    assert (result["final_state_map_error"] < cfg.tol) == map_passed
    assert result["scf_stop_reason"] == "converged"
