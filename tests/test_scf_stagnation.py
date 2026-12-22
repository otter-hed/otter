"""Stagnation may request recovery but must never imply convergence."""
from collections import deque

import numpy as np
import pytest
from otter.electronic import ks_dft as ks

from otter.electronic.ks_dft import _scf_stagnated


@pytest.mark.parametrize("angular", [0, 1, 2])
def test_threshold_cycle_tracks_an_orbital_even_with_deeper_shells(angular):
    level = (angular, 1)
    deep = {"numerical_status": "resolved", "binding_below_continuum_edge_ha": 2.0}
    shallow = dict(deep, numerical_status="unresolved",
                   binding_below_continuum_edge_ha=0.0004)
    frames = deque()
    for bound in (0, 1, 1, 1, 0, 1, 1, 0):
        assert ks._threshold_cycle(frames) is None
        frame = {(angular, 0): deep}
        if bound:
            frame[level] = shallow
        frames.append(frame)
    assert ks._threshold_cycle(frames) == {
        "l": angular, "state_index": 1, "crossings": 4, "max_binding_ha": 0.0004,
    }


@pytest.mark.parametrize("pattern", [
    "00001111",  # A single transition.
    "11110001",  # A transient loss and return.
    "01010000",  # Only two visits and no recent crossing.
    "R0R0R0R0",  # The occupied states were resolved.
    "R1R1R1R1",  # Reliability changed, the level never disappeared.
    "10203040",  # Different radial levels, no recurrent single orbital.
])
def test_threshold_cycle_rejects_unrelated_changes(pattern):
    frames = deque()
    for code in pattern:
        state = {"numerical_status": "resolved" if code == "R" else "unresolved",
                 "binding_below_continuum_edge_ha": 0.001}
        index = 1 if code == "R" else int(code)
        frames.append({(1, index): state} if index else {})
    assert ks._threshold_cycle(frames) is None


def test_cycle_handoff_preserves_failed_status_and_final_refresh(monkeypatch):
    cycle = {"l": 0, "state_index": 0, "crossings": 4, "max_binding_ha": 0.001}
    monkeypatch.setattr(
        ks, "_threshold_cycle", lambda frames: cycle if len(frames) == 8 else None
    )
    cfg = ks.KSDTFConfig(
        Z=1, temperature=.5, mu=0., mu_mode="neutral", r_ws=1., rmax=4.,
        n_points=48, l_list=np.array([0]), n_states=1, continuum_model="ideal",
        mu_bounds=(-10., 10.), mu_max_iter=100, max_iter=16, dn_tol=1e-30,
        dv_tol=1e-30, stop_on_threshold_cycle=True, ph_kappa=.2, ph_kappa_iters=2,
    )
    result = ks.solve_ks_dft_is(cfg)
    assert result["iters"] == 10
    assert not result["converged"]
    assert result["scf_stop_reason"] == "threshold_cycle"
    assert result["threshold_cycle"] == cycle
    assert np.all(np.isfinite(result["n_full"]))


def history(scores):
    return [dict(dn_rel=x*1e-5, dv_rel=x*1e-5, err=x*1e-3) for x in scores]


def stagnant(rows):
    return _scf_stagnated(rows, dn_tol=1e-5, dv_tol=1e-5, tol=1e-3)


@pytest.mark.parametrize("scores,expected", [
    (np.full(80, 10.), True),
    (np.tile([10., 1000.], 40), True),
    (np.full(79, 10.), False),
    (np.full(81, 10.), False),
    (np.geomspace(1000., 2., 80), False),
    (np.full(80, .5), False),
    # Either an improving best residual or improving typical residual defers recovery.
    (np.r_[np.full(79, 10.), 2.], False),
    (np.r_[np.full(60, 10.), 10., np.full(19, 5.)], False),
])
def test_window_decision(scores, expected):
    assert stagnant(history(scores)) is expected


def test_map_error_does_not_override_converged_iterate_changes():
    rows = [dict(dn_rel=1e-9, dv_rel=1e-9, err=.1) for _ in range(80)]
    assert not stagnant(rows)
    rows[-1]["err"] = np.nan
    assert not stagnant(rows)
    assert not _scf_stagnated(history([10.]*80), dn_tol=None, dv_tol=1e-5, tol=1e-3)


@pytest.mark.parametrize("enabled", [False, True])
def test_real_inner_loop_returns_unconverged_and_preserves_disabled_budget(monkeypatch, enabled):
    # Force the detector's decision, not the density/potential calculation.
    # A tiny ideal-continuum problem checks the actual break/final-refresh path.
    monkeypatch.setattr(ks, "_scf_stagnated", lambda *a, **kw: True)
    cfg = ks.KSDTFConfig(Z=1, temperature=.5, mu=0., mu_mode="neutral",
        r_ws=1., rmax=4., n_points=48, l_list=np.array([0]), n_states=1,
        continuum_model="ideal", mu_bounds=(-10., 10.), mu_max_iter=100,
        max_iter=22, tol=1e-30, dn_tol=1e-30, dv_tol=1e-30,
        stop_on_stagnation=enabled)
    result = ks.solve_ks_dft_is(cfg)
    assert result["iters"] == (1 if enabled else cfg.max_iter)
    assert not result["converged"]
    assert result["scf_stop_reason"] == ("stagnation" if enabled else "not_converged")
    assert np.isfinite(result["mu"]) and np.all(np.isfinite(result["n_full"]))
