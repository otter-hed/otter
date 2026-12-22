"""Regression tests for HNC residual/output iterate alignment."""

from __future__ import annotations

import numpy as np
import pytest

from otter.numerics.grids import create_linear_grid
from otter.ionic import (
    hnc_solver,
    hnc_solver_multicomponent,
    hnc_solver_multicomponent_continuation,
    precompute_dst_lattice_transform_like,
)
from otter.numerics.transforms import radial_forward, radial_inverse


def _one_component_output_residual(
    *,
    h_r: np.ndarray,
    c_r: np.ndarray,
    transform,
    n_i: float,
) -> float:
    """Re-evaluate ||F(N)-N|| at the returned scalar HNC iterate."""
    nodal = np.asarray(h_r) - np.asarray(c_r)
    c_k = radial_forward(np.asarray(c_r), transform)
    h_k = c_k / (1.0 - float(n_i) * c_k)
    nodal_map = radial_inverse(h_k - c_k, transform)
    return float(
        np.linalg.norm(nodal_map - nodal)
        / max(np.linalg.norm(nodal), np.linalg.norm(nodal_map), 1.0e-14)
    )


def test_scalar_hnc_residual_describes_returned_iterate() -> None:
    """The reported residual must belong to the arrays returned by the solver."""
    grid = create_linear_grid(rmax=16.0, N=128)
    transform = precompute_dst_lattice_transform_like(np.asarray(grid.r))
    r = np.asarray(transform.r)
    potential = 0.15 * np.exp(-r)
    n_i = 2.0e-3

    _, _, h_r, c_r, residuals = hnc_solver(
        r,
        transform.k,
        potential,
        transform,
        n_i,
        1.0,
        mix=0.25,
        max_iter=1,
        mixing_scheme="picard",
        enforce_h_tail_zero=False,
    )

    output_residual = _one_component_output_residual(
        h_r=h_r,
        c_r=c_r,
        transform=transform,
        n_i=n_i,
    )
    np.testing.assert_allclose(
        residuals[-1],
        output_residual,
        atol=1.0e-12,
        rtol=1.0e-10,
    )


def test_matrix_hnc_residual_describes_returned_iterate() -> None:
    """The same alignment invariant must hold for the matrix Anderson backend."""
    grid = create_linear_grid(rmax=16.0, N=128)
    transform = precompute_dst_lattice_transform_like(np.asarray(grid.r))
    r = np.asarray(transform.r)
    potential = np.zeros((2, 2, r.size), dtype=float)
    potential[0, 0] = 0.15 * np.exp(-r)
    potential[1, 1] = 0.08 * np.exp(-0.8 * r)
    potential[0, 1] = potential[1, 0] = 0.10 * np.exp(-0.9 * r)
    n_i = np.asarray([2.0e-3, 1.0e-3])

    _, _, h_r, c_r, residuals = hnc_solver_multicomponent(
        r,
        transform.k,
        potential,
        transform,
        n_i,
        1.0,
        mix=0.25,
        max_iter=1,
        mixing_scheme="picard",
        s_projection_mode="none",
        c_map_clip=0.0,
        enforce_h_tail_zero=False,
    )

    nodal = np.asarray(h_r) - np.asarray(c_r)
    c_k = radial_forward(np.asarray(c_r), transform)
    sqrt_n = np.sqrt(np.outer(n_i, n_i))
    eye = np.eye(2)
    c_tilde = np.moveaxis(c_k * sqrt_n[:, :, None], -1, 0)
    s_batch = np.linalg.solve(
        eye[None, :, :] - c_tilde,
        np.broadcast_to(eye, c_tilde.shape),
    )
    s_k = np.moveaxis(s_batch, 0, -1)
    h_k = (s_k - eye[:, :, None]) / sqrt_n[:, :, None]
    nodal_map = radial_inverse(h_k - c_k, transform)
    output_residual = float(
        np.linalg.norm(nodal_map - nodal)
        / max(np.linalg.norm(nodal), np.linalg.norm(nodal_map), 1.0e-14)
    )
    np.testing.assert_allclose(
        residuals[-1],
        output_residual,
        atol=1.0e-12,
        rtol=1.0e-10,
    )


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("scheme", ["picard", "anderson"])
def test_hnc_rollback_reports_residual_of_earlier_solution(
    matrix: bool, scheme: str,
) -> None:
    """An attractive potential makes the last trial worse than an earlier one."""
    transform = precompute_dst_lattice_transform_like(create_linear_grid(16.0, 64).r)
    r = transform.r
    potential = -0.5 * np.exp(-r)
    density = 0.06
    options = dict(
        mixing_scheme=scheme, mix=0.9, max_iter=5, tol=1e-13,
        enforce_h_tail_zero=False, c_map_clip=0.0,
    )
    if matrix:
        _, _, h, c, history = hnc_solver_multicomponent(
            r, transform.k, potential[None, None, :], transform,
            np.array([density]), 1.0, s_projection_mode="none", **options,
        )
        h, c = h[0, 0], c[0, 0]
    else:
        _, _, h, c, history = hnc_solver(
            r, transform.k, potential, transform, density, 1.0, **options,
        )

    observed = _one_component_output_residual(
        h_r=h, c_r=c, transform=transform, n_i=density,
    )
    assert len(history) == 5
    assert observed < history[0]
    assert history[-1] == pytest.approx(observed, abs=1e-11)
    assert history.last_attempt > observed


@pytest.mark.parametrize("failure", ["limit", "zero_direction"])
def test_newton_rollback_keeps_output_and_last_attempt_distinct(
    monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """Recover an exact root followed by a worse, finite Newton trial."""
    import scipy.optimize

    def two_steps(fun, x0, *, callback, **kwargs):
        callback(x0, fun(x0))
        worse = np.full_like(x0, 1e-4)
        callback(worse, fun(worse))
        if failure == "limit":
            raise scipy.optimize.NoConvergence(worse)
        raise ValueError("Jacobian inversion yielded zero vector.")

    monkeypatch.setattr(scipy.optimize, "newton_krylov", two_steps)
    transform = precompute_dst_lattice_transform_like(create_linear_grid(12.0, 64).r)
    g, s, h, c, history, stages = hnc_solver_multicomponent_continuation(
        transform.r, transform.k, np.zeros((2, 2, transform.r.size)),
        transform, np.array([0.01, 0.02]), 1.0, potential_scales=(1.0,),
        mixing_scheme="newton_krylov", s_projection_mode="none",
        c_map_clip=0.0, enforce_h_tail_zero=False, tol=1e-6, max_iter=2,
    )

    np.testing.assert_allclose(g, 1.0)
    np.testing.assert_allclose(s, np.broadcast_to(np.eye(2)[:, :, None], s.shape))
    np.testing.assert_allclose(h, 0.0)
    np.testing.assert_allclose(c, 0.0)
    assert len(history) == stages[0]["n_iter"] == 2
    assert history[-1] == stages[0]["res_final"] == 0.0
    assert stages[0]["res_last_attempt"] > 0.1
    assert stages[0]["converged"]


def test_newton_rejected_trial_does_not_set_output_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected last trial with a smaller defect must not certify other arrays."""
    import scipy.optimize

    def rejected_minimum(fun, x0, *, callback, **kwargs):
        first = np.full_like(x0, 1e-4)
        callback(first, fun(first))
        # The zero iterate has g = 1, just outside the test's allowed tail.
        callback(x0, fun(x0))
        return x0

    monkeypatch.setattr(scipy.optimize, "newton_krylov", rejected_minimum)
    transform = precompute_dst_lattice_transform_like(create_linear_grid(12.0, 64).r)
    g, _, _, _, history, stages = hnc_solver_multicomponent_continuation(
        transform.r, transform.k, np.zeros((1, 1, transform.r.size)),
        transform, np.array([1e-6]), 1.0, potential_scales=(1.0,),
        mixing_scheme="newton_krylov", s_projection_mode="none",
        c_map_clip=0.0, enforce_h_tail_zero=False, tol=1e-6, max_iter=2,
        g_tail_min=1.00005,
    )
    assert np.all(g > 1.00005)
    assert stages[0]["res_final"] == history[-1] > 0.1
    assert stages[0]["res_last_attempt"] == 0.0
    assert not stages[0]["converged"]


def test_bridge_does_not_certify_output_with_an_earlier_residual() -> None:
    """A small history minimum alone cannot qualify the returned HNC fields."""
    from otter.ionic.bridges import _audit_hnc_solution

    transform = precompute_dst_lattice_transform_like(create_linear_grid(12.0, 64).r)
    passed, residual, closure = _audit_hnc_solution(
        np.ones_like(transform.r),
        np.ones_like(transform.k),
        [1e-8, 1e-2],
        transform=transform,
        ion_density_bohr3=0.01,
        tolerance=1e-4,
    )
    assert closure == pytest.approx(0.0)
    assert residual == pytest.approx(1e-2)
    assert not passed
