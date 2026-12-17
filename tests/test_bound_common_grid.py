"""Common radial domain and finite-wall controls for AA orbitals."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from otter.electronic.ks_dft import KSDTFConfig, _build_grid
from otter.electronic.full_external import FullExternalConfig
from otter.electronic.solvers.bound import solve_bound_states_sparse_numerov


def _square_well_s_energy(depth: float, radius: float) -> float:
    """Return the least-bound l=0 energy for a spherical square well."""
    q_max = np.sqrt(2.0 * depth)

    def mismatch(kappa: float) -> float:
        q = np.sqrt(2.0 * depth - kappa * kappa)
        return float(q / np.tan(q * radius) + kappa)

    kappa = brentq(mismatch, 1.0e-12, q_max - 1.0e-12)
    return float(-0.5 * kappa * kappa)


def test_removed_bound_only_options_are_rejected():
    with pytest.raises(TypeError, match="bound_rmax_mult"):
        FullExternalConfig("H", 10., 1., bound_rmax_mult=40.)
    with pytest.raises(TypeError, match="bound_rmax"):
        KSDTFConfig(Z=1, temperature=.2, mu=0., bound_rmax=40.)


def test_square_well_converges_when_the_physical_domain_grows():
    radius, depth = 2., .36
    expected = _square_well_s_energy(depth, radius)
    # Keep the inner samples and the step in sqrt(r) fixed. The smaller
    # Dirichlet wall pushes this shallow level above the continuum edge.
    h = (np.sqrt(10.) - np.sqrt(1e-5)) / 899
    for n in (900, 1800):
        rmax = (np.sqrt(1e-5) + (n-1)*h)**2
        cfg = KSDTFConfig(
            Z=1, temperature=.2, mu=0., r_ws=2., rmax=rmax, n_points=n,
        )
        r, step, _ = _build_grid(cfg)
        assert step == pytest.approx(h)
        values, vectors = solve_bound_states_sparse_numerov(
            np.where(r < radius, -depth, 0.), r, step, [0], n_states=2,
        )
        if n == 900:
            assert not np.isfinite(values[0, 0])
        else:
            assert values[0, 0] < 0.
            assert values[0, 0] == pytest.approx(expected, abs=2e-4)
            norm = np.trapezoid(vectors[0, :, 0]**2 * r, r)
            assert norm == pytest.approx(1., abs=2e-4)


@pytest.mark.parametrize("mode", ["fixed", "neutral"])
def test_bound_orbitals_use_the_physical_aa_grid(mode):
    from otter.electronic import ks_dft as ks

    cfg = KSDTFConfig(
        Z=13, temperature=.4, mu=0., mu_mode=mode, r_ws=2., rmax=12.,
        n_points=1024, l_list=[0], n_states=1, continuum_model="ideal",
        compute_external=False, max_iter=1,
    )
    state = ks.solve_ks_dft_is(cfg)
    np.testing.assert_array_equal(state["r_bound"], state["r"])
    np.testing.assert_array_equal(state["r_cont"], state["r"])
    assert state["r"][-1] == pytest.approx(cfg.rmax)
    r, step, _ = _build_grid(cfg)
    expected, _ = solve_bound_states_sparse_numerov(
        state["v_full"], r, step, [0], 1, nuclear_charge=cfg.Z
    )
    np.testing.assert_allclose(state["_bound_eigvals"], expected, atol=1e-8, rtol=0)


@pytest.mark.parametrize("budget", [1, 100])
def test_fixed_mu_returns_the_potential_used_for_its_orbitals(budget):
    from otter.electronic import ks_dft as ks

    cfg = KSDTFConfig(
        Z=4, temperature=.4, mu=.1, mu_mode="fixed", r_ws=1.5, rmax=15.,
        n_points=512, max_iter=budget, l_list=[0], n_states=1,
        compute_external=False, continuum_model="ideal", bound_spectrum_check=False,
        dn_tol=1e-6, dv_tol=1e-6,
    )
    state = ks.solve_ks_dft_is(cfg)
    assert state["converged"] == (budget == 100)
    r, step, _ = _build_grid(cfg)
    energy, y = ks._solve_configured_bound_states(cfg, state["v_full"], r, step)
    np.testing.assert_allclose(state["_bound_eigvals"], energy, atol=1e-8, rtol=0)
    np.testing.assert_allclose(state["_bound_eigvecs"]**2, y**2, atol=1e-11, rtol=1e-9)


def test_bound_table_fallback_uses_the_same_nuclear_charge():
    from otter.electronic.full_external import _build_bound_tables_and_dos

    cfg = KSDTFConfig(
        Z=13, temperature=.4, mu=0., r_ws=2., rmax=12., n_points=1024
    )
    r, step, _ = _build_grid(cfg)
    potential = -cfg.Z / r
    expected, _ = solve_bound_states_sparse_numerov(
        potential, r, step, [0], 1, nuclear_charge=cfg.Z
    )
    tables = _build_bound_tables_and_dos(
        r=r, v_full=potential, l_list=np.array([0]), n_states=1, mu=0.,
        temperature_ha=.4, energy_cut=0., gamma=.1, n_jobs=1, nuclear_charge=cfg.Z,
    )
    np.testing.assert_allclose(tables["bound_energy_ha"], expected, atol=1e-8, rtol=0)
