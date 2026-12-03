"""External density and returned potential must share one Hamiltonian."""

import numpy as np
import pytest

from otter.electronic import full_external as fe, ks_dft as ks


@pytest.mark.parametrize("scheme", ["linear", "eyert"])
@pytest.mark.parametrize("budget", [1, 30])
@pytest.mark.parametrize("use_seed", [False, True])
def test_external_returns_last_evaluated_input_without_an_extra_solve(
    monkeypatch, scheme, budget, use_seed,
):
    evaluated = []

    class ResponsiveContinuum:
        def density(self, r, mu, temperature, params):
            potential = params["v_eff"].copy()
            evaluated.append(potential)
            return .02 + .3*potential*(1-r/r[-1])

    def physical_map(r, density, *args, **kwargs):
        return .01 + .1*(density-.02)

    monkeypatch.setattr(ks, "_select_continuum_model",
                        lambda _: ResponsiveContinuum())
    monkeypatch.setattr(fe, "effective_potential_external", physical_map)
    # The affine map isolates SCF ordering; it is not an exterior wave model.
    monkeypatch.setattr(fe, "_continuum_matching_window_valid", lambda *a: True)
    monkeypatch.setattr(fe, "_guard_continuum_potential_mix",
                        lambda r, old, mapped, proposed, *a: (proposed, 0))
    r = np.linspace(.01, 3., 64)
    first_potential = .002 * np.exp(-r) if use_seed else np.zeros_like(r)
    seed = first_potential.copy() if use_seed else None
    density, potential, status = fe._external_fixed_mu_scf(
        r=r, mu=0., temperature_ha=.5, n0=.02, g_ii=np.ones_like(r),
        ext_params_base=dict(source_closure=False, source_r_trust=4.,
                             source_blend_width=.1, match_min_points=3),
        mix=.2, dn_tol=.1, dv_tol=.5, max_iter=budget, adaptive_mix=False,
        mixing_scheme=scheme, mixing_m=3, mixing_w0=5e-4,
        ext_b3_tail_mode="off", verbose=False, print_every=1, v_ext_init=seed,
    )
    assert status["converged"] is (budget > 1)
    np.testing.assert_array_equal(evaluated[0], first_potential)
    if use_seed:
        np.testing.assert_array_equal(seed, first_potential)
    assert len(evaluated) == status["iters"]
    np.testing.assert_array_equal(potential, evaluated[-1])
    np.testing.assert_allclose(density, .02+.3*potential*(1-r/r[-1]),
                               rtol=0., atol=1e-16)
    residual = np.max(abs(physical_map(r, density)-potential)) / max(
        np.max(abs(potential)), 1e-12)
    assert status["map_err"] == pytest.approx(residual, rel=1e-13)
