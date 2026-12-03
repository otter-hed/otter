"""A3 must approach the same infinite-energy background used by B3."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from otter.electronic.full_external import FullExternalConfig, _build_continuum_params
from otter.electronic.ks_dft import (
    _resolve_iteration_continuum_e_max, _resolve_iteration_continuum_l_max,
    _occupied_simpson_weights,
)


@pytest.mark.parametrize("eta", [-100.0, -4.82, 0.0, 1.0, 10.0, 1000.0])
@pytest.mark.parametrize("temperature", [1e-3, 1.0, 100.0])
@pytest.mark.parametrize("tol", [1e-5, 1e-8])
def test_energy_cutoff_bounds_relative_ideal_density_tail(eta, temperature, tol):
    params = {"e_max_mode": "prev_mu_fd", "e_max_occ_tol": tol}
    cutoff_ha = _resolve_iteration_continuum_e_max(
        params, mu_ref=eta*temperature, temperature=temperature,
    )
    cutoff = cutoff_ha / temperature
    # Scale out Boltzmann suppression so the dilute integral does not underflow.
    scale = np.exp(-min(eta, 0.0))
    integrand = lambda e: np.sqrt(e)*expit(eta-e)*scale
    total = quad(integrand, 0.0, cutoff, epsabs=1e-10)[0]
    tail = quad(integrand, cutoff, np.inf, epsabs=1e-12)[0]
    assert tail/(total+tail) <= tol*(1+1e-8)
    assert expit(eta-cutoff) <= tol*(1+1e-8)


def test_explicit_energy_cutoff_is_not_silently_changed():
    assert _resolve_iteration_continuum_e_max(
        {"e_max_mode": "fixed", "e_max": 12.0}, mu_ref=-10.0, temperature=3.0
    ) == 12.0


def test_dilute_a3_box_is_not_silently_capped_at_150_waves():
    cfg = FullExternalConfig(element="C", temperature_ev=100.0, rho_g_cc=0.2)
    params = _build_continuum_params(
        cfg, l_max=2, r_ws=5.436, rmax=15*5.436,
        adaptive_mode="simpson", b3_stage_mode="in_scf", e_max_mode="prev_mu_fd",
    )
    energy = _resolve_iteration_continuum_e_max(params, mu_ref=-17.7, temperature=3.675)
    angular_cap = _resolve_iteration_continuum_l_max(
        params, e_max=energy, r_eval_max=params["solve_rmax"],
    )
    assert angular_cap > 150
    assert angular_cap >= np.sqrt(2*energy)*params["solve_rmax"]
    assert params["density_rmax"] == pytest.approx(6.5*5.436)
    assert params["l_max_soft"] == 250


@pytest.mark.parametrize("limit", [None, 8, 250, 400])
def test_soft_angular_limit_is_configurable(limit):
    cfg = FullExternalConfig(element="C", temperature_ev=100., rho_g_cc=0.2,
                             cont_l_max_soft=limit)
    params = _build_continuum_params(
        cfg, l_max=2, r_ws=5.436, rmax=15*5.436, adaptive_mode="simpson",
        b3_stage_mode="in_scf", e_max_mode="prev_mu_fd",
    )
    assert params["l_max_soft"] == limit


@pytest.mark.parametrize("limit", [0, 7, -1, 250.5, "250"])
def test_invalid_soft_angular_limit_is_rejected(limit):
    with pytest.raises(ValueError, match="l_max_soft"):
        FullExternalConfig(element="C", temperature_ev=100., rho_g_cc=0.2,
                           cont_l_max_soft=limit)


@pytest.mark.parametrize("mode", ["adaptive", "linear"])
def test_continuum_model_forwards_the_soft_limit(monkeypatch, mode):
    from otter.electronic.continuum import scattering as sc

    def evaluate(*args, **kwargs):
        assert kwargs["l_max_soft"] == 250
        assert kwargs["partial_wave_tol"] == 1e-7
        density = np.ones_like(args[1])
        return (density, {}) if mode == "adaptive" else density

    target = "continuum_density_scattering" + ("_adaptive" if mode == "adaptive" else "")
    monkeypatch.setattr(sc, target, evaluate)
    r = np.linspace(0.1, 2., 40)
    sc.QuantumContinuumScattering().density(
        r, 0., 1., params={"v_eff": np.zeros_like(r), "energy_mode": mode,
                          "l_max_soft": 250, "tail_match": False},
    )


def test_density_domain_covers_a_user_widened_local_b3_stencil():
    cfg = FullExternalConfig(element="C", temperature_ev=100., rho_g_cc=0.2,
                             b3_tail_local_fit_width_mult=2.0)
    params = _build_continuum_params(
        cfg, l_max=2, r_ws=5.436, rmax=15*5.436, adaptive_mode="simpson",
        b3_stage_mode="in_scf", e_max_mode="prev_mu_fd",
    )
    assert params["density_rmax"] >= 6*5.436
    cfg.cont_b3_density_domain = False
    params = _build_continuum_params(
        cfg, l_max=2, r_ws=5.436, rmax=15*5.436, adaptive_mode="simpson",
        b3_stage_mode="in_scf", e_max_mode="prev_mu_fd",
    )
    assert "density_rmax" not in params


@pytest.mark.parametrize("r_ws, cap, geometry", [(0.2, None, 0.8), (5., 2., 2.)])
def test_density_domain_uses_geometry_scale_not_physical_ws(r_ws, cap, geometry):
    cfg = FullExternalConfig(element="C", temperature_ev=100., rho_g_cc=0.2,
                             geometry_r_ws_cap_bohr=cap,
                             b3_tail_local_fit_width_mult=0.064)
    params = _build_continuum_params(
        cfg, l_max=2, r_ws=r_ws, rmax=15*geometry, adaptive_mode="simpson",
        b3_stage_mode="in_scf", e_max_mode="prev_mu_fd",
    )
    assert params["solve_rmax"] == pytest.approx(7*geometry)
    assert params["density_rmax"] == pytest.approx(6.5*geometry)


@pytest.mark.parametrize("temperature", [1.0, 0.01, 1e-6])
def test_basis_occupation_quadrature_resolves_a_moving_fermi_edge(temperature):
    nodes = np.array([0., 0.5, 1., 1.5, 2.])
    panels = [(0., 1.), (1., 2.)]
    for mu in [-0.4, 0.71, 1.03, 2.4]:
        weights = _occupied_simpson_weights(nodes, panels, mu, temperature)
        expected = quad(lambda e: (1 + e*e)*expit((mu-e)/temperature), 0, 2,
                        points=[np.clip(mu, 0, 2)], epsabs=1e-10)[0]
        assert weights @ (1+nodes**2) == pytest.approx(expected, abs=2e-9)


def test_external_density_weights_the_sampled_spectrum_after_refinement(monkeypatch):
    from otter.electronic.continuum import scattering as sc

    nodes = np.array([0.1, 0.55, 1.0])
    mu, temperature = 0.39, 1e-6
    r = np.linspace(0.1, 2.0, 13) ** 2

    def integrate(*args, apply_occ, energy_cache, **kwargs):
        if apply_occ:
            assert energy_cache is None
            return r.copy(), {}
        for energy in nodes:
            energy_cache[energy] = ((1 + energy**2) * r, np.zeros(1))
        return np.zeros_like(r), {
            "quadrature_energies": nodes,
            "quadrature_panels": [(nodes[0], nodes[-1])],
        }

    monkeypatch.setattr(sc, "continuum_density_scattering_adaptive", integrate)
    model = sc.QuantumContinuumScattering()
    params = {"v_eff": np.zeros_like(r), "adaptive_mode": "simpson"}
    np.testing.assert_array_equal(model.density(r, mu, temperature, params=params), r)
    params["sample_unoccupied_spectrum"] = True
    actual = model.density(r, mu, temperature, params=params)
    expected = quad(
        lambda e: (1 + e**2) * expit((mu-e)/temperature),
        nodes[0], nodes[-1], points=[mu], epsabs=1e-10,
    )[0]
    np.testing.assert_allclose(actual, expected*r, atol=2e-9, rtol=0.)


@pytest.mark.parametrize("temperature", [1., .01, 1e-6])
def test_mixed_resonance_rule_preserves_occupation_during_mu_search(temperature):
    x = np.polynomial.legendre.leggauss(8)[0]
    nodes = np.r_[0., .25, .5, .75+.25*x, 1., 1.5, 2.]
    panels, local = [(0., .5), (1., 2.)], [(.5, 1.)]
    for mu in [-.4, .71, 1.03, 2.4]:
        weights = _occupied_simpson_weights(
            nodes, panels, mu, temperature, gauss_panels=local,
        )
        expected = quad(lambda e: (1+e*e)*expit((mu-e)/temperature), 0, 2,
                        points=[np.clip(mu, 0, 2)], epsabs=1e-10)[0]
        assert weights @ (1+nodes**2) == pytest.approx(expected, abs=2e-9)
    # A polynomial beyond Simpson's degree is integrated on the local rule.
    local_nodes = .75+.25*x
    weights = _occupied_simpson_weights(
        local_nodes, [], .71, temperature, gauss_panels=local,
    )
    expected = quad(lambda e: (1+e**7)*expit((.71-e)/temperature), .5, 1.,
                    points=[.71], epsabs=1e-10)[0]
    assert weights @ (1+local_nodes**7) == pytest.approx(expected, abs=2e-9)


def _trace_wave_batches(monkeypatch, calls):
    from otter.electronic.continuum import scattering as sc
    for name in ("_numerov_propagate_sqrt_wbase_batch_numba", "_numerov_propagate_sqrt_wbase_suffix_numba"):
        original = getattr(sc, name)
        def traced(*args, _original=original, **kwargs):
            calls.append(len(args[4]))
            return _original(*args, **kwargs)
        monkeypatch.setattr(sc, name, traced)


def test_partial_wave_domain_keeps_inner_density_and_falls_back_if_needed(monkeypatch):
    from otter.electronic.continuum import scattering as sc
    from otter.numerics.grids import create_sqrt_grid

    grid = create_sqrt_grid(rmax=30, N=1600)
    args = (np.zeros_like(grid.r), grid.r, 0., 1., 10., 140, "sqrt", grid.dxi,
            2, .2, None, None, "r", None, 4., None, 12, "auto", .1, False, "free", 1e6)
    calls = []
    _trace_wave_batches(monkeypatch, calls)
    full, _ = sc._scattering_density_and_phase(*args, apply_occ=False)
    limited, _ = sc._scattering_density_and_phase(*args, apply_occ=False, density_rmax=6.)
    # A finite Numerov grid may also trigger the stricter phase-tail guard;
    # either a verified reduction or a complete fallback is legitimate.
    assert calls[1] < calls[0]
    np.testing.assert_allclose(limited[grid.r <= 6], full[grid.r <= 6], rtol=1e-7)
    # Deliberately propose a wrong cutoff: the actual wave-tail guard, not
    # the heuristic turning estimate, must prevent acceptance of lost charge.
    monkeypatch.setattr(sc, "_density_domain_l_cap", lambda *a: 2)
    guarded, _ = sc._scattering_density_and_phase(*args, apply_occ=False, density_rmax=6.)
    assert calls[-2:] == [3, calls[0]-3]
    np.testing.assert_allclose(guarded, full, rtol=1e-11, atol=1e-13)


def test_soft_250_limit_recovers_waves_and_respects_explicit_strategy(monkeypatch):
    from otter.electronic.continuum import scattering as sc
    from otter.numerics.grids import create_sqrt_grid

    grid = create_sqrt_grid(rmax=35, N=1600)
    args = (np.zeros_like(grid.r), grid.r, 0., 1., 50., 360, "sqrt", grid.dxi,
            2, .2, None, None, "r", None, 4., None, 12, "auto", .1, False, "free", 1e6)
    calls = []
    _trace_wave_batches(monkeypatch, calls)
    full, phases = sc._scattering_density_and_phase(*args, apply_occ=False)
    original_count = calls[-1]
    limited, limited_phases = sc._scattering_density_and_phase(
        *args, apply_occ=False, l_max_soft=250,
    )
    # l=0..250 is a trial, not a hard ceiling. High-l density near the
    # boundary forces recovery of the full automatic range in this case.
    assert original_count > 251
    assert calls[-2:] == [251, original_count-251]
    # Scalar suffix and vectorized initial batch differ only in JIT rounding;
    # compare physical amplitudes/phases far below the 1e-7 angular tolerance.
    np.testing.assert_allclose(limited, full, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(np.sin(limited_phases-phases), 0., atol=1e-10)
    # Exercise BOTH recovery levels, including an increment smaller than
    # the eight-channel tail stencil. No channel may be propagated twice.
    monkeypatch.setattr(sc, "_density_domain_l_cap", lambda *a: 252)
    perf = sc._init_scatter_perf_accum()
    recovered, recovered_phases = sc._scattering_density_and_phase(
        *args, apply_occ=False, l_max_soft=250, density_rmax=30., perf_accum=perf,
    )
    assert calls[-3:] == [251, 2, original_count-253]
    np.testing.assert_allclose(recovered, full, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(np.sin(recovered_phases-phases), 0., atol=1e-10)
    assert perf["eval_total_s"] >= sum(perf[k] for k in (
        "plan_s", "propagate_s", "match_s", "accumulate_s",
    ))
    sc._scattering_density_and_phase(
        *args, apply_occ=False, l_max_soft=250, l_cap_strategy="none",
    )
    assert calls[-1] == 361


@pytest.mark.parametrize("rescale_limit", [0., 2., 1e6])
@pytest.mark.parametrize("waves", [np.array([7, 0, 3]), np.arange(65), np.full(8, 12)])
@pytest.mark.parametrize("kernel", ["batch", "suffix"])
def test_batched_wave_rows_preserve_scalar_origin_and_rescaling(rescale_limit, waves, kernel):
    from otter.electronic.continuum import scattering as sc
    from otter.numerics.grids import create_sqrt_grid

    grid = create_sqrt_grid(rmax=20., N=512)
    geom = sc._prepare_numerov_geometry(grid.r, -6*np.exp(-grid.r)/grid.r)
    w_base = geom["r8"]*3. + geom["v_term"]
    # Recovery batches begin at nonzero physical l and can have any length.
    # Identical channels trigger simultaneous rescaling; all rows must still
    # agree with independent scalar propagation of the original recurrence.
    args = (grid.r, geom["r_quarter"], geom["inv_r"], w_base)
    rows = getattr(sc, f"_numerov_propagate_sqrt_wbase_{kernel}_numba")(
        *args, waves, grid.dxi, rescale_limit, float(geom["origin_charge"]),
    )
    assert rows.flags.c_contiguous
    assert np.all(np.isfinite(rows))
    for i, l in enumerate(waves):
        single = sc._numerov_propagate_sqrt_wbase_numba(
            *args, l, grid.dxi, rescale_limit, float(geom["origin_charge"]),
        )
        # Scalar and vectorized JIT arithmetic can round differently; compare
        # against the wave amplitude, not pointwise relative error at its nodes.
        scale = np.max(np.abs(single))
        np.testing.assert_allclose(rows[i]/scale, single/scale, rtol=0., atol=1e-12)


@pytest.mark.parametrize("mode", ["fixed", "neutral"])
def test_both_ks_paths_export_and_share_the_resolved_cutoff(monkeypatch, mode):
    from otter.electronic import ks_dft as ks

    cutoffs = []
    class Continuum:
        def density(self, r, mu, temperature, params):
            cutoffs.append(params["e_max"])
            return np.full_like(r, ks.ideal_unbound_density(mu, temperature))
    monkeypatch.setattr(ks, "_select_continuum_model", lambda _: Continuum())
    def resolve_cutoff(*args, **kwargs):
        # Force the neutral final refresh onto a larger spectral domain.
        return 7.7 + (10*len(cutoffs) if mode == "neutral" else 0.)

    monkeypatch.setattr(ks, "_resolve_iteration_continuum_e_max", resolve_cutoff)
    cfg = ks.KSDTFConfig(Z=1, temperature=.5, mu=0., mu_mode=mode,
        r_ws=1., rmax=4., n_points=48, l_list=np.array([0]), n_states=1,
        continuum_model="ideal", compute_external=True, mu_bounds=(-10., 10.),
        max_iter=1, continuum_params={"e_max":.7})
    state = ks.solve_ks_dft_is(cfg)
    # Neutral-inner may exercise its existing same-iteration cutoff retries.
    # The exported scalar must follow the spectrum actually evaluated last.
    actual = state["cont_e_max_final"]
    assert actual >= 7.7
    assert state["history"][-1]["cont_e_max"] <= actual
    assert cutoffs[-2:] == [actual, actual]
    if mode == "fixed":
        assert actual == 7.7
    else:
        assert actual > state["history"][-1]["cont_e_max"]


def test_external_cutoff_uses_final_state_even_when_history_is_stale():
    from otter.electronic.full_external import _full_continuum_cutoff
    cfg = FullExternalConfig(element="H", temperature_ev=99., rho_g_cc=.946)
    state = {"cont_e_max_final":73.2, "history":[{"cont_e_max":72.8}]}
    assert _full_continuum_cutoff(state) == 73.2
    assert cfg.cont_e_max < 73.2


@pytest.mark.parametrize("state", [
    {"history":[{"cont_e_max":73.2}]},
    {"history":[{"dn_rel":1e-8}], "cont_phase_energy_ha":np.array([.01,40.,73.2])},
])
def test_legacy_external_handoff_retains_its_actual_spectral_cutoff(state):
    from otter.electronic.full_external import _full_continuum_cutoff
    assert _full_continuum_cutoff(state) == 73.2


def test_missing_cutoff_is_not_replaced_by_the_initial_cutoff():
    from otter.electronic.full_external import _full_continuum_cutoff
    with pytest.raises(ValueError, match="final continuum energy cutoff"):
        _full_continuum_cutoff({"history":[{}]})


@pytest.mark.parametrize("cutoff", [0., -1., np.nan, np.inf, "invalid", [73.2, 74.]])
def test_invalid_final_cutoff_is_rejected(cutoff):
    from otter.electronic.full_external import _full_continuum_cutoff
    with pytest.raises(ValueError, match="final continuum energy cutoff"):
        _full_continuum_cutoff({"cont_e_max_final": cutoff})
