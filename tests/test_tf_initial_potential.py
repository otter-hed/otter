"""TF startup must preserve quantum settings and explicit user inputs."""

from dataclasses import asdict

import numpy as np
import pytest

from otter.electronic import full_external as fe


@pytest.mark.parametrize("origin", [0, 16])
def test_tf_preparation_changes_only_initial_potential(monkeypatch, origin):
    cfg = fe.FullExternalConfig('C', 20., 10., initial_potential='tf',
                                cont_origin_points=origin)
    original = asdict(cfg)
    r = np.linspace(.01, 15., 100)
    full, ext = -np.exp(-r)/r, .01*np.exp(-r)
    seen = []
    def solve(config, **kwargs):
        seen.append(config)
        return dict(converged=True, r=r, v_full=full, v_ext=ext)
    monkeypatch.setattr(fe, '_solve_tf_system', solve)
    actual, meta = fe._prepare_qm_initial_potential(cfg)
    assert len(seen) == 1 and seen[0].electronic_model == 'tf'
    assert seen[0].cont_origin_points == 0 and actual.cont_origin_points == origin
    assert not seen[0].save_data and seen[0].scf_convergence_steps == 1
    assert actual.electronic_model == 'qm' and actual.scf_convergence_steps == 3
    assert asdict(cfg) == original
    changed = {key for key in original if key not in (
        'v_full_init', 'v_ext_init', 'v_full_init_r', 'v_ext_init_r')
        and asdict(actual)[key] != original[key]}
    assert not changed
    np.testing.assert_array_equal(actual.v_full_init, full)
    np.testing.assert_array_equal(actual.v_ext_init, ext)
    assert meta['model'] == 'tf' and meta['converged']
    assert meta['seconds'] >= 0


@pytest.mark.parametrize('mode', ['coulomb', 'potential', 'full_result'])
def test_existing_initial_data_never_runs_tf(monkeypatch, mode):
    options = dict(initial_potential='tf')
    if mode == 'coulomb':
        options['initial_potential'] = 'coulomb'
    elif mode == 'potential':
        options['v_full_init'] = np.arange(10.)
    else:
        options['full_result_init'] = {'mu': 0.}
    cfg = fe.FullExternalConfig('H', 20., 10., **options)
    def fail(config, **kwargs):
        pytest.fail('Explicit starting information must not be replaced.')
    monkeypatch.setattr(fe, '_solve_tf_system', fail)
    actual, meta = fe._prepare_qm_initial_potential(cfg)
    assert actual is cfg and meta['seconds'] == 0


def test_explicit_external_potential_takes_precedence(monkeypatch):
    ext = np.arange(20.)
    cfg = fe.FullExternalConfig('H', 20., 10., initial_potential='tf',
                                v_ext_init=ext)
    monkeypatch.setattr(fe, '_solve_tf_system', lambda cfg, **kwargs: dict(
        converged=True, r=np.arange(20.), v_full=ext+1, v_ext=ext-1))
    actual, _ = fe._prepare_qm_initial_potential(cfg)
    assert actual.v_ext_init is ext


def test_failed_tf_initializer_is_reported(monkeypatch):
    cfg = fe.FullExternalConfig('H', 20., 10., initial_potential='tf')
    monkeypatch.setattr(fe, '_solve_tf_system',
                        lambda cfg, **kwargs: dict(converged=False))
    with pytest.raises(RuntimeError, match='TF initial potential'):
        fe._prepare_qm_initial_potential(cfg)


def test_quantum_startup_defaults_to_tf_and_accepts_explicit_coulomb():
    cfg = fe.FullExternalConfig('C', 20., 10., 'qm', 'dirac')
    assert cfg.initial_potential == 'tf'
    assert cfg.ext_initial_potential == 'zero'
    external_tf = fe.FullExternalConfig('C', 20., 10., ext_initial_potential=' TF ')
    assert external_tf.ext_initial_potential == 'tf'
    with pytest.raises(ValueError, match='ext_initial_potential'):
        fe.FullExternalConfig('C', 20., 10., ext_initial_potential='coulomb')
    assert cfg.stage1_max_iter == 5
    assert fe.FullExternalConfig('C', 20., 10., initial_potential='coulomb').initial_potential == 'coulomb'
    with pytest.raises(ValueError, match='initial_potential'):
        fe.FullExternalConfig('C', 20., 10., initial_potential='unknown')


def test_full_only_tf_preparation_does_not_request_external(monkeypatch):
    cfg = fe.FullExternalConfig("C", 20., 10., initial_potential="tf",
                                run_mode="full", ext_initial_potential="tf")
    r = np.linspace(.01, 10., 30)

    def solve(config, **kwargs):
        assert config.run_mode == "full"
        return dict(converged=True, r=r, v_full=-1/r)

    monkeypatch.setattr(fe, "_solve_tf_system", solve)
    actual, meta = fe._prepare_qm_initial_potential(cfg)
    assert actual.run_mode == "full" and actual.v_ext_init is None
    assert meta["model"] == "tf"


def test_small_quantum_grid_keeps_native_profiles_on_their_radii(monkeypatch):
    size = 48
    cfg = fe.FullExternalConfig("H", 20., 50., n_points=size,
                                v_corr_full=np.zeros(size))
    _, rws = fe._resolve_species_geometry(cfg, atomic_weight=fe.element_info("H").atomic_mass)
    quantum_r = fe._target_radial_grid(
        rmax=fe._resolve_outer_geometry(cfg, r_ws=rws)["rmax"], n_points=size)
    def seed(options, **kwargs):
        assert options.n_points == 64
        np.testing.assert_array_equal(options.v_corr_full_r, quantum_r)
        r = fe._target_radial_grid(rmax=cfg.rmax_mult*rws, n_points=64)
        return dict(converged=True, r=r, v_full=-1/r, v_ext=np.zeros_like(r))
    monkeypatch.setattr(fe, "_solve_tf_system", seed)
    prepared, meta = fe._prepare_qm_initial_potential(cfg)
    assert prepared.n_points == size and meta["model"] == "tf"
    assert cfg.v_corr_full_r is None


def test_external_tf_uses_the_converged_seed_when_a_tf_guess_is_supplied(monkeypatch):
    radii = np.linspace(.1, 3., 10)
    guess = np.ones_like(radii)
    screened = np.exp(-radii)
    cfg = fe.FullExternalConfig("H", 20., 1., ext_initial_potential="tf",
                                v_ext_init=guess, v_ext_init_r=radii)

    def solve(config, **kwargs):
        np.testing.assert_array_equal(config.v_ext_init, guess)
        return dict(converged=True, r=radii, v_full=-1/radii, v_ext=screened)

    monkeypatch.setattr(fe, "_solve_tf_system", solve)
    actual, _ = fe._prepare_qm_initial_potential(cfg)
    np.testing.assert_array_equal(actual.v_ext_init, screened)
    np.testing.assert_array_equal(cfg.v_ext_init, guess)


@pytest.mark.parametrize(("model", "uniform"), [
    ("pbe", True),
    ("libxc:gga_x_pbe+gga_c_pbe", True),
    ("libxc:gga_c_pbe+gga_x_pbe", True),
    ("libxc:gga_x_pbe", False),
    ("lda_pw", False),
    ("dirac", False),
])
def test_pbe_local_limit_only_applies_to_the_quantum_seed(monkeypatch, model, uniform):
    from otter.electronic import thomas_fermi as tf

    r = np.linspace(.1, 3., 64)
    seen = []

    def solve(config):
        seen.append((config.xc_model, config._uniform_seed_xc))
        return dict(converged=True, r=r, v_full=-1/r, v_ext=np.zeros_like(r))

    monkeypatch.setattr(tf, "solve_thomas_fermi_full_then_external", solve)
    cfg = fe.FullExternalConfig("Al", 1., 4.712, xc_model=model)
    qm, info = fe._prepare_qm_initial_potential(cfg)
    assert qm.xc_model == model
    assert (info.get("xc_evaluation") == "pbe_zero_gradient") == uniform
    standalone = fe.FullExternalConfig("Al", 1., 4.712, electronic_model="tf", xc_model=model)
    fe.solve_full_then_external(standalone)
    assert seen == [(model, uniform), (model, False)]
