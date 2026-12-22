"""Ordinary gallery inputs inherit numerical defaults from Otter itself."""
from dataclasses import asdict
import ast
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from otter import Plasma
from otter.electronic import FullExternalConfig
from otter.experimental import SCFeedbackConfig

ROOT = Path(__file__).resolve().parents[1]


def load(path, monkeypatch):
    spec = importlib.util.spec_from_file_location("defaults_" + Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def calculation_config(page, monkeypatch, *args, **kwargs):
    if hasattr(page, "make_plasma"):
        return page.make_plasma(*args, **kwargs)
    calls = []

    def capture(config):
        calls.append(config)
        raise StopIteration

    monkeypatch.setattr(Plasma, "solve", capture)
    entry = next((getattr(page, name) for name in ("solve_model", "solve_temperature", "solve_state", "solve_case")
                  if hasattr(page, name)), page.main)
    with pytest.raises(StopIteration):
        entry(*args, **kwargs)
    return calls[0]


CASES = (
    ("examples/single_species_workflow.py", (), {}),
    ("examples/mixture_workflow.py", (), {}),
    ("examples/bound_orbitals.py", (), {}),
    ("examples/runners/plot_al_full_workflow.py", (), {}),
    ("examples/runners/plot_al_qm_tf.py", (15., "qm"), {}),
    ("examples/runners/plot_al_is_sc_comparison.py", (), {}),
    ("examples/runners/plot_al_rayleigh_weight.py", (), {}),
    ("examples/runners/plot_ch136_mixture_workflow.py", (), {}),
    ("examples/runners/plot_carbon_lfc_sensitivity.py", (2.,), {}),
    ("benchmarks/runners/gallery/plot_argha_roy_carbon_sii.py",
     ({"state_id": "carbon", "element": "C", "te_ev": 30., "ti_ev": 30., "rho_g_cc": 3.51},), {}),
    ("benchmarks/runners/gallery/plot_ion_structure_library.py",
     ({"element": "C", "te_ev": 50., "rho_g_cc": 20.},), {"ion_temperature_ev": 50.}),
    ("benchmarks/runners/gallery/plot_johnson_et_al_2025_two_temperature_al.py", ({"te_ev": 30.},), {}),
    ("benchmarks/runners/gallery/plot_schorner_et_al_2022_al_sii.py",
     ({"te_ev": 5., "ti_ev": 5., "rho_g_cc": 8.1}, {"xc_model": "pbe"}), {}),
    ("benchmarks/runners/gallery/plot_starrett_et_al_2014_mixtures_fig3.py", (5., 100), {}),
    ("benchmarks/runners/gallery/plot_starrett_single_species_2013_2014.py",
     ({"element": "C", "model": "qm", "te_ev": 64.64, "ti_ev": 64.64, "rho_g_cc": 12.64},), {}),
    ("benchmarks/runners/gallery/plot_starrett_saumon_2013_electronic.py",
     ({"element": "Al", "electronic_model": "qm", "temperature_ev": 15., "rho_g_cc": 2.7},), {}),
)


@pytest.mark.parametrize("path,args,kwargs", CASES, ids=[Path(c[0]).stem for c in CASES])
def test_public_workflows_do_not_force_electronic_or_iteration_overrides(path, args, kwargs, monkeypatch):
    cfg = calculation_config(load(path, monkeypatch), monkeypatch, *args, **kwargs)
    assert cfg.aa_overrides == {}
    for key in ("root_maxfev", "root_brent_maxiter", "hnc_max_iter", "qoz_linear_n_points"):
        assert getattr(cfg, key) == Plasma.__dataclass_fields__[key].default
    assert not cfg.allow_unconverged_aa and not cfg.allow_unconverged_root


@pytest.mark.parametrize("path,args,kwargs", CASES, ids=[Path(c[0]).stem for c in CASES])
def test_user_overrides_reach_the_workflow(path, args, kwargs, monkeypatch):
    page = load(path, monkeypatch)
    changes = {"hnc_max_iter": 321, "aa_overrides": {"ext_initial_potential": "tf"}}
    if hasattr(page, "over_write"):
        monkeypatch.setattr(page, "over_write", page.over_write | changes)
    else:
        kwargs = kwargs | changes
    config = calculation_config(page, monkeypatch, *args, **kwargs)
    assert config.hnc_max_iter == 321
    assert config.aa_overrides["ext_initial_potential"] == "tf"


def test_al_recomputation_and_public_page_use_the_same_configuration(monkeypatch):
    runner = load("benchmarks/runners/regenerate_al_full_workflow.py", monkeypatch)
    page = load("examples/runners/plot_al_full_workflow.py", monkeypatch)
    assert asdict(runner._configuration()) == asdict(calculation_config(page, monkeypatch))
    assert asdict(calculation_config(page, monkeypatch)) == asdict(Plasma(
        formula="Al", rho_g_cc=8.1, Te_ev=1.0, Ti_ev=1.0,
    ))


def test_carbon_scan_uses_default_numerics_and_changes_cache_fingerprint(monkeypatch):
    page = load("benchmarks/runners/regenerate_carbon_ionization_levels.py", monkeypatch)
    expected = FullExternalConfig(element="C", temperature_ev=100., rho_g_cc=5.2, run_mode="full")
    assert asdict(page._configuration(5.2)) == asdict(expected)
    before = page._calculation_fingerprint()
    original = page._configuration
    def changed(rho):
        cfg = original(rho)
        cfg.bound_zero_tail_refine = True
        return cfg
    monkeypatch.setattr(page, "_configuration", changed)
    page._calculation_fingerprint.cache_clear()
    assert page._calculation_fingerprint() != before


def test_hot_fe_retains_necessary_mu_bracket_not_qm_refinement(monkeypatch):
    page = load("benchmarks/runners/gallery/plot_starrett_saumon_2013_electronic.py", monkeypatch)
    cfg = page.make_plasma(
        dict(element="Fe", electronic_model="tf", temperature_ev=5000., rho_g_cc=34.37)
    )
    assert cfg.aa_overrides == {"mu_bounds": (-2000., 200.)}


@pytest.mark.parametrize("refined", [False, True])
def test_manifest_distinguishes_requested_defaults_from_actual_recovery(refined, tmp_path, monkeypatch):
    runner = load("benchmarks/runners/regenerate_al_full_workflow.py", monkeypatch)
    output = tmp_path / "state.npz"
    output.write_bytes(b"synthetic checksum input")
    cfg = runner._configuration()
    wf = {"configuration": asdict(cfg), "electronic": {"result": {"meta": {
        "bound_zero_tail_refine": refined, "bound_zero_tail_scan_points": 64 if refined else 24,
        "b3_tail_target": "full", "cont_rmax_mult": 15. if refined else 7.,
        "bound_zero_tail_matched_energy_ha": float("nan"),
    }}}}
    manifest = runner._candidate_manifest(output, worktree_status="", workflow=wf)
    assert manifest["configuration"] == asdict(cfg)
    assert manifest["configuration"]["aa_overrides"] == {}
    assert manifest["aa_final_settings"]["bound_zero_tail_refine"] is refined
    json.dumps(manifest, allow_nan=False)


def test_shared_and_public_library_factories_agree(monkeypatch):
    runner = load("benchmarks/runners/regenerate_ion_structure_library.py", monkeypatch)
    page = load("benchmarks/runners/gallery/plot_ion_structure_library.py", monkeypatch)
    for bridge in ("none", "rosenfeld_ashcroft"):
        state = dict(element="Be", te_ev=13., ti_ev=13., rho_g_cc=5.544)
        assert asdict(runner._configuration(state, bridge_model=bridge)) == asdict(
            page.make_plasma(state, ion_temperature_ev=13., bridge_model=bridge))


def test_lfc_public_and_runner_factories_agree(monkeypatch):
    runner = load("benchmarks/runners/regenerate_carbon_lfc_sensitivity.py", monkeypatch)
    page = load("examples/runners/plot_carbon_lfc_sensitivity.py", monkeypatch)
    configs = []
    def electronic(config):
        configs.append(config)
        aa = {"stage2_converged": True, "ext_status": {"converged": True}}
        return {"electronic": {"kind": "single_species", "species": [{"result": aa}]}}

    def ionic(config, electronic):
        configs.append(config)
        if len(configs) == 1 + len(page.LFC_MODELS):
            raise StopIteration
        return {"ion": {"hnc_converged": True}}

    monkeypatch.setattr(Plasma, "solve", electronic)
    monkeypatch.setattr(Plasma, "solve_from_electronic", ionic)
    for temperature in page.TE_VALUES_EV:
        configs.clear()
        with pytest.raises(StopIteration):
            page.solve_temperature(temperature)
        for cfg in configs:
            expected = runner._configuration(temperature, ion_temperature_ev=cfg.Ti_ev,
                                             lfc_model=cfg.qoz_response_lfc_model)
            assert asdict(cfg) == asdict(expected)
        assert [c.qoz_response_lfc_model for c in configs[1:]] == list(page.LFC_MODELS)


@pytest.mark.parametrize("path,args,kwargs", (
    ("examples/runners/plot_al_qm_tf.py", (10., "qm"), {"ion_temperature_ev": 2.}),
    ("benchmarks/runners/gallery/plot_argha_roy_carbon_sii.py",
     ({"element": "C", "rho_g_cc": 3.5, "te_ev": 10., "ti_ev": 2.},), {}),
    ("benchmarks/runners/gallery/plot_starrett_single_species_2013_2014.py",
     ({"element": "H", "model": "qm", "rho_g_cc": 80., "te_ev": 10., "ti_ev": 2.},), {}),
))
def test_ionic_runner_accepts_distinct_temperatures(path, args, kwargs, monkeypatch):
    cfg = calculation_config(load(path, monkeypatch), monkeypatch, *args, **kwargs)
    assert (cfg.Te_ev, cfg.Ti_ev) == (10., 2.)


def test_mixture_temperature_scan_converts_both_temperatures(monkeypatch):
    page = load("benchmarks/runners/gallery/plot_starrett_et_al_2014_mixtures_fig3.py", monkeypatch)
    cfg = calculation_config(page, monkeypatch, 2.94, 100., ion_temperature_kk=20.)
    assert cfg.Te_ev == pytest.approx(100000. * page.KELVIN_TO_EV)
    assert cfg.Ti_ev == pytest.approx(20000. * page.KELVIN_TO_EV)


@pytest.mark.parametrize("name", ["single_species_workflow", "mixture_workflow", "bound_orbitals"])
def test_standalone_ionic_input_reaches_workflow(name, monkeypatch):
    page = load(f"examples/{name}.py", monkeypatch)
    monkeypatch.setattr(page, "TI_EV", 2.)
    cfg = calculation_config(page, monkeypatch)
    assert (cfg.Te_ev, cfg.Ti_ev) == (page.TE_EV, 2.)
    if name == "single_species_workflow":
        assert cfg.save_state_path.name == "al_rho8p1_Te15_Ti2_state.npz"
    elif name == "mixture_workflow":
        assert cfg.formula == "C10H8O4" and cfg.electronic_model == "tf"


def test_example_call_overrides_take_precedence(monkeypatch, tmp_path):
    page = load("examples/single_species_workflow.py", monkeypatch)
    path = tmp_path / "custom.npz"
    monkeypatch.setattr(page, "over_write", {"save_state_npz": False, "hnc_tol": 2e-5})
    plasma = calculation_config(
        page, monkeypatch, save_state_npz=True, save_state_path=path
    )
    assert plasma.save_state_path == path and plasma.save_state_npz
    assert plasma.hnc_tol == 2e-5


def test_continuum_wave_overrides_reach_full_solver(monkeypatch):
    page = load("examples/continuum_wave.py", monkeypatch)
    monkeypatch.setitem(page.over_write, "cont_e_tol", 0.001)
    configs = []
    def capture(config):
        configs.append(config)
        raise StopIteration
    monkeypatch.setattr(page, "solve_full_only", capture)
    with pytest.raises(StopIteration):
        page.main()
    assert configs[0].cont_e_tol == 0.001


def test_wunsch_md_controls_reach_lammps(tmp_path, monkeypatch):
    import numpy as np
    from otter.ionic import md

    page = load("benchmarks/runners/gallery/plot_ion_structure_library.py", monkeypatch)
    settings = page.MD_SETTINGS | {"atoms": 108, "mpi_processes": 2, "k_max_angstrom_inv": 8.}
    ion = {"n_i": 0.06, "zbar_partition": 2., "r": np.array([1., 2.]), "vii_r": np.array([1., 0.])}
    calls = []

    def capture(config, pairs):
        calls.append(config)
        raise StopIteration

    monkeypatch.setattr(md, "run_otter_lammps_md", capture)
    with pytest.raises(StopIteration):
        page.add_wunsch_md({"ti_ev": 3.}, {"ion": ion}, tmp_path, **settings)
    config, = calls
    assert (config.species[0].count, config.mpi_processes, config.k_max_angstrom_inv) == (108, 2, 8.)
    assert config.ion_temperature_ev == 3.
    assert not config.reuse_completed


def test_new_ion_structure_state_plots_its_own_curves(tmp_path, monkeypatch):
    import numpy as np
    page = load("benchmarks/runners/gallery/plot_ion_structure_library.py", monkeypatch)
    state = dict(element="H", rho_g_cc=80., te_ev=5., ti_ev=2., k_bohr_inv=[1., 2.],
                 sii_k=[0.6, 1.], r_bohr=[1., 2.], gii_r=[0.4, 1.])
    curves = []
    def capture(figure, path, **kwargs):
        axis = figure.axes[0]
        assert "Ti=2" in axis.get_title()
        assert not axis.collections
        curves.append(axis.lines[0].get_ydata())
        page.plt.close(figure)
    monkeypatch.setattr(page, "save_figure", capture)
    monkeypatch.setattr(page.plt, "show", lambda: None)
    page.plot_results({"h_rho80_te5_ti2": state})
    np.testing.assert_array_equal(curves, [state["sii_k"], state["gii_r"]])


def test_no_literal_default_values_are_repeated_in_config_calls():
    classes = {cls.__name__: cls for cls in (
        FullExternalConfig, Plasma, SCFeedbackConfig)}
    for directory in ("examples", "examples/runners", "benchmarks/runners/gallery", "benchmarks/runners"):
        for path in (ROOT / directory).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
                    if any(isinstance(name, ast.Name) and name.id == "over_write" for name in node.targets):
                        overrides = ast.literal_eval(node.value)
                        assert isinstance(overrides, dict), path
                        for key, value in overrides.items():
                            field = Plasma.__dataclass_fields__.get(key)
                            if field is not None:
                                assert value != field.default, (path, key)
                if not isinstance(node, ast.Call):
                    continue
                cls = classes.get(ast.unparse(node.func).split(".")[-1])
                if cls is None:
                    continue
                if cls is Plasma:
                    assert ast.unparse(node.func) == "otter.Plasma", path
                    assert not node.args, path
                for kw in node.keywords:
                    field = cls.__dataclass_fields__.get(kw.arg)
                    if field is None or field.default is dataclasses.MISSING:
                        continue
                    try:
                        value = ast.literal_eval(kw.value)
                    except (ValueError, TypeError):
                        # User-input variables and model-sweep arguments are
                        # controls, not hardcoded copies of library defaults.
                        continue
                    assert value != field.default, (path, kw.lineno, kw.arg)
