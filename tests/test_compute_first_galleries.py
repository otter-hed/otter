"""Public pages must calculate without any distributed numerical archive."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted((ROOT / "examples/runners").glob("plot_*.py")) + sorted(
    (ROOT / "benchmarks/runners/gallery").glob("plot_*.py"))


def load(path, monkeypatch):
    name = "compute_first_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_import_does_not_read_npz_and_defaults_calculate(path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Import must not load numerical archives or run a solver")
    monkeypatch.setattr(np, "load", forbidden)
    import otter
    import otter.electronic
    monkeypatch.setattr(otter, "solve_plasma_workflow", forbidden)
    monkeypatch.setattr(otter.electronic, "solve_full_only", forbidden)
    module = load(path, monkeypatch)
    assert callable(module.main)
    for name in ("USE_PRECOMPUTED_DATA", "RECOMPUTE_WITH_OTTER", "USE_RECOMPUTED_CANDIDATES",
                 "load_precomputed_states", "load_recomputed_candidates", "load_baseline"):
        assert not hasattr(module, name), (path, name)
    assert len(module.__doc__.splitlines()) == 1
    functions = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)]
    assert functions[0].name == 'main'


@pytest.mark.parametrize("relative,entry", [
    ("examples/runners/plot_al_is_sc_comparison.py", "recompute_state"),
    ("examples/runners/plot_al_qm_tf.py", "solve_all_states"),
    ("examples/runners/plot_carbon_lfc_sensitivity.py", "solve_all_states"),
    ("benchmarks/runners/gallery/plot_argha_roy_carbon_sii.py", "solve_all_states"),
    ("benchmarks/runners/gallery/plot_ion_structure_library.py", "solve_all_states"),
    ("benchmarks/runners/gallery/plot_johnson_et_al_2025_two_temperature_al.py", "solve_all_states"),
    ("benchmarks/runners/gallery/plot_schorner_et_al_2022_al_sii.py", "solve_all_states"),
    ("benchmarks/runners/gallery/plot_starrett_et_al_2014_mixtures_fig3.py", "solve_all_states"),
    ("benchmarks/runners/gallery/plot_starrett_single_species_2013_2014.py", "solve_selected_states"),
])
def test_gallery_propagates_solver_failure_even_when_old_results_are_requested(relative, entry, monkeypatch):
    monkeypatch.setenv("OTTER_USE_JOHNSON_CANDIDATES", "1")
    page = load(ROOT / relative, monkeypatch)
    def failed(*args, **kwargs):
        raise RuntimeError("fresh calculation failed")
    monkeypatch.setattr(page, entry, failed)
    monkeypatch.setattr(page, "plot_results", lambda *args: pytest.fail("Plotted a failed solve"))
    monkeypatch.setattr(np, "load", lambda *args, **kw: pytest.fail("Unexpected cached result"))
    with pytest.raises(RuntimeError, match="fresh calculation failed"):
        page.main()


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_gallery_leaves_thread_limits_to_the_caller(path, monkeypatch):
    import os
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    load(path, monkeypatch)
    assert all(key not in os.environ for key in keys)


def test_recorded_assets_are_complete_and_checksummed():
    root = ROOT / "docs/source/_static/gallery_results"
    manifest = json.loads((root / "manifest.json").read_text())
    assert set(manifest) == {p.relative_to(ROOT).as_posix() for p in PAGES}
    for source, entry in manifest.items():
        assert hashlib.sha256((ROOT / source).read_bytes()).hexdigest() == entry["rendering_source_sha256"]
        directory = root / Path(source).stem
        assert {p.name for p in directory.glob('figure_*.svg')} == {
            name for name in entry['figures'] if name.endswith('.svg')
        }
        assert hashlib.sha256((directory / "results.rst").read_bytes()).hexdigest() == entry["results_sha256"]
        for name, digest in entry["figures"].items():
            assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest


def test_al_slide_exports_are_opt_in_and_not_recorded(monkeypatch):
    path = ROOT / 'examples/runners/plot_al_full_workflow.py'
    module = load(path, monkeypatch)
    import inspect
    assert inspect.signature(module.main).parameters["export_slide_figures"].default is False
    tree = ast.parse(path.read_text())
    slide_block = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                       and isinstance(node.test, ast.Name)
                       and node.test.id == 'export_slide_figures')
    def saves(node):
        return [item for item in ast.walk(node) if isinstance(item, ast.Call)
                and isinstance(item.func, ast.Name) and item.func.id == 'save_figure']
    assert len(saves(tree)) - len(saves(slide_block)) == 5
    assert len(saves(slide_block)) == 3
    recorded = ROOT / 'docs/source/_static/gallery_results/plot_al_full_workflow'
    assert len(list(recorded.glob('figure_*.svg'))) == 5
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == 'plot_bound_orbitals' for node in ast.walk(tree))


def test_ch136_documents_the_screening_cloud_workflow(monkeypatch):
    page = (ROOT / 'docs/examples/plot_ch136_mixture_workflow.rst').read_text()
    steps = [r'\mathrm{AA}', r'n_{\rm C}^{\rm scr}(k)',
             r'n_{\rm H}^{\rm scr}(k)', r'V_{ab}(k)', r'\mathrm{QOZ/HNC}',
             r'g_{ab}(r)', r'S_{ab}(k)']
    positions = [page.index(step) for step in steps]
    assert positions == sorted(positions)


def test_docs_never_execute_expensive_gallery_code():
    tree = ast.parse((ROOT / "docs/source/conf.py").read_text())
    setting = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "sphinx_gallery_conf" for t in node.targets))
    values = dict((k.value, v) for k, v in zip(setting.keys, setting.values))
    assert ast.literal_eval(values["plot_gallery"]) is False


def test_carbon_fresh_default_does_not_reuse_old_points(monkeypatch):
    module = load(ROOT / "benchmarks/runners/regenerate_carbon_ionization_levels.py", monkeypatch)
    assert not module.RESUME_LOCAL_RESULTS
    assert not module.REUSE_ACCEPTED_POINTS_WHEN_RECOMPUTING


def test_gallery_links_to_the_otter_carbon_density_scan():
    page = ROOT / "examples/runners/README.rst"
    assert "/gen_examples/plot_carbon_ionization_levels" in page.read_text()


def test_carbon_ionization_and_levels_use_the_same_solve(monkeypatch):
    from otter.numerics.constants import HA_TO_EV

    name = "plot_carbon_ionization_levels"
    page = load(ROOT / f"examples/runners/{name}.py", monkeypatch)
    monkeypatch.setattr(page, "RHO_VALUES_G_CC", (1.0, 2.0))
    calls = []

    def solve(config):
        calls.append(config.rho_g_cc)
        return dict(stage2_converged=True, zbar=4.0, zstar=3.9, mu=config.rho_g_cc - 1.5,
                    bound_energy_cut_ha=-0.1, bound_l_list=np.array([1., 0.]),
                    bound_energy_ha=np.array([[-0.2, 0.1], [-2.0, -0.1]]),
                    bound_q_ion_ws=np.array([[0.2, np.nan], [1.8, np.nan]]),
                    dos_cont_ws_energy_ha=np.array([0.01, 1., 2.]) * config.rho_g_cc,
                    dos_cont_ws=np.array([0.05, 0.1, 0.4]) * config.rho_g_cc,
                    threshold_state_status="resolved" if config.rho_g_cc == 1 else "marginal")

    monkeypatch.setattr(page, "solve_full_only", solve)
    figures = []
    monkeypatch.setattr(page, "save_figure", lambda fig, path, **kwargs: figures.append(fig))
    monkeypatch.setattr(page.plt, "show", lambda: None)
    page.main()
    try:
        assert calls == [1.0, 2.0]
        ionization, levels, dos = figures
        continuum = dos.axes[0]
        np.testing.assert_array_equal(
            [fig.get_size_inches() for fig in figures], [(5.1, 3.25), (5.1, 4.2), (5.1, 3.25)],
        )
        assert [line.get_label() for line in ionization.axes[0].lines] == [
            r"$\overline{Z}$", r"$Z^*$",
        ]
        assert continuum.get_ylim()[0] == page.DOS_Y_MIN
        assert continuum.get_xlim() == (1e-4, 100.)
        assert continuum.get_xscale() == "log"
        assert continuum.get_yscale() == "log"
        np.testing.assert_array_equal(continuum.lines[0].get_xdata(), [0.01, 1., 2.])
        np.testing.assert_array_equal(continuum.lines[0].get_ydata(), [0.05, 0.1, 0.4])
        np.testing.assert_array_equal(continuum.lines[1].get_xdata(), [0.02, 2., 4.])
        np.testing.assert_array_equal(continuum.lines[1].get_ydata(), [0.1, 0.2, 0.8])
        mu_axis = ionization.axes[1]
        assert mu_axis.get_shared_x_axes().joined(ionization.axes[0], mu_axis)
        assert mu_axis.yaxis.get_label_position() == "right"
        np.testing.assert_array_equal(mu_axis.lines[0].get_xdata(), calls)
        np.testing.assert_array_equal(mu_axis.lines[0].get_ydata(), [-0.5, 0.5])
        assert mu_axis.get_ylabel() == r"$\mu$ [Ha]"
        assert ionization.axes[0].get_ylabel() == "Mean ionization"
        core, outer, _, outer_charge = levels.axes
        assert core.get_shared_x_axes().joined(core, outer)
        assert core.get_position().y0 > outer.get_position().y0
        np.testing.assert_allclose(core.lines[0].get_ydata(), [-1.9 * HA_TO_EV] * 2)
        assert outer.lines[0].get_label() == "2p"
        np.testing.assert_allclose(outer.lines[0].get_ydata(), [-0.1 * HA_TO_EV, np.nan])
        np.testing.assert_allclose(outer_charge.lines[0].get_ydata(), [0.2, 0.2])
        captions = (ROOT / "docs/source/_static/gallery_results" / name / "results.rst").read_text()
        assert [captions.index(f"figure_{i:03}.svg") for i in (1, 2, 3)] == sorted(
            captions.index(f"figure_{i:03}.svg") for i in range(1, 4)
        )
    finally:
        for fig in figures:
            page.plt.close(fig)


def test_be_passes_physical_inputs_directly_to_full_aa(monkeypatch):
    page = load(ROOT / "benchmarks/runners/gallery/plot_doppner_2023_be_ionization.py", monkeypatch)
    calls = []

    def solve(config):
        calls.append(config)
        return dict(stage2_converged=True, zbar=2.7, zstar=2.4, mu=-1.0,
                    threshold_state_status="resolved")

    monkeypatch.setattr(page, "RHO_VALUES_G_CC", (1., 3.))
    monkeypatch.setattr(page, "TE_VALUES_EV", (50.,))
    monkeypatch.setattr(page, "solve_full_only", solve)
    result = {}
    monkeypatch.setattr(page, "show_results", lambda data, **kw: result.update(data))
    page.main(n_points=512)
    assert [(c.element, c.rho_g_cc, c.temperature_ev, c.n_points, c.run_mode) for c in calls] == [
        ("Be", 1., 50., 512, "full"), ("Be", 3., 50., 512, "full")]
    np.testing.assert_array_equal(result["zstar"], [2.4, 2.4])


def test_ch2_passes_only_requested_md_and_solver_options(monkeypatch, tmp_path):
    page = load(ROOT / "benchmarks/runners/gallery/plot_ch2_hnc_md.py", monkeypatch)
    monkeypatch.setattr(page, "RUN_MD", False)
    monkeypatch.setenv("OTTER_CH2_OUTPUT_DIR", str(tmp_path))
    settings = []
    def capture(controls, **over_write):
        settings.append((controls, over_write))
    monkeypatch.setattr(page, "calculate_cases", capture)
    page.main()
    page.main(md={"timestep_fs": 0.005}, hnc_tol=5e-5)
    assert settings == [(page.MD_SETTINGS, {}),
                        (page.MD_SETTINGS | {"timestep_fs": 0.005}, {"hnc_tol": 5e-5})]


def test_ch2_calculation_failure_cannot_plot_an_old_output(monkeypatch, tmp_path):
    page = load(ROOT / "benchmarks/runners/gallery/plot_ch2_hnc_md.py", monkeypatch)
    monkeypatch.setattr(page, "CASE_DIR", tmp_path)
    (tmp_path / "comparison.npz").write_bytes(b"old result")
    def failed(*args, **kwargs):
        raise RuntimeError("fresh solve failed")
    monkeypatch.setattr(page, "calculate_cases", failed)
    monkeypatch.setattr(page, "collect_results", lambda *args: pytest.fail("Used a stale result"))
    monkeypatch.setattr(page, "plot_results", lambda *args: pytest.fail("Plotted a failed solve"))
    with pytest.raises(RuntimeError, match="fresh solve failed"):
        page.main()


def test_public_ch2_driver_has_no_private_cache_dependency(monkeypatch):
    module = load(ROOT / "benchmarks/runners/gallery/plot_ch2_hnc_md.py", monkeypatch)
    assert module.TE_VALUES_EV == (9., 29., 99.)
    assert module.RUN_MD and not hasattr(module, "_completed_case")
    assert module.REQUIRE_ALL_CASES
    source = Path(module.__file__).read_text()
    assert "applications/" not in source
    assert "baselines/" not in source
    assert "pickle.load" not in source
    assert "reuse_completed=False" in source


def test_johnson_md_uses_the_workflow_potential_and_ion_temperature(tmp_path, monkeypatch):
    page = load(ROOT / "benchmarks/runners/gallery/plot_johnson_et_al_2025_two_temperature_al.py", monkeypatch)
    from otter.numerics.constants import BOHR_TO_ANGSTROM, EV_TO_KELVIN
    radius = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    workflow = {
        "species_symbols": ["Al"], "temperature_ev": 10., "ion_temperature_ev": 2.,
        "configuration": {"state_r_max_bohr": 0.7},
        "ion": {"r": radius, "vii_r": np.exp(-radius), "n_i": 0.009, "zbar_partition": 3.},
    }
    def run(command, **kwargs):
        assert kwargs["check"] and kwargs["cwd"] == tmp_path
        assert command[:4] == ["mpirun", "-np", "2", "lmp"]
        deck = (tmp_path / "in.rdf").read_text()
        assert f"all nvt temp {2 * EV_TO_KELVIN:.8f}" in deck
        assert "all nve" in deck and "mass            1 26.9815385000" in deck
        table = np.loadtxt(tmp_path / "pair.table", skiprows=5)
        np.testing.assert_allclose(table[:, 1], radius[:4] * BOHR_TO_ANGSTROM)
        (tmp_path / "rdf_blocks.dat").write_text(
            "50 2\n1 .25 0.1 0\n2 .50 1.0 0\n100 2\n1 .25 0.3 0\n2 .50 1.4 0\n"
        )
        header = "Step Temp PotEng KinEng TotEng Press Density\n"
        (tmp_path / "log.lammps").write_text(
            "LAMMPS benchmark\n" + header + "0 1 -2 1 -1 0 1\nLoop time\n"
            + header + "0 10 -2 1 -1 0 1\n100 12 -2 1 -1 0 1\nLoop time\n"
        )
    monkeypatch.setattr(page.subprocess, "run", run)
    result = page.sample_rdf(workflow, tmp_path, **(page.MD_SETTINGS | {"mpi_processes": 2}))
    np.testing.assert_allclose(result["md_gii_r"], [.2, 1.2])
    np.testing.assert_allclose(result["md_gii_block_sem"], [.1, .2])
    assert result["md_rdf_blocks"] == 2 and result["md_atoms"] == 2048


def test_schorner_fresh_potential_does_not_reuse_an_old_md_log(tmp_path, monkeypatch):
    page = load(ROOT / "benchmarks/runners/gallery/plot_schorner_et_al_2022_al_sii.py", monkeypatch)
    module = page
    monkeypatch.setattr(module, "CANDIDATE_DIR", tmp_path)
    monkeypatch.setattr(module.shutil, "which", lambda value: value)
    workdir = tmp_path / "md_work" / "new_state"
    workdir.mkdir(parents=True)
    for name in ("rdf_blocks.dat", "trajectory.lammpstrj", "log.lammps"):
        (workdir / name).write_text("Loop time from an earlier potential\n")
    potential = np.array([3., 2., 1.])
    def table(path, r, v, **kwargs):
        np.testing.assert_array_equal(v, potential)
        return 100, 2.0
    monkeypatch.setattr(module, "_write_lammps_pair_table", table)
    class StartedNewMD(Exception):
        pass
    def run(command, **kwargs):
        assert kwargs["cwd"] == workdir and kwargs["check"]
        assert "in.al_md" in command
        raise StartedNewMD
    monkeypatch.setattr(module.subprocess, "run", run)
    with pytest.raises(StartedNewMD):
        module.run_same_potential_md({
            "state_id": np.asarray("new_state"), "r_bohr": np.arange(1., 4.),
            "vii_r_ha": potential, "ion_density_bohr3": .05,
            "zbar_partition": 3., "ti_ev": 1.,
        }, md_settings=page.MD_SETTINGS)


def test_producers_do_not_hardcode_a_historical_otter_version():
    paths = [*PAGES, *(ROOT / "benchmarks/runners").glob("*.py")]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    if (isinstance(key, ast.Constant) and key.value in {"version", "project_version"}
                            and isinstance(value, ast.Constant) and isinstance(value.value, str)):
                        assert not value.value.startswith("0.2."), (path, value.lineno)


def test_schorner_completed_md_returns_fresh_run_metadata(tmp_path, monkeypatch):
    page = load(ROOT / "benchmarks/runners/gallery/plot_schorner_et_al_2022_al_sii.py", monkeypatch)
    module = page
    monkeypatch.setattr(module, "CANDIDATE_DIR", tmp_path)
    monkeypatch.setattr(module.shutil, "which", lambda value: value)
    monkeypatch.setattr(module, "_write_lammps_pair_table", lambda *args, **kwargs: (100, 2.))
    launches = []
    monkeypatch.setattr(
        module.subprocess, "run", lambda command, **kwargs: launches.append(command)
    )
    radius = np.array([1., 2., 3.])
    blocks = np.ones((2, 3))
    monkeypatch.setattr(module, "_read_lammps_rdf", lambda path: (radius, blocks))
    monkeypatch.setattr(
        module, "_read_lammps_trajectory", lambda path: (np.zeros((2, 4, 3)), 10.)
    )
    monkeypatch.setattr(
        module, "_direct_structure_factor",
        lambda *args, **kwargs: (radius, np.ones(3), np.zeros(3), np.full(3, 12)),
    )
    monkeypatch.setattr(
        module, "_read_lammps_nve_audit", lambda path: (1.e-6, 11604.5, "LAMMPS")
    )
    result = module.run_same_potential_md({
        "state_id": np.asarray("new_state"), "r_bohr": radius,
        "vii_r_ha": radius, "ion_density_bohr3": .05,
        "zbar_partition": 3., "ti_ev": 1., "k_bohr_inv": radius,
    }, md_settings=page.MD_SETTINGS)
    assert len(launches) == 1
    assert not result["md_reused_existing_run"].item()
    assert result["md_trajectory_frames"].item() == 2
    assert result["md_nve_relative_energy_drift"].item() == 1.e-6
    np.testing.assert_array_equal(result["md_sii_k"], np.ones(3))


def test_ch2_rdf_transform_of_uncorrelated_particles(monkeypatch):
    module = load(ROOT / "benchmarks/runners/gallery/plot_ch2_hnc_md.py", monkeypatch)
    r = np.arange(.05, 2., .1)
    blocks = np.ones((20, len(r), 3))
    monkeypatch.setattr(module.md, "_read_rdf", lambda *args: (r, blocks))
    k, sii, sem = module.rdf_structure_factors(Path("unused"), {
        "md_particle_counts": np.array([100, 200]), "md_box_length_bohr": 10.})
    np.testing.assert_allclose(sii, np.tile([1., 0., 1.], (k.size, 1)))
    np.testing.assert_allclose(sem, 0.)


def test_ch2_collection_uses_only_new_run_outputs(tmp_path, monkeypatch):
    module = load(ROOT / "benchmarks/runners/gallery/plot_ch2_hnc_md.py", monkeypatch)
    monkeypatch.setattr(module, "CASE_DIR", tmp_path)
    monkeypatch.setattr(module, "TE_VALUES_EV", (9.,))
    monkeypatch.setattr(module, "TI_OVER_TE", (0.5,))
    r, k = np.linspace(.01, 11., 10), np.linspace(.01, 5., 10)
    diagonal = np.tile([1., 0., 1.], (k.size, 1))
    directory = tmp_path / "Te009.000_Ti004.500"
    (directory / "md").mkdir(parents=True)
    np.savez(
        directory / "hnc_results.npz",
        r_bohr=r,
        k_bohr_inv=k,
        gij_r=np.ones((2, 2, r.size)),
        sij_k=np.broadcast_to(np.eye(2)[:, :, None], (2, 2, k.size)),
    )
    np.savez(
        directory / "md/md_results.npz",
        md_r_bohr=r,
        md_k_bohr_inv=k,
        md_gij_r=np.ones((r.size, 3)),
        md_gij_block_sem=np.zeros((r.size, 3)),
        md_sij_k=diagonal,
        md_sij_frame_sem=np.zeros_like(diagonal),
        md_vectors_per_k_bin=np.full(k.size, 20),
        md_box_length_bohr=20.,
        md_nve_relative_energy_drift=1e-5,
        md_nve_mean_temperature_k=52_000.,
    )
    record = dict(
        te_ev=9., ti_ev=4.5, alpha=0.5, status="success", md_energy_quality="passed",
        hnc_elapsed_s=1., md_elapsed_s=60., timestep_ps=1e-5,
    )
    (tmp_path / "summary.json").write_text(json.dumps({"cases": [record]}))
    monkeypatch.setattr(
        module, "rdf_structure_factors", lambda *_: (k, diagonal, np.zeros_like(diagonal))
    )
    data = module.collect_results(module.MD_SETTINGS)
    assert data["hnc_gij_r"].shape == (1, 3, 2001)
    assert data["md_sij_k"].shape == (1, 3, k.size)
    np.testing.assert_array_equal(data["alpha"], [0.5])
    np.testing.assert_array_equal(data["md_nve_relative_energy_drift"], [1e-5])
    np.testing.assert_array_equal(data["md_nve_mean_temperature_k"], [52_000.])
    for key in ("g_rmse", "s_rmse", "md_sij_estimator_rmse"):
        np.testing.assert_allclose(data[key], 0., atol=1e-15)


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_gallery_presents_results_before_running_instructions(path):
    import io
    import tokenize

    source = path.read_text()
    directory = "docs/examples" if path.parent.name == "runners" else "benchmarks/examples"
    doc = (ROOT / directory / (path.stem + ".rst")).read_text()
    assert f".. include:: /_static/gallery_results/{path.stem}/results.rst" in doc
    assert ".. code-block:: python" not in doc
    comments = (t.string for t in tokenize.generate_tokens(io.StringIO(source).readline)
                if t.type == tokenize.COMMENT)
    assert not any(token in line for line in comments
                   for token in (":math:", ".. math::", ":cite:", "# %%"))
