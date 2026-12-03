"""Contracts for the downloadable, independently executable benchmarks."""

from __future__ import annotations

import ast
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
GALLERIES = (
    ROOT / "benchmarks/runners/gallery" / "plot_ion_structure_library.py",
    ROOT
    / "benchmarks/runners/gallery"
    / "plot_johnson_et_al_2025_two_temperature_al.py",
    ROOT
    / "benchmarks/runners/gallery"
    / "plot_argha_roy_carbon_sii.py",
    ROOT
    / "benchmarks/runners/gallery"
    / "plot_schorner_et_al_2022_al_sii.py",
    ROOT
    / "benchmarks/runners/gallery"
    / "plot_starrett_et_al_2014_mixtures_fig3.py",
    ROOT
    / "benchmarks/runners/gallery"
    / "plot_starrett_single_species_2013_2014.py",
    ROOT
    / "benchmarks/runners/gallery"
    / "plot_starrett_saumon_2013_electronic.py",
)


def test_recomputation_queue_does_not_require_private_ch2_caches() -> None:
    tasks = runpy.run_path(str(ROOT / "tools/recompute_all_data.py"))["TASKS"]
    settings = tasks["ch2_hnc_md"].environment
    assert settings["OTTER_CH2_RECOMPUTE_ELECTRONIC"] == "1"
    assert settings["OTTER_CH2_RUN_MD"] == "0"
    assert settings["OTTER_REQUIRE_ALL_CH2_HNC_MD"] == "1"


def test_examples_and_benchmarks_inherit_the_single_aa_worker_default() -> None:
    """Parallelize states, without silently changing per-AA worker counts."""
    from otter.electronic.full_external import FullExternalConfig

    assert FullExternalConfig.cont_n_jobs == 1
    for directory in ("examples", "examples/runners", "benchmarks/runners/gallery", "benchmarks/runners"):
        for path in (ROOT / directory).glob("*.py"):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.keyword):
                    assert node.arg not in {"cont_n_jobs", "cont_shards"}, path
                elif isinstance(node, ast.Dict):
                    assert not any(
                        isinstance(key, ast.Constant)
                        and key.value in {"cont_n_jobs", "cont_shards"}
                        for key in node.keys
                    ), path


@pytest.mark.parametrize("path", GALLERIES, ids=lambda path: path.stem)
def test_benchmark_gallery_is_one_complete_otter_script(path: Path) -> None:
    """A live gallery must not delegate its scientific work to another file."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module is not None
        and (node.module == "otter" or node.module.startswith("otter."))
        for node in ast.walk(tree)
    )
    plasma_workflow = (
        "PlasmaWorkflowConfig" in source
        and "solve_plasma_workflow(" in source
    )
    full_average_atom = (
        "FullExternalConfig" in source and "solve_full_only(" in source
    )
    assert plasma_workflow or full_average_atom
    if path.name == "plot_starrett_saumon_2013_electronic.py":
        # Sparse level and ionization diagnostics are intentionally presented
        # as direct article-style tables rather than redundant figures.
        tables = ROOT / "docs/source/_static/gallery_results" / path.stem / "results.rst"
        assert '<table class="docutils align-default">' in tables.read_text()
        assert "from otter.plotting import" not in source
        assert "save_figure(" not in source
    else:
        assert "from otter.plotting import" in source
        assert "save_figure(" in source

    assert "importlib" not in source
    assert "benchmarks/runners" not in source
    assert "benchmarks\" / \"runners" not in source
    assert "regenerate_" not in source


def test_bethkenhagen_page_shares_the_diagnostic_producers_density_grid_and_configuration():
    from benchmarks.runners.gallery import plot_bethkenhagen_et_al_2020_carbon_ionization as page
    from benchmarks.runners import regenerate_carbon_ionization_levels as producer
    from examples.runners import plot_carbon_ionization_levels as example

    assert producer._configuration is example.configuration
    assert tuple(producer.DENSITIES_G_CC) == page.RHO_VALUES_G_CC == example.RHO_VALUES_G_CC
    assert all(page.configuration(rho) == example.configuration(rho) for rho in page.RHO_VALUES_G_CC)
    assert len(page.RHO_VALUES_G_CC) == 84
    assert page.configuration(0.35).run_mode == "full"


def test_ion_structure_library_adds_wunsch_vmhnc_and_reproducible_md() -> None:
    path = ROOT / "benchmarks/runners/gallery" / "plot_ion_structure_library.py"
    source = path.read_text(encoding="utf-8")
    source += (ROOT / "benchmarks/runners/ion_structure_library_records.py").read_text()
    assert "Otter-HNC" in source
    assert "Otter-VMHNC" in source
    assert "Otter-MD" in source
    assert 'bridge_model="rosenfeld_ashcroft"' in source
    assert "from otter.ionic.md import" in source
    assert "RUN_WUNSCH_SAME_POTENTIAL_MD = True" in source
    assert "MD_MIN_HALF_SPACE_MODES_PER_BIN = 4" in source
    assert 'states[result_id]["md_sii_vectors_per_bin"]' in source


def test_library_plots_a_selected_state_with_md_disabled():
    from benchmarks.runners.gallery import plot_ion_structure_library as page

    be = "be_wunsch_rho5p544_te13_ti13"
    states = {be: {"vmhnc_gii_r": [1.0]}}
    assert [curve[1] for curve in page.model_curves(states, be)] == ["Otter-HNC", "Otter-VMHNC"]
    assert page.model_curves(states, "al_gill_rho2p7_te5_ti5") == []


def test_argha_roy_archive_retains_only_the_displayed_structure_factor() -> None:
    path = ROOT / "benchmarks/runners/gallery" / "plot_argha_roy_carbon_sii.py"
    source = path.read_text(encoding="utf-8")
    assert '"sii_k"' in source
    assert '"n_scr_k_electrons"' not in source
    assert '"vii_k_ha_bohr3"' not in source
    assert '"f_k"' not in source
    assert '"q_k"' not in source
    assert "QOZ_N_POINTS = 4096" not in source
    assert "HNC_TOL = 1.0e-4" not in source


def test_both_al_galleries_use_the_public_rayleigh_weight() -> None:
    for name in ("plot_al_full_workflow", "plot_al_rayleigh_weight"):
        source = (ROOT / "examples/runners" / (name + ".py")).read_text()
        assert "def rayleigh_weight(" not in source
        tree = ast.parse(source)
        assert any(isinstance(n, ast.ImportFrom) and n.module == "otter"
                   and any(item.name == "rayleigh_weight" for item in n.names)
                   for n in ast.walk(tree))
        assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == "rayleigh_weight" for n in ast.walk(tree))


def test_johnson_gallery_compares_hnc_and_vmhnc_on_the_same_is_state() -> None:
    """All four Johnson panels must isolate the ionic closure, not IS/SC."""
    path = (
        ROOT
        / "benchmarks/runners/gallery"
        / "plot_johnson_et_al_2025_two_temperature_al.py"
    )
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    otter_imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "otter"
        for alias in node.names
    }
    assert {
        "continue_plasma_workflow_from_electronic_result",
        "solve_plasma_workflow",
    }.issubset(otter_imports)
    assert 'bridge_model="none"' in source
    assert 'bridge_model="rosenfeld_ashcroft"' in source
    assert "Otter IS-QOZ/HNC" in source
    assert "Otter IS-QOZ/VMHNC" in source
    assert "Otter IS-potential MD" in source
    assert "write_shifted_force_table" in source and "read_rdf_blocks" in source
    assert "benchmarks.runners" not in source and "sys.path" not in source
    assert "pack_result" not in source and "save_candidates" not in source
    from otter.data import REFERENCE_DATA
    assert (REFERENCE_DATA / "johnson_et_al_2025_two_temperature_al/johnson_al_rdf.in").is_file()
    assert '"NVT->NVE"' in source
    assert "solve_sc_feedback_workflow" not in source
    assert "otter.experimental" not in source
    assert "for definition in STATES" in source


def test_schorner_gallery_compares_xc_closures_and_same_potential_md(monkeypatch) -> None:
    """Schörner panels must vary XC and closure without changing the IS model."""
    path = (
        ROOT
        / "benchmarks/runners/gallery"
        / "plot_schorner_et_al_2022_al_sii.py"
    )
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    otter_imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "otter"
        for alias in node.names
    }
    assert {
        "continue_plasma_workflow_from_electronic_result",
        "solve_plasma_workflow",
    } <= otter_imports
    from benchmarks.runners.gallery import plot_schorner_et_al_2022_al_sii as page

    aa = {}
    def hnc(config):
        assert config.hnc_bridge_model == "none"
        return {"electronic": {"kind": "single_species", "species": [{"result": aa}]}}

    def vmhnc(config, **inputs):
        assert config.hnc_bridge_model == "rosenfeld_ashcroft"
        assert config.vmhnc_eta_tol == 1e-6
        assert inputs["electronic_result"] is aa
        raise StopIteration

    monkeypatch.setattr(page, "solve_plasma_workflow", hnc)
    monkeypatch.setattr(page, "continue_plasma_workflow_from_electronic_result", vmhnc)
    with pytest.raises(StopIteration):
        page.solve_case(page.STATES[0], page.XC_MODELS[0])
    assert '"xc_model": "lda_pw"' in source
    assert '"xc_model": "pbe"' in source
    assert "RUN_SAME_POTENTIAL_MD = True" in source
    source += (ROOT / "benchmarks/runners/schorner_et_al_2022_al_sii_records.py").read_text()
    assert "complete periodic reciprocal-shell" in source
    assert "solve_sc_feedback_workflow" not in source

def test_archive_producer_keeps_completed_state_when_another_fails(tmp_path, monkeypatch):
    import json
    from benchmarks.runners import starrett_single_species_2013_2014_records as records

    cases = ({"state_id": "first"}, {"state_id": "second"})
    def solve(case):
        if case["state_id"] == "second":
            raise ValueError("SCF failed")
        return {"ti_ev": 2.}

    monkeypatch.setattr(records, "CANDIDATE_DIR", tmp_path)
    monkeypatch.setattr(records, "CALCULATIONS", cases)
    monkeypatch.setattr(records.gallery, "solve_state", solve)
    with pytest.raises(RuntimeError, match="SCF failed"):
        records.main()
    ok, failed = json.loads((tmp_path / "manifest.json").read_text())["states"]
    assert (tmp_path / ok["candidate_file"]).is_file()
    assert failed["candidate_file"] is None and "SCF failed" in failed["reason"]
