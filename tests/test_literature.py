from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

from otter.electronic.full_external import FullExternalConfig
from otter.electronic.mixture import MixtureConfig
from otter.ionic import LFC_MODEL_CITATION_KEYS
from otter.ionic.qoz import QOZResponseOptions
from otter.literature import (
    bibliography_entries,
    citation_keys_for_chi0_model,
    citation_keys_for_lfc_model,
    citation_keys_for_xc_model,
    get_bibtex_ref_string,
    get_cite_ref_string,
    get_formatted_ref_string,
    write_citations_markdown,
)
from otter.workflows import PlasmaWorkflowConfig


def test_bibliography_and_formatters_cover_every_key() -> None:
    entries = bibliography_entries()
    assert len(entries) >= 30
    for key in entries:
        plain = get_formatted_ref_string(key)
        bibtex = get_bibtex_ref_string(key)
        cite = get_cite_ref_string(key)
        assert plain
        assert bibtex.startswith("@")
        assert cite == rf"\cite{{{key}}}"


def test_model_dispatchers_return_registered_canonical_keys() -> None:
    entries = bibliography_entries()
    assert citation_keys_for_chi0_model("lindhard_fd") == ("Chabrier1990",)
    assert set(citation_keys_for_chi0_model("lindhard_fd")) <= set(entries)
    chapter = "IchimaruEtAl1987Chapter"
    assert chapter in citation_keys_for_lfc_model("chabrier1990")
    assert "Strongly Coupled Plasma Physics" in get_formatted_ref_string(chapter)
    for model in LFC_MODEL_CITATION_KEYS:
        assert set(citation_keys_for_lfc_model(model)) <= set(entries)
    assert citation_keys_for_xc_model("pbe") == (
        "LehtolaEtAl2018",
        "PerdewBurkeErnzerhof1996",
        "PerdewBurkeErnzerhof1997",
    )
    assert "LehtolaEtAl2018" in citation_keys_for_xc_model("libxc:gga_x_pbe")


def test_online_corporate_reference_preserves_name_and_url() -> None:
    ref = get_formatted_ref_string("NISTDLMF")
    assert "National Institute of Standards and Technology." in ref
    assert "https://dlmf.nist.gov/" in ref
    assert "Functions.." not in ref
    assert "LAMMPS—a flexible" in get_formatted_ref_string("ThompsonEtAl2022")


def test_configuration_citation_api_is_auditable() -> None:
    configs = [
        FullExternalConfig("C", 2.0, 1.0, xc_model="lda_pw"),
        PlasmaWorkflowConfig(
            formula="C",
            temperature_ev=2.0,
            rho_g_cc=1.0,
            electronic_model="tf",
            qoz_response_lfc_model="hubbard",
        ),
        QOZResponseOptions(lfc_model="gregori2007"),
        MixtureConfig(
            species=("C", "H"),
            counts=(1.0, 1.0),
            temperature_ev=2.0,
            rho_g_cc=1.0,
            aa_overrides={"xc_model": "pbe"},
        ),
    ]
    for config in configs:
        assert config.citation_keys
        assert "\\cite{" in config.citation(style="cite")
        assert "@" in config.citation(style="bibtex")
        assert config.citation(style="plain")


def test_citation_registry_writer(tmp_path: Path) -> None:
    output = write_citations_markdown(tmp_path / "CITATIONS.md")
    text = output.read_text(encoding="utf-8")
    assert "# Otter citation policy and registry" in text
    assert "`StarrettSaumon2014`" in text
    assert "`LehtolaEtAl2018`" in text
    registry = Path(__file__).resolve().parents[1] / "CITATIONS.md"
    assert text == registry.read_text(encoding="utf-8")


def test_aa_citations_follow_the_active_methods_and_species() -> None:
    cfg = FullExternalConfig("C", 1.0, 1.0)
    workflow = PlasmaWorkflowConfig(formula="C", temperature_ev=1.0, rho_g_cc=1.0)
    for config in (cfg, replace(cfg, b3_tail_model="three_column"), workflow):
        for key in ("PironBlenski2011", "Eyert1996"):
            assert key in config.citation_keys
            for style, format_ref in (
                ("plain", get_formatted_ref_string), ("bibtex", get_bibtex_ref_string)
            ):
                assert format_ref(key) in config.citation(style=style)
            assert key in config.citation(style="cite")

    off = dict(
        initial_potential="coulomb", scf_mixing_scheme="linear",
        ext_mixing_scheme="linear", b3_tail_stage1_mode="off",
        b3_tail_stage2_mode="off", ext_b3_tail_mode="off",
    )
    linear = replace(cfg, **off)
    assert {"PironBlenski2011", "Eyert1996"}.isdisjoint(linear.citation_keys)
    assert "Eyert1996" in replace(linear, initial_potential="tf").citation_keys
    tf = FullExternalConfig("C", 1.0, 1.0, electronic_model="tf")
    assert "PironBlenski2011" not in tf.citation_keys
    assert "Eyert1996" in tf.citation_keys
    assert "PironBlenski2011" not in replace(
        linear, run_mode="full", ext_b3_tail_mode="in_scf",
    ).citation_keys
    mixture = replace(workflow, formula="CH2", aa_overrides=off)
    assert {"PironBlenski2011", "Eyert1996"}.isdisjoint(mixture.citation_keys)
    carbon_b3 = replace(
        mixture, species_overrides={"C": {"b3_tail_stage2_mode": "post"}}
    )
    assert carbon_b3.citation_keys.count("PironBlenski2011") == 1


def test_workflow_cites_the_requested_stages_and_composition() -> None:
    cfg = PlasmaWorkflowConfig(formula="Al", temperature_ev=10, rho_g_cc=2.7,
                               qoz_response_lfc_model="gv")
    aa = FullExternalConfig("Al", 10, 2.7)
    assert cfg.citation_keys == aa.citation_keys
    ions = replace(cfg, ion_temperature_ev=10)
    response = QOZResponseOptions(lfc_model="geldartvosko")
    assert set(ions.citation_keys) == set(aa.citation_keys) | set(response.citation_keys)
    assert {"Chabrier1990", "GeldartVosko1966", "GregoriEtAl2007"} <= set(ions.citation_keys)
    assert "StarrettEtAl2014" not in ions.citation_keys
    assert "StarrettEtAl2014" in replace(cfg, formula="CH2").citation_keys


def test_repository_citation_keys_are_registered() -> None:
    """Catch stale inline citations and benchmark-manifest keys early."""
    root = Path(__file__).resolve().parents[1]
    patterns = (
        # Citation roles in prose contain only comma-separated BibTeX keys;
        # the contributor guide's literal ``:cite:p:`` spelling is excluded.
        re.compile(
            r":cite:(?:[pt]:)?`([A-Za-z][A-Za-z0-9]*(?:,\s*[A-Za-z][A-Za-z0-9]*)*)`"
        ),
        re.compile(r'"citation_key"\s*:\s*"([^"]+)"'),
    )
    used: set[str] = set()
    for folder in ("src", "docs", "examples", "benchmarks", "tools"):
        for path in (root / folder).rglob("*"):
            if path.suffix not in {".py", ".rst", ".md", ".json"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in patterns:
                for match in pattern.findall(text):
                    used.update(part.strip() for part in match.split(","))
    assert used <= set(bibliography_entries())
