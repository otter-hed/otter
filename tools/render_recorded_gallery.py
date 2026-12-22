"""Render website figures and tables from reviewed local numerical archives.

This command reads accepted baselines without running AA or MD calculations.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
DESTINATION = ROOT / "docs/source/_static/gallery_results"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_archive(page, name):
    """Pass verified website records to plotting functions. Never invoke a gallery main."""
    from otter.io.files import load_npz

    directory = ROOT / "benchmarks/baselines" / name
    manifest = json.loads((directory / "manifest.json").read_text())
    benchmark_id = name + "_ch1p36" if name == "starrett_et_al_2014_mixtures_fig3" else name
    if manifest.get("benchmark_id", manifest.get("example_id")) != benchmark_id:
        raise ValueError(f"Unexpected manifest in {directory}.")
    if manifest.get("status", "accepted") != "accepted":
        raise ValueError(f"Unreviewed archive in {directory}.")

    if name == "al_is_sc_comparison":
        from otter import Plasma
        from benchmarks.runners.plot_al_is_sc_comparison import load_state
        state = load_state()
        page.validate_state(state, models=page.MODELS, structures=page.STRUCTURES,
                            hnc_tol=page.over_write.get("hnc_tol", Plasma.hnc_tol))
        page.plot_results(state)
        return
    if name == "doppner_2023_be_ionization":
        record = manifest["display_scan"]
        state = load_npz(directory / record["data_file"], sha256=record["data_sha256"])
        expected = [(te, rho) for te in page.TE_VALUES_EV for rho in page.RHO_VALUES_G_CC]
        if list(zip(state["te_ev"], state["rho_g_cc"], strict=True)) != expected:
            raise ValueError("The Be display archive must match the benchmark grid.")
        page.show_results(state, xc_model=record["xc_model"], requested=len(expected))
        return
    if name == "ch2_hnc_md":
        record = manifest["baseline"]
        state = load_npz(directory / record["path"], sha256=record["sha256"])
        if (state["schema_version"].item() != "otter_ch2_hnc_md_v2"
                or state["te_ev"].shape != (9,) or (~np.isclose(state["alpha"], 1.)).sum() != 6):
            raise ValueError("Invalid recorded CH2 comparison.")
        page.plot_results(state)
        return
    if name == "starrett_saumon_2013_electronic":
        from benchmarks.runners.starrett_saumon_2013_electronic_records import STATES, validate_archive
        record = manifest["state"]
        if (manifest["schema_version"] != "otter_benchmark_manifest_v1"
                or record["data_file"] != "electronic_states.npz"):
            raise ValueError("Invalid electronic benchmark archive.")
        state = load_npz(directory / record["data_file"], sha256=record["data_sha256"])
        validate_archive(state, state_definitions=STATES)
        return  # The published comparisons use reviewed HTML tables.

    skipped = {
        "johnson_et_al_2025_two_temperature_al": {"reference_only_strict_hnc_rejected"},
        "starrett_single_species_2013_2014": {"strict_aa_rejected", "strict_hnc_rejected", "not_calculated"},
    }
    states = {}
    records = {}
    for record in manifest["states"]:
        identifier = record.get("state_id", (record.get("rho_g_cc"), record.get("temperature_ev")))
        if identifier in records:
            raise ValueError(f"Duplicate archived state {identifier}.")
        records[identifier] = record
        status = record.get("status", "accepted")
        if status != "accepted":
            if status not in skipped.get(name, ()) or record.get("baseline_file") is not None:
                raise ValueError(f"Invalid record {identifier}: {status}")
            continue
        if "data_file" in record:
            filename, checksum = record["data_file"], record["data_sha256"]
        else:
            filename, checksum = record["baseline_file"], record["baseline_sha256"]
        if not checksum:
            raise ValueError(f"Missing checksum for {filename}.")
        state = load_npz(directory / filename, sha256=checksum)
        if "state_id" in record and state["state_id"].item() != identifier:
            raise ValueError(f"State identifier mismatch in {filename}.")
        states[identifier] = state

    if name in {"al_qm_tf", "carbon_lfc_sensitivity"}:
        models = page.ELECTRONIC_MODELS if name == "al_qm_tf" else page.LFC_MODELS
        if any(tuple(state["model_labels"]) != tuple(models) for state in states.values()):
            raise ValueError(f"Unexpected model order in {directory}.")
        page.plot_results(list(states.values()))
        return

    if name == "starrett_single_species_2013_2014":
        from benchmarks.runners.starrett_single_species_2013_2014_records import validate_baseline_payload
        definitions = {s["state_id"]: s for s in page.CALCULATIONS}
        if (len(manifest["producer"]["current_controller_sha256"]) != 64
                or records.keys() != definitions.keys()):
            raise ValueError("Invalid Starrett electronic-model grid or producer fingerprint.")
        for key, state in states.items():
            record = records[key]
            validate_baseline_payload(state, definitions[key], record,
                                      directory / record["baseline_file"], config=manifest["configuration"])
    elif name == "johnson_et_al_2025_two_temperature_al":
        if not records or not records.keys() <= {s["state_id"] for s in page.STATES}:
            raise ValueError("Invalid Johnson state grid.")
    elif name == "argha_roy_carbon_sii":
        if states.keys() != {page.state_id(te) for te in page.TE_VALUES_EV}:
            raise ValueError("Incomplete carbon temperature grid.")
    elif name == "schorner_et_al_2022_al_sii":
        SCHEMA = page.SCHEMA
        if states.keys() != {page.case_id(s, xc) for s in page.STATES for xc in page.XC_MODELS}:
            raise ValueError("Incomplete Schörner state/XC grid.")
        required = {"sii_k", "vmhnc_sii_k", "vmhnc_eta", "md_sii_k", "md_sii_block_sem",
                    "md_nve_relative_energy_drift"}
        for state in states.values():
            if state["schema_version"].item() != SCHEMA or not required <= state.keys():
                raise ValueError("Incomplete Schörner closure/MD record.")
    elif name == "starrett_et_al_2014_mixtures_fig3":
        schemas = {"otter_starrett_mixtures_fig3_baseline_v1", "otter_gallery_starrett_fig3_v1"}
        indexed = {}
        for key, state in states.items():
            if state["schema_version"].item() not in schemas or tuple(state["pair_labels"]) != page.PAIR_ORDER:
                raise ValueError(f"Invalid Figure 3 pair distributions for {key}.")
            indexed[records[key]["rho_g_cc"], records[key]["temperature_kk"]] = state
        if indexed.keys() != {(rho, t) for rho in page.RHO_VALUES_G_CC for t in page.TE_VALUES_KK}:
            raise ValueError("Incomplete Figure 3 grid.")
        states = indexed
    page.plot_results(states)


def render_page(path: Path) -> dict:
    spec = importlib.util.spec_from_file_location("recorded_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    directory = DESTINATION / path.stem
    directory.mkdir(parents=True, exist_ok=True)
    figures = {}

    def save(fig, output, **kwargs):
        index = len([name for name in figures if name.endswith(".svg")]) + 1
        name = f"figure_{index:03d}.svg"
        target = directory / name
        # SVG path geometry preserves the scientific curves; no raster resizing.
        fig.savefig(target, format="svg", metadata={"Date": None})
        figures[name] = digest(target)
        if index == 1:
            thumbnail = directory / "thumbnail.png"
            fig.savefig(thumbnail, dpi=45, format="png")
            figures[thumbnail.name] = digest(thumbnail)
        if kwargs.get("close"):
            plt.close(fig)
        return {"svg": target, "png": target, "pdf": target}

    if hasattr(module, "save_figure"):
        module.save_figure = save
    output = io.StringIO()
    try:
        with redirect_stdout(output):
            if path.stem in ("plot_bethkenhagen_et_al_2020_carbon_ionization",
                              "plot_carbon_ionization_levels"):
                from benchmarks.runners.regenerate_carbon_ionization_levels import BASELINE_MANIFEST
                from otter.io.files import load_npz

                archive = json.loads(BASELINE_MANIFEST.read_text())
                record = archive["example_scan"]
                state = load_npz(BASELINE_MANIFEST.parent / record["data_file"], sha256=record["data_sha256"])
                if tuple(state["rho_g_cc"]) != module.RHO_VALUES_G_CC:
                    raise ValueError("The electronic archive must match the carbon density scan.")
            if path.stem == "plot_bethkenhagen_et_al_2020_carbon_ionization":
                module.plot_comparison(state, module.load_published_curves())
            elif path.stem == "plot_carbon_ionization_levels":
                module.plot_ionization(state)
                module.plot_bound_levels(state, module.FIGURE_DIR / "carbon_bound_levels")
                record = archive["density_dos"]
                dos = load_npz(BASELINE_MANIFEST.parent / record["data_file"], sha256=record["data_sha256"])
                if (tuple(dos["rho_g_cc"]) != module.RHO_VALUES_G_CC
                        or dos["temperature_ev"].item() != module.TE_EV
                        or dos["element"].item() != module.ELEMENT):
                    raise ValueError("The DOS archive must match the carbon density scan.")
                spectra = {
                    rho: (dos[f"energy_ha_{i}"], dos[f"dos_ws_{i}"])
                    for i, rho in enumerate(dos["rho_g_cc"])
                }
                module.plot_density_dos(spectra)
                e_max = min(energy[-1] for energy, _ in spectra.values())
                density_scale = matplotlib.colors.LogNorm(min(spectra), max(spectra))
                curves = []
                for rho, (energy, density_of_states) in spectra.items():
                    stop = np.searchsorted(energy, e_max)
                    curves.append({
                        "rho": float(rho),
                        "colour": matplotlib.colors.to_hex(module.DOS_DENSITY_CMAP(density_scale(rho))),
                        "energy": np.r_[energy[:stop], e_max].tolist(),
                        "dos": np.r_[density_of_states[:stop],
                                     np.interp(e_max, energy, density_of_states)].tolist(),
                    })
                template = ROOT / "docs/source/_templates/carbon_dos_viewer.html"
                output_path = directory / "dos_viewer.html"
                output_path.write_text(template.read_text().replace(
                    "@@SPECTRA@@", json.dumps(curves, separators=(",", ":"), allow_nan=False)
                ).replace("@@DOS_Y_MIN@@", str(module.DOS_Y_MIN)))
                figures[output_path.name] = digest(output_path)
            else:
                draw_archive(module, path.stem.removeprefix("plot_"))
    finally:
        plt.close("all")
    results = directory / "results.rst"
    text = results.read_text()
    figure_names = set(re.findall(r"/(figure_\d+\.svg)", text))
    if figure_names != {name for name in figures if name.endswith(".svg")}:
        raise ValueError(f"Update the figure captions for {path.name}")
    narrative, heading, _ = text.partition("\nNumerical results\n~~~~~~~~~~~~~~~~~\n")
    if heading:
        rows = [line.replace(str(ROOT) + "/", "") for line in output.getvalue().splitlines()
                if not line.startswith(("Using ", "Loaded nine", "[saved]", "[figure]", "Saved ",
                                        "saved PNG:", "saved PDF:"))]
        results.write_text(narrative + heading + "\n.. code-block:: text\n\n"
                           + "\n".join("   " + row if row else "" for row in rows) + "\n")
    return {"rendering_source_sha256": digest(path), "figures": figures,
            "results_sha256": digest(directory / "results.rst"),
            "role": "recorded_presentation_only_not_a_solver_input"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-local-archives", action="store_true", required=True)
    parser.parse_args()
    manifest = json.loads((DESTINATION / "manifest.json").read_text())
    # Record the source archives for the rendered figures and tables.
    archives = {str(p.relative_to(ROOT)): digest(p)
                for p in sorted((ROOT / "benchmarks/baselines").glob("*/*.npz"))}
    if not archives:
        raise FileNotFoundError("No local accepted archives; run the public scripts to compute data first")
    for relative in manifest:
        print(relative, flush=True)
        previous = manifest[relative]
        if previous.get("capture_method") == "direct_run":
            # Some galleries capture an actual solve without an NPZ baseline.
            directory = DESTINATION / Path(relative).stem
            checks = {ROOT / name: value for name, value in
                      previous["source_hashes"].items()}
            checks[ROOT / relative] = previous["rendering_source_sha256"]
            checks[directory / "results.rst"] = previous["results_sha256"]
            checks.update({directory / name: value for name, value in
                           previous["figures"].items()})
            if any(
                not p.is_file() or digest(p) != value for p, value in checks.items()
            ):
                raise ValueError(f"Refresh the recorded calculation for {relative}")
            continue
        if tables := previous.get("displayed_table_archive"):
            if any(archives.get(name) != expected for name, expected in tables.items()):
                raise ValueError(f"Refresh the comparison tables for {relative}")
        updated = render_page(ROOT / relative)
        if "density_scan_source" in previous:
            updated["density_scan_source"] = previous["density_scan_source"]
        if tables:
            updated["displayed_table_archive"] = tables
        updated["initial_html_capture"] = previous.get("initial_html_capture", {
            key: value for key, value in previous.items()
            if key in {"source_sha256_at_capture", "html_sha256_at_capture"}})
        updated["local_archive_inventory_sha256"] = hashlib.sha256(
            json.dumps(archives, sort_keys=True).encode()).hexdigest()
        manifest[relative] = updated
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (DESTINATION / "archive_inventory.json").write_text(json.dumps(archives, indent=2) + "\n")


if __name__ == "__main__":
    main()
