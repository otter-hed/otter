"""Equilibrium aluminium structure factors: Schörner et al. (2022)"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import physical_constants

from otter import (
    PlasmaWorkflowConfig,
    continue_plasma_workflow_from_electronic_result,
    solve_plasma_workflow,
)
from otter.data import REFERENCE_DATA
from otter.io import save_npz_atomic
from otter.io.files import sha256_file
from otter.io.lammps import read_nve_drift as _read_lammps_nve_audit
from otter.io.lammps import read_rdf_blocks, read_trajectory, write_shifted_force_table
from otter.ionic.structure_factor import static_structure_factors
from otter.ionic.validation import validated_single_species
from otter.numerics.constants import BOHR_TO_ANGSTROM, EV_TO_KELVIN
from otter.plotting import (
    MODEL_STYLES,
    PALETTES,
    grid_figsize,
    save_figure,
    set_style,
)

# =============================================================================
# User input
# =============================================================================
# Density (g/cm³), Te (eV), Ti (eV).
STATE_POINTS = ((4.712, 1.0, 1.0), (8.1, 5.0, 5.0))
over_write = {
    "hnc_closure_transform_tol": 0.0025,
}

vmhnc_over_write = {"vmhnc_eta_tol": 1.0e-6}

# Molecular dynamics
RUN_SAME_POTENTIAL_MD = True
if os.environ.get("OTTER_RUN_SCHORNER_SAME_POTENTIAL_MD", "1") == "0":
    RUN_SAME_POTENTIAL_MD = False
MD_SETTINGS = {
    "max_parallel_md_cases": 1,
    "mpi_processes_per_md_case": 10,
    "cells_per_axis": 8,
    "timestep_omega_p_inv": 0.005,
    "min_timestep_fs": 0.01,
    "equilibration_omega_p_inv": 50.0,
    "production_omega_p_inv": 500.0,
    "rdf_bins": 500,
    "k_max_bohr_inv": 4.5,
    "k_bin_width_angstrom_inv": 0.1,
    "reciprocal_batch_size": 512,
}
# =============================================================================


def main() -> None:
    states = solve_all_states()
    plot_results(states)


BENCHMARK_ID = "schorner_et_al_2022_al_sii"
SCHEMA = "otter_schorner_2022_al_sii_v4"
REFERENCE_DIR = REFERENCE_DATA / BENCHMARK_ID
OUTPUT_DIR = Path.cwd() / "benchmarks" / "outputs" / BENCHMARK_ID
CANDIDATE_DIR = OUTPUT_DIR / "gallery_recomputed"


STATES = tuple(
    dict(state_id=f"al_rho{rho:g}_te{te:g}_ti{ti:g}".replace(".", "p"),
         rho_g_cc=rho, te_ev=te, ti_ev=ti)
    for rho, te, ti in STATE_POINTS
)
XC_MODELS: tuple[dict[str, str], ...] = (
    {"key": "lda", "xc_model": "lda_pw", "label": "Otter-LDA"},
    {"key": "pbe", "xc_model": "pbe", "label": "Otter-PBE"},
)

REFERENCE_SII_OFFSET = {
    "al_rho4p712_te1_ti1": 1.5,
    "al_rho8p1_te5_ti5": 0.0,
}


FIGURE_DIR = OUTPUT_DIR / "figures"


def add_same_potential_md(states: dict[str, dict[str, np.ndarray]]) -> None:
    """Add independent MD results with bounded MPI concurrency."""
    with ProcessPoolExecutor(max_workers=MD_SETTINGS['max_parallel_md_cases']) as pool:
        futures = {
            pool.submit(
                run_same_potential_md,
                payload,
                md_settings=MD_SETTINGS,
            ): identifier
            for identifier, payload in states.items()
        }
        for future in as_completed(futures):
            identifier = futures[future]
            states[identifier].update(future.result())
            print(f"[computed MD] {identifier}")


def solve_case(
    state: dict[str, Any], xc: dict[str, str]
) -> tuple[dict, dict, float, float]:
    """Calculate one IS state, then solve both closures on that state."""
    started = time.perf_counter()
    config = PlasmaWorkflowConfig(
        elements=["Al"], temperature_ev=state["te_ev"], ion_temperature_ev=state["ti_ev"],
        rho_g_cc=state["rho_g_cc"], xc_model=xc["xc_model"], **over_write,
    )
    hnc_workflow = solve_plasma_workflow(config)
    hnc_elapsed_s = time.perf_counter() - started
    electronic = dict(hnc_workflow["electronic"])
    started = time.perf_counter()
    vmhnc_workflow = continue_plasma_workflow_from_electronic_result(
        replace(config, hnc_bridge_model="rosenfeld_ashcroft",
                vmhnc_eta_tol=over_write.get("vmhnc_eta_tol", vmhnc_over_write["vmhnc_eta_tol"])),
        electronic_kind=str(electronic["kind"]),
        electronic_result=electronic["species"][0]["result"],
    )
    return hnc_workflow, vmhnc_workflow, hnc_elapsed_s, time.perf_counter() - started


def solve_all_states() -> dict[str, dict[str, np.ndarray]]:
    states = {}
    for state in STATES:
        for xc in XC_MODELS:
            hnc, vmhnc, _, _ = solve_case(state, xc)
            states[case_id(state, xc)] = structure_curves(hnc, vmhnc, state, xc)
    if RUN_SAME_POTENTIAL_MD:
        add_same_potential_md(states)
    for identifier, curves in states.items():
        save_npz_atomic(OUTPUT_DIR / "states" / f"{identifier}.npz", curves)
    return states


def plot_results(otter_states):
    reference_curves = load_reference_curves(
        reference_sii_offset=REFERENCE_SII_OFFSET, state_definitions=STATES
    )
    if any(bool(payload.get("md_is_historical", False)) for payload in otter_states.values()):
        print("The archived MD trajectories used an earlier pair potential than the HNC and VMHNC calculations.")

    print(
        f"{'case':>29s} {'method':>8s} {'RMSE':>12s} "
        f"{'MAE':>12s} {'max|delta|':>12s}"
    )
    for state in STATES:
        reference_id = str(state["state_id"])
        if reference_id not in reference_curves:
            continue
        k_ref, sii_ref = reference_curves[reference_id]
        for xc in XC_MODELS:
            identifier = case_id(state, xc)
            payload = otter_states[identifier]
            methods = (
                ("HNC", "k_bohr_inv", "sii_k"),
                ("VMHNC", "k_bohr_inv", "vmhnc_sii_k"),
                ("MD", "md_k_bohr_inv", "md_sii_k"),
            )
            for method, k_key, sii_key in methods:
                if k_key not in payload or sii_key not in payload:
                    continue
                k_otter, sii_otter = payload[k_key] / BOHR_TO_ANGSTROM, payload[sii_key]
                mask = (k_ref >= k_otter[0]) & (k_ref <= k_otter[-1])
                delta = np.interp(k_ref[mask], k_otter, sii_otter) - sii_ref[mask]
                print(
                    f"{identifier:>29s} {method:>8s} "
                    f"{np.sqrt(np.mean(delta**2)):12.4e} "
                    f"{np.mean(np.abs(delta)):12.4e} "
                    f"{np.max(np.abs(delta)):12.4e}"
                )
            if "md_k_bohr_inv" in payload and "md_sii_k" in payload:
                k_md, sii_md = payload["md_k_bohr_inv"] / BOHR_TO_ANGSTROM, payload["md_sii_k"]
                for method, k_key, sii_key in methods[:2]:
                    k_closure, sii_closure = payload[k_key] / BOHR_TO_ANGSTROM, payload[sii_key]
                    mask = (k_md >= k_closure[0]) & (k_md <= k_closure[-1])
                    delta = np.interp(k_md[mask], k_closure, sii_closure) - sii_md[mask]
                    print(
                        f"{identifier:>29s} {method + '-MD':>8s} "
                        f"{np.sqrt(np.mean(delta**2)):12.4e}"
                    )


    # Static ion structure factors.

    set_style("thesis", palette="bing")
    fig, panels = plt.subplots(1, len(STATES), figsize=grid_figsize(1, len(STATES)), squeeze=False)
    axes = panels[0]
    colors = PALETTES["bing"]
    reference_style = MODEL_STYLES["reference"]
    curve_styles = {
        ("lda", "HNC"): (colors[0], "-", 2.2),
        ("lda", "VMHNC"): (colors[1], "--", 2.0),
        ("lda", "MD"): (colors[4], "-.", 1.8),
        ("pbe", "HNC"): (colors[2], ":", 2.2),
        ("pbe", "VMHNC"): (colors[3], (0, (6, 2)), 2.0),
        ("pbe", "MD"): (colors[5], (0, (3, 1, 1, 1)), 1.8),
    }
    method_fields = (
        ("HNC", "k_bohr_inv", "sii_k"),
        ("VMHNC", "k_bohr_inv", "vmhnc_sii_k"),
        ("MD", "md_k_bohr_inv", "md_sii_k"),
    )
    for axis, state in zip(axes, STATES, strict=True):
        reference_id = str(state["state_id"])
        for xc in XC_MODELS:
            payload = otter_states[case_id(state, xc)]
            for method, k_key, sii_key in method_fields:
                if k_key not in payload or sii_key not in payload:
                    continue
                color, linestyle, linewidth = curve_styles[(xc["key"], method)]
                k_otter, sii_otter = payload[k_key] / BOHR_TO_ANGSTROM, payload[sii_key]
                axis.plot(
                    k_otter,
                    sii_otter,
                    color=color,
                    linestyle="--" if method == "MD" else linestyle,
                    marker="o" if method == "MD" else None,
                    markersize=2.5,
                    markevery=3,
                    linewidth=linewidth,
                    alpha=0.72 if method != "MD" else 0.60,
                    label=(
                        f"{xc['label']} {method}"
                        + (" (old potential)" if bool(payload.get("md_is_historical", False)) else "")
                        + " ($\\pm 2$ SEM)"
                        if method == "MD"
                        else f"{xc['label']} {method}"
                    ),
                )
                if method == "MD":
                    sem = np.asarray(payload["md_sii_block_sem"], dtype=float)
                    axis.fill_between(
                        k_otter,
                        sii_otter - 2.0 * sem,
                        sii_otter + 2.0 * sem,
                        color=color,
                        alpha=0.14,
                        linewidth=0.0,
                    )
        if reference_id in reference_curves:
            k_ref, sii_ref = reference_curves[reference_id]
            axis.scatter(
                k_ref,
                sii_ref,
                s=42,
                marker=reference_style["marker"],
                linewidths=1.2,
                facecolors=reference_style["markerfacecolor"],
                edgecolors=reference_style["color"],
                label="Schörner et al. (2022), DFT-MD",
                zorder=3,
            )
        axis.axhline(1.0, color="0.55", ls=":", lw=0.8)
        axis.set(
            xlim=(0.0, 8.3),
            ylim=(0.0, 2.25 if float(state["te_ev"]) == 1.0 else 1.55),
            xlabel=r"$k\ (\mathrm{\AA}^{-1})$",
            ylabel=r"$S_{ii}(k)$",
            title=(
                rf"Al: $T_e={state['te_ev']:g}, T_i={state['ti_ev']:g}$ eV, "
                rf"$\rho={state['rho_g_cc']:g}$ g cc$^{{-1}}$"
            ),
        )
    legend_handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        legend_handles,
        legend_labels,
        fontsize=7.2,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    saved_paths = save_figure(
        fig,
        FIGURE_DIR / "schorner_et_al_2022_al_sii",
        formats=("png", "pdf"),
    )
    print(
        "Saved figures: "
        + ", ".join(str(path) for path in saved_paths.values())
    )
    plt.show()


def case_id(state: dict[str, Any], xc: dict[str, str]) -> str:
    """Return the stable identifier for one thermodynamic state/XC pair."""
    return f"{state['state_id']}_{xc['key']}"


def load_reference_curves(
    *, reference_sii_offset, state_definitions
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load the raw CSV and apply only the manifest-declared y corrections."""
    manifest = json.loads((REFERENCE_DIR / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("reference_id") != BENCHMARK_ID:
        raise ValueError("Unexpected Schörner reference manifest.")
    file_record = manifest["files"][0]
    path = REFERENCE_DIR / str(file_record["path"])
    if sha256_file(path) != str(file_record["sha256"]):
        raise RuntimeError(f"Checksum mismatch for {path}.")
    values = np.genfromtxt(path, delimiter=",", skip_header=2)
    finite_four_columns = (
        values.ndim == 2 and values.shape[1] == 4 and np.all(np.isfinite(values))
    )
    if not finite_four_columns:
        raise ValueError("Expected four finite numeric reference columns.")

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for state in manifest["states"]:
        state_id = str(state["state_id"])
        correction = float(state["sii_additive_correction"])
        if correction != reference_sii_offset[state_id]:
            raise ValueError(f"Unexpected ordinate correction for {state_id}.")
        k = np.asarray(values[:, int(state["k_column"])], dtype=float)
        sii = np.asarray(values[:, int(state["sii_column"])], dtype=float) + correction
        if np.any(np.diff(k) <= 0.0) or np.any(sii < 0.0):
            raise ValueError(f"Invalid corrected reference curve for {state_id}.")
        curves[state_id] = (k, sii)
    if set(curves) != set(reference_sii_offset):
        raise ValueError("Incomplete Schörner reference data.")
    return {s["state_id"]: curves[s["state_id"]] for s in state_definitions if s["state_id"] in curves}


def _pack_structure_result(
    workflow: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Validate and retain one electronic/QOZ closure result."""
    electronic, ion = validated_single_species(workflow)
    r = np.asarray(ion["r"], dtype=float)
    k = np.asarray(ion["k"], dtype=float)
    r_mask = r <= workflow["configuration"]["state_r_max_bohr"]
    k_mask = k <= workflow["configuration"]["state_k_max_bohr_inv"]
    return {
        "r_bohr": r[r_mask],
        "gii_r": np.asarray(ion["gij_r"][0, 0], dtype=float)[r_mask],
        "vii_r_ha": np.asarray(ion["vii_r"], dtype=float)[r_mask],
        "k_bohr_inv": k[k_mask],
        "sii_k": np.asarray(ion["sij_k"][0, 0], dtype=float)[k_mask],
        "ion_density_bohr3": np.asarray(np.asarray(ion["n_i"]).item()),
        "mu_ha": np.asarray(float(electronic["mu"])),
        "r_ws_bohr": np.asarray(float(electronic["r_ws"])),
        "zbar_partition": np.asarray(np.asarray(ion["zbar_partition"]).item()),
        "threshold_state_status": np.asarray(
            str(electronic.get("threshold_state_status", "none"))
        ),
        "hnc_solver_path": np.asarray(str(ion["hnc_solver_path"])),
        "hnc_output_residual": np.asarray(float(ion["hnc_output_residual"])),
        "closure_transform_max_abs": np.asarray(
            float(ion["closure_transform_max_abs"])
        ),
        "hnc_bridge_model": np.asarray(str(ion["hnc_bridge_model"])),
    }


def structure_curves(
    hnc_workflow: dict[str, Any],
    vmhnc_workflow: dict[str, Any],
    state: dict[str, Any],
    xc: dict[str, str],
) -> dict[str, np.ndarray]:
    """Store HNC and VMHNC from one shared IS electronic/QOZ potential."""
    hnc = _pack_structure_result(hnc_workflow)
    vmhnc = _pack_structure_result(vmhnc_workflow)
    electronic = hnc_workflow["electronic"]["species"][0]["result"]
    vmhnc_ion = dict(vmhnc_workflow["ion"])
    xc_model = str(xc["xc_model"])
    xc_provenance = dict(electronic["xc_provenance"])
    if str(xc_provenance.get("model")) != xc_model:
        raise RuntimeError("The electronic result reports the wrong XC model.")
    if str(hnc["hnc_bridge_model"].item()) != "none":
        raise RuntimeError("The ordinary-HNC curve unexpectedly used a bridge.")
    if str(vmhnc["hnc_bridge_model"].item()) != "rosenfeld_ashcroft":
        raise RuntimeError("The VMHNC curve did not use Rosenfeld--Ashcroft.")
    if not np.isclose(float(hnc["mu_ha"]), float(vmhnc["mu_ha"]), rtol=0.0, atol=1e-12):
        raise RuntimeError("HNC and VMHNC did not reuse the electronic state.")
    if not np.allclose(hnc["vii_r_ha"], vmhnc["vii_r_ha"], rtol=0.0, atol=0.0):
        raise RuntimeError("HNC and VMHNC did not reuse the QOZ pair potential.")

    return {
        "state_id": np.asarray(case_id(state, xc)),
        "ti_ev": np.asarray(state["ti_ev"]),
        **hnc,
        **{
            f"vmhnc_{key}": value
            for key, value in vmhnc.items()
            if key
            in {
                "sii_k",
                "hnc_solver_path",
                "hnc_output_residual",
                "closure_transform_max_abs",
                "hnc_bridge_model",
            }
        },
        "vmhnc_eta": np.asarray(float(vmhnc_ion["vmhnc_eta"])),
        "vmhnc_sigma_bohr": np.asarray(float(vmhnc_ion["vmhnc_sigma_bohr"])),
        "vmhnc_variational_residual": np.asarray(
            float(vmhnc_ion["vmhnc_variational_residual"])
        ),
    }


def _write_lammps_pair_table(path, r_bohr, potential_ha, *, r_retain_max_bohr):
    points, cutoff = write_shifted_force_table(
        path,
        r_bohr,
        potential_ha,
        r_max_bohr=r_retain_max_bohr,
        section="AL_AL",
        description="Otter IS-QOZ Al-Al pair potential",
    )
    # Keep the cutoff inside the text-serialized endpoint.
    return points, cutoff - 1e-9


def _read_lammps_rdf(path):
    r, blocks = read_rdf_blocks(path, pair_count=1)
    g = blocks[:, :, 0]
    return r, g


def _read_lammps_trajectory(path):
    positions, _, length = read_trajectory(path)
    return positions, length


def _direct_structure_factor(positions, length, k_max, *, md_settings):
    k, total, sem, _, _, modes = static_structure_factors(
        positions,
        np.ones(positions.shape[1], dtype=int),
        length,
        k_max_bohr_inv=k_max,
        bin_width_bohr_inv=md_settings["k_bin_width_angstrom_inv"] * BOHR_TO_ANGSTROM,
        batch_size=md_settings["reciprocal_batch_size"],
    )
    return k, total, sem, modes


def run_same_potential_md(
    payload: dict[str, np.ndarray], *, md_settings
) -> dict[str, np.ndarray]:
    """Run an audited NVT-to-NVE calculation with the stored QOZ potential."""
    lammps = shutil.which(md_settings.get("lammps_executable", "lmp"))
    launcher = shutil.which(md_settings.get("mpi_launcher", "mpirun"))
    if lammps is None or launcher is None:
        raise FileNotFoundError("LAMMPS and an MPI launcher are required for MD.")

    identifier = str(payload["state_id"].item())
    workdir = CANDIDATE_DIR / "md_work" / identifier
    workdir.mkdir(parents=True, exist_ok=True)
    table_points, cutoff_angstrom = _write_lammps_pair_table(
        workdir / "al_al.table",
        np.asarray(payload["r_bohr"], dtype=float),
        np.asarray(payload["vii_r_ha"], dtype=float),
        r_retain_max_bohr=payload["r_bohr"][-1],
    )
    n_i = float(payload["ion_density_bohr3"])
    zbar = float(payload["zbar_partition"])
    mass_u = 26.9815385
    mass_ratio = (
        physical_constants["atomic mass constant"][0]
        / physical_constants["electron mass"][0]
    )
    atomic_time_ps = physical_constants["atomic unit of time"][0] * 1.0e12
    omega_p_au = np.sqrt(4.0 * np.pi * n_i * zbar**2 / (mass_u * mass_ratio))
    dt_omega = max(
        md_settings["timestep_omega_p_inv"],
        md_settings["min_timestep_fs"] * 1e-3 / atomic_time_ps * omega_p_au,
    )
    timestep_ps = dt_omega / omega_p_au * atomic_time_ps
    thermostat_damp_ps = 0.5 / omega_p_au * atomic_time_ps
    equilibration_steps = round(md_settings["equilibration_omega_p_inv"] / dt_omega)
    production_steps = round(md_settings["production_omega_p_inv"] / dt_omega)
    rdf_every, rdf_repeat = max(1, production_steps // 1000), 50
    rdf_block_steps = rdf_every * rdf_repeat
    lattice_angstrom = (4.0 / (n_i / BOHR_TO_ANGSTROM**3)) ** (1.0 / 3.0)
    seed = 20260825 + sum((i + 1) * ord(char) for i, char in enumerate(identifier))
    temperature_k = float(payload["ti_ev"]) * EV_TO_KELVIN
    cells = md_settings["cells_per_axis"]
    thermostat_fix = (
        f"fix             thermostat all nvt temp {temperature_k:.8f} "
        f"{temperature_k:.8f} {thermostat_damp_ps:.12e}"
    )
    rdf_fix = (
        f"fix             rdf all ave/time {rdf_every} {rdf_repeat} "
        f"{rdf_block_steps} c_gr[*] mode vector ave one file rdf_blocks.dat"
    )
    input_text = f"""# Same-potential MD for {identifier}
units           metal
dimension       3
boundary        p p p
atom_style      atomic
lattice         fcc {lattice_angstrom:.12f}
region          box block 0 {cells} 0 {cells} 0 {cells} units lattice
create_box      1 box
create_atoms    1 box
mass            1 {mass_u:.10f}
pair_style      table linear {table_points}
pair_coeff      1 1 al_al.table AL_AL {cutoff_angstrom:.12f}
neighbor        2.0 bin
neigh_modify    delay 0 every 1 check yes
velocity        all create {temperature_k:.8f} {seed} mom yes rot no dist gaussian
timestep        {timestep_ps:.12e}
thermo          1000
thermo_style    custom step temp pe ke etotal press density
thermo_modify   flush yes
{thermostat_fix}
run             {equilibration_steps}
unfix           thermostat
reset_timestep  0
fix             integrator all nve
compute         gr all rdf {md_settings['rdf_bins']} 1 1
{rdf_fix}
dump            snapshots all custom {rdf_block_steps} trajectory.lammpstrj id x y z
dump_modify     snapshots sort id
run             {production_steps}
"""
    (workdir / "in.al_md").write_text(input_text, encoding="utf-8")
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    started = time.perf_counter()
    rdf_path = workdir / "rdf_blocks.dat"
    log_path = workdir / "log.lammps"
    trajectory_path = workdir / "trajectory.lammpstrj"
    # Fresh electronic states imply fresh pair tables. An old completed log
    # does not certify that its trajectory used these same potentials.
    with (workdir / "screen.log").open("w", encoding="utf-8") as screen:
        subprocess.run(
            [
                launcher,
                "-np",
                str(md_settings["mpi_processes_per_md_case"]),
                lammps,
                "-in",
                "in.al_md",
                "-log",
                "log.lammps",
            ],
            cwd=workdir,
            env=environment,
            stdout=screen,
            stderr=subprocess.STDOUT,
            check=True,
        )
    radius, g_blocks = _read_lammps_rdf(rdf_path)
    positions, box_length_bohr = _read_lammps_trajectory(trajectory_path)
    k, sii, sii_sem, vectors_per_bin = _direct_structure_factor(
        positions,
        box_length_bohr,
        min(md_settings["k_max_bohr_inv"], float(payload["k_bohr_inv"][-1])),
        md_settings=md_settings,
    )
    drift, mean_temperature, version = _read_lammps_nve_audit(log_path)
    return {
        "md_r_bohr": radius,
        "md_gii_r": np.mean(g_blocks, axis=0),
        "md_gii_block_sem": np.std(g_blocks, axis=0, ddof=1)
        / np.sqrt(g_blocks.shape[0]),
        "md_k_bohr_inv": k,
        "md_sii_k": sii,
        "md_sii_block_sem": sii_sem,
        "md_sii_vectors_per_bin": vectors_per_bin,
        "md_box_length_bohr": np.asarray(box_length_bohr),
        "md_atoms": np.asarray(4 * md_settings["cells_per_axis"] ** 3),
        "md_rdf_blocks": np.asarray(g_blocks.shape[0]),
        "md_timestep_omega_p_inv": np.asarray(dt_omega),
        "md_timestep_ps": np.asarray(timestep_ps),
        "md_equilibration_steps": np.asarray(equilibration_steps),
        "md_production_steps": np.asarray(production_steps),
        "md_equilibration_omega_p_inv": np.asarray(
            md_settings["equilibration_omega_p_inv"]
        ),
        "md_production_omega_p_inv": np.asarray(md_settings["production_omega_p_inv"]),
        "md_ensemble_sequence": np.asarray("NVT->NVE"),
        "md_structure_factor_estimator": np.asarray(
            "complete periodic reciprocal-shell and trajectory-frame average"
        ),
        "md_sii_uncertainty_definition": np.asarray(
            "SEM across shell-averaged saved production frames"
        ),
        "md_trajectory_frames": np.asarray(positions.shape[0]),
        "md_nve_relative_energy_drift": np.asarray(drift),
        "md_nve_mean_temperature_k": np.asarray(mean_temperature),
        "md_lammps_version": np.asarray(version),
        "md_reused_existing_run": np.asarray(False),
        "md_elapsed_s": np.asarray(time.perf_counter() - started),
    }


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_schorner_et_al_2022_al_sii/thumbnail.png"
