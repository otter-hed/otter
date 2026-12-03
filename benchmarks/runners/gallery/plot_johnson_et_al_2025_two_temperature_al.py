"""Two-temperature aluminium: Johnson et al. (2025)"""

from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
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
from otter.data.elements import atomic_weight
from otter.io.files import sha256_file
from otter.io.lammps import read_nve_drift, read_rdf_blocks, write_shifted_force_table
from otter.numerics.constants import BOHR_TO_ANGSTROM, EV_TO_KELVIN
from otter.plotting import grid_figsize, save_figure, set_style

# =============================================================================
# User input
# =============================================================================
ELEMENT = "Al"
RHO_G_CC = 2.7
TI_EV = 1.0
TE_VALUES_EV = (1., 3., 10., 30.)
over_write = {
    "hnc_closure_transform_tol": 0.0025,
}

vmhnc_over_write = {"vmhnc_eta_tol": 1.0e-6}

# Molecular dynamics
RUN_SAME_POTENTIAL_MD = os.environ.get("OTTER_RUN_JOHNSON_SAME_POTENTIAL_MD", "1") != "0"
MAX_PARALLEL_MD_STATES = 1
MD_SETTINGS = {
    "mpi_processes": 10, "cells_per_axis": 8, "rdf_bins": 500,
    "timestep_omega_p_inv": 0.005, "min_timestep_fs": 0.01,
    "equilibration_omega_p_inv": 50., "production_omega_p_inv": 500.,
}
# =============================================================================


def main():
    solved, md, _ = solve_all_states()
    states = {}
    for key, (hnc, vmhnc) in solved.items():
        ion, bridge = hnc["ion"], vmhnc["ion"]
        inside = ion["r"] <= hnc["configuration"]["state_r_max_bohr"]
        states[key] = {
            "r_bohr": ion["r"][inside], "gii_r": ion["gij_r"][0, 0, inside],
            "vmhnc_gii_r": bridge["gij_r"][0, 0, inside],
            "zbar_partition": np.asarray(ion["zbar_partition"]).item(),
            "vmhnc_eta": bridge["vmhnc_eta"],
            "vmhnc_variational_residual": bridge["vmhnc_variational_residual"],
            **md.get(key, {}),
        }
    plot_results(states)


BENCHMARK_ID = "johnson_et_al_2025_two_temperature_al"
OUTPUT_DIR = Path.cwd() / "benchmarks/outputs" / BENCHMARK_ID
REFERENCE_DIR = REFERENCE_DATA / BENCHMARK_ID
MD_INPUT = REFERENCE_DIR / "johnson_al_rdf.in"
STATES = tuple(
    {"state_id": f"{ELEMENT.lower()}_rho{RHO_G_CC:g}_te{te:g}_ti{TI_EV:g}".replace(".", "p"),
     "te_ev": te, "panel": f"Fig. 2({chr(97 + i)})"}
    for i, te in enumerate(TE_VALUES_EV)
)
REFERENCE_METHODS = {"2TTCP HNC+bridge": "o", "DFT-MD": "x", "YOCP HNC+bridge": "s"}


FIGURE_DIR = OUTPUT_DIR / "figures"


def workflow_config(
    state: dict[str, Any],
    *,
    bridge_model: str = "none",
) -> PlasmaWorkflowConfig:
    """Build one IS workflow; only ``bridge_model`` changes between curves."""
    return PlasmaWorkflowConfig(
        elements=[ELEMENT],
        temperature_ev=float(state["te_ev"]),
        ion_temperature_ev=TI_EV,
        rho_g_cc=RHO_G_CC,
        hnc_bridge_model=str(bridge_model),
        **((vmhnc_over_write if bridge_model != "none" else {}) | over_write),
    )


def solve_state(state):
    """Calculate one IS state, then solve both ionic closures on it."""
    config = workflow_config(state, bridge_model="none")
    hnc_workflow = solve_plasma_workflow(config)

    electronic = hnc_workflow["electronic"]
    started = time.perf_counter()
    vmhnc_workflow = continue_plasma_workflow_from_electronic_result(
        workflow_config(state, bridge_model="rosenfeld_ashcroft"),
        electronic_kind=str(electronic["kind"]),
        electronic_result=electronic["species"][0]["result"],
    )
    vmhnc_workflow["runtime_s"] = time.perf_counter() - started
    for workflow, expected in ((hnc_workflow, "none"), (vmhnc_workflow, "rosenfeld_ashcroft")):
        aa = workflow["electronic"]["species"][0]["result"]
        ion = workflow["ion"]
        if not (aa["stage2_converged"] and aa["ext_status"]["converged"] and ion["hnc_converged"]
                and aa.get("threshold_state_status") != "unresolved"):
            raise RuntimeError(f"Unresolved electronic or ionic structure for {state['state_id']}.")
        if ion["hnc_bridge_model"] != expected:
            raise RuntimeError(f"Unexpected closure for {state['state_id']}: expected {expected}.")
    if not np.array_equal(hnc_workflow["ion"]["vii_r"], vmhnc_workflow["ion"]["vii_r"]):
        raise RuntimeError("The two closures produced different pair potentials.")
    return hnc_workflow, vmhnc_workflow


def sample_rdf(workflow, workdir, *, mpi_processes, cells_per_axis, rdf_bins,
               timestep_omega_p_inv, min_timestep_fs, equilibration_omega_p_inv,
               production_omega_p_inv, lammps_executable="lmp", mpi_launcher="mpirun"):
    """Run the Figure 2 MD protocol with this workflow's pair potential."""
    workdir.mkdir(parents=True, exist_ok=True)
    ion = workflow["ion"]
    points, cutoff = write_shifted_force_table(
        workdir / "pair.table", ion["r"], ion["vii_r"],
        r_max_bohr=workflow["configuration"]["state_r_max_bohr"],
        section="PAIR", description="Otter ion-ion pair potential",
    )
    density = np.asarray(ion["n_i"]).item()
    charge = np.asarray(ion["zbar_partition"]).item()
    mass = atomic_weight(workflow["species_symbols"][0])
    mass_ratio = physical_constants["atomic mass constant"][0] / physical_constants["electron mass"][0]
    atomic_time_ps = physical_constants["atomic unit of time"][0] * 1e12
    omega = np.sqrt(4 * np.pi * density * charge**2 / (mass * mass_ratio))
    dt = max(timestep_omega_p_inv, min_timestep_fs * 1e-3 / atomic_time_ps * omega)
    equil_steps = round(equilibration_omega_p_inv / dt)
    prod_steps = round(production_omega_p_inv / dt)
    rdf_every = max(1, prod_steps // 1000)
    if equil_steps < 1 or prod_steps < 100 * rdf_every:
        raise ValueError("The protocol needs equilibration and at least two RDF blocks.")
    deck = MD_INPUT.read_text().format(
        table_points=points, cutoff_angstrom=cutoff, mass_u=mass, cells_per_axis=cells_per_axis,
        lattice_angstrom=(4 / (density / BOHR_TO_ANGSTROM**3)) ** (1 / 3),
        temperature_k=workflow["ion_temperature_ev"] * EV_TO_KELVIN,
        seed=20260825 + round(workflow["temperature_ev"] * 10),
        timestep_ps=dt / omega * atomic_time_ps, thermostat_damp_ps=0.5 / omega * atomic_time_ps,
        equilibration_steps=equil_steps, production_steps=prod_steps, rdf_bins=rdf_bins,
        rdf_every=rdf_every, rdf_block_steps=50 * rdf_every,
    )
    (workdir / "in.rdf").write_text(deck)
    started = time.perf_counter()
    with (workdir / "screen.log").open("w") as screen:
        subprocess.run(
            [mpi_launcher, "-np", str(mpi_processes), lammps_executable, "-in", "in.rdf", "-log", "log.lammps"],
            cwd=workdir, env={**os.environ, "OMP_NUM_THREADS": "1"}, check=True,
            stdout=screen, stderr=subprocess.STDOUT,
        )
    radius, blocks = read_rdf_blocks(workdir / "rdf_blocks.dat", pair_count=1)
    g = blocks[:, :, 0]
    drift, temperature, version = read_nve_drift(workdir / "log.lammps")
    return {
        "md_r_bohr": radius, "md_gii_r": g.mean(axis=0),
        "md_gii_block_sem": g.std(axis=0, ddof=1) / np.sqrt(len(g)),
        "md_atoms": 4 * cells_per_axis**3, "md_rdf_blocks": len(g),
        "md_timestep_omega_p_inv": dt, "md_timestep_ps": dt / omega * atomic_time_ps,
        "md_equilibration_steps": equil_steps, "md_production_steps": prod_steps,
        "md_equilibration_omega_p_inv": equilibration_omega_p_inv,
        "md_production_omega_p_inv": production_omega_p_inv, "md_ensemble_sequence": "NVT->NVE",
        "md_nve_relative_energy_drift": drift, "md_nve_mean_temperature_k": temperature,
        "md_lammps_version": version.removeprefix("LAMMPS ").strip(),
        "md_elapsed_s": time.perf_counter() - started,
    }


def solve_all_states():
    solved, failures = {}, {}
    for state in STATES:
        key = state["state_id"]
        try:
            solved[key] = solve_state(state)
        except Exception as exc:
            failures[key] = f"{type(exc).__name__}: {exc}"
            print(f"{key}: {exc}")
    if not solved:
        raise RuntimeError(f"No converged Johnson states: {failures}")
    md = {}
    if RUN_SAME_POTENTIAL_MD:
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_MD_STATES) as pool:
            jobs = {key: pool.submit(sample_rdf, hnc, OUTPUT_DIR / "md_work" / key,
                                     **MD_SETTINGS) for key, (hnc, _) in solved.items()}
            md = {key: job.result() for key, job in jobs.items()}
    return solved, md, failures


def plot_results(states):
    references, panels = {}, {}
    manifest = json.loads((REFERENCE_DIR / "manifest.json").read_text())
    if manifest["reference_id"] != BENCHMARK_ID or manifest["units"]["column_1"] != "Bohr":
        raise ValueError("Expected Johnson Figure 2 reference radii in Bohr.")
    if manifest["physical_state"] == {"element": ELEMENT, "rho_g_cc": RHO_G_CC, "ti_ev": TI_EV}:
        for record in manifest["files"]:
            panels[record["te_ev"]] = record["panel"]
            path = REFERENCE_DIR / record["path"]
            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"Reference checksum mismatch for {path.name}.")
            values = np.genfromtxt(path, delimiter=",", ndmin=2)
            if values.shape[1] < 2:
                raise ValueError(f"Expected radius and pair distribution in {path.name}.")
            values = values[:, :2]
            references[record["te_ev"], record["method"]] = values[np.isfinite(values).all(axis=1)].T
        if set(references) != {(te, method) for te in (1., 3., 10., 30.) for method in REFERENCE_METHODS}:
            raise ValueError("Incomplete Johnson Figure 2 reference curves.")
    if any(bool(payload.get("md_is_historical", False)) for payload in states.values()):
        print("The archived MD trajectories used an earlier pair potential than the HNC and VMHNC calculations.")

    print(
        f"{'state':24s} {'Otter closure':16s} {'reference':20s} "
        f"{'RMSE':>10s} {'MAE':>10s} {'max':>10s}"
    )
    for definition in STATES:
        state_id = str(definition["state_id"])
        if state_id not in states:
            print(f"{state_id:24s} {'no Otter result':20s}")
            continue
        te_ev = float(definition["te_ev"])
        payload = states[state_id]
        closures = (
            ("HNC", "r_bohr", "gii_r"),
            ("VMHNC", "r_bohr", "vmhnc_gii_r"),
            ("historical MD" if bool(payload.get("md_is_historical", False))
             else "same-potential MD", "md_r_bohr", "md_gii_r"),
        )
        for closure, r_key, g_key in closures:
            if r_key not in payload:
                continue
            r_otter = np.asarray(payload[r_key], dtype=float)
            g_otter = np.asarray(payload[g_key], dtype=float)
            for label in REFERENCE_METHODS:
                if (te_ev, label) not in references:
                    continue
                r_ref, g_ref = references[te_ev, label]
                mask = (r_ref >= r_otter[0]) & (r_ref <= r_otter[-1])
                delta = np.interp(r_ref[mask], r_otter, g_otter) - g_ref[mask]
                print(
                    f"{state_id:24s} {closure:16s} {label:20s} "
                    f"{np.sqrt(np.mean(delta**2)):10.4e} "
                    f"{np.mean(np.abs(delta)):10.4e} "
                    f"{np.max(np.abs(delta)):10.4e}"
                )
        print(
            f"{state_id}: shared IS Zbar={float(payload['zbar_partition']):.8f}, "
            f"VMHNC eta={float(payload['vmhnc_eta']):.8f}, "
            "variational residual="
            f"{float(payload['vmhnc_variational_residual']):.3e}"
        )


    set_style("thesis", palette="bing")
    rows = (len(STATES) + 1) // 2
    fig, axes = plt.subplots(rows, 2, squeeze=False, figsize=grid_figsize(rows, 2),
                             sharex=True, sharey=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (ax, state) in enumerate(zip(axes.flat, STATES)):
        te = state["te_ev"]
        result = states.get(state["state_id"])
        if result is None:
            ax.text(.97, .05, "No Otter result", transform=ax.transAxes,
                    ha="right", va="bottom", color=".25", fontsize=9)
        else:
            r = result["r_bohr"]
            ax.plot(r, result["gii_r"], color="black", lw=2.3, label="Otter IS-QOZ/HNC")
            ax.plot(r, result["vmhnc_gii_r"], color=colors[3], lw=2.1, ls="--",
                    alpha=.9, label="Otter IS-QOZ/VMHNC")
            if "md_gii_r" in result:
                r_md, g_md = result["md_r_bohr"], result["md_gii_r"]
                band = 2 * result["md_gii_block_sem"]
                label = ("Otter MD (old potential)" if result.get("md_is_historical", False)
                         else "Otter IS-potential MD")
                ax.plot(r_md, g_md, color=colors[4], lw=1.9, ls="--", marker="o",
                        ms=2.5, markevery=10, label=label)
                ax.fill_between(r_md, g_md - band, g_md + band, color=colors[4],
                                alpha=.12, linewidth=0, zorder=1)
        for j, (label, marker) in enumerate(REFERENCE_METHODS.items()):
            if (te, label) in references:
                color = ({"color": colors[j]} if marker == "x"
                         else {"edgecolors": colors[j], "facecolors": "none"})
                ax.scatter(*references[te, label], s=40, marker=marker, linewidths=1.3,
                           label=label if i == 0 else "_nolegend_", zorder=3, **color)
        title = (panels[te] + ": " if te in panels else "") + rf"$T_e={te:g}$ eV, $T_i={TI_EV:g}$ eV"
        ax.set(title=title, xlabel=r"$r$ [Bohr]", xlim=(2.5, 8.2), ylim=(-.05, 2.3))
        ax.axhline(1., color=".55", lw=.8, ls=":")
        if i == 0:
            ax.set_ylabel(r"$g_{ii}(r)$")
            ax.legend(fontsize="small", loc="best")
    for unused in list(axes.flat)[len(STATES):]:
        unused.remove()
    title = rf"{ELEMENT}, $\rho={RHO_G_CC:g}$ g cm$^{{-3}}$"
    if panels:
        title += ": Otter versus Johnson et al. (2025)"
        fig.text(.5, .006, "Reference data: Johnson et al. (2025), doi:10.1103/5c29-kdx1.",
                 ha="center", va="bottom", fontsize=7.5)
    fig.suptitle(title, y=.985)
    fig.tight_layout(rect=(0., .025, 1., .95), pad=.55)
    save_figure(fig, FIGURE_DIR / "johnson_et_al_2025_two_temperature_al_gii")
    plt.show()


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_johnson_et_al_2025_two_temperature_al/thumbnail.png"
