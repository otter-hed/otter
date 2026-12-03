"""Starrett--Saumon electronic levels and ionization"""

import json
import time

import numpy as np

from otter import PlasmaWorkflowConfig, solve_plasma_workflow
from otter.data import REFERENCE_DATA
from otter.experimental import SCFeedbackConfig, solve_sc_feedback_workflow
from otter.io.files import sha256_file

# =============================================================================
# User input
# =============================================================================
AL_RHO_G_CC = 2.7
AL_TE_VALUES_EV = (2.0, 6.0, 10.0, 15.0)
AL_TI_VALUES_EV = AL_TE_VALUES_EV
# Fe Hugoniot: density (g/cm³), Te (eV), Ti (eV).
FE_HUGONIOT = ((22.5, 10., 10.), (34.5, 100., 100.), (39.65, 1000., 1000.), (34.37, 5000., 5000.))
# Hot iron required 13 SC iterations with this mixing fraction.
SC_CONTROLS = SCFeedbackConfig(max_outer=16, v_corr_mix=0.5)
TF_AA_OVERRIDES = {"mu_bounds": (-2000., 200.)}
over_write = {"hnc_closure_transform_tol": 0.0025}
# =============================================================================


def main():
    paper = load_reference_tables()
    for state in state_definitions():
        config = workflow_config(state)
        is_result, sc_result, _, _ = solve_pair(config)
        print(f"\n{state['element']}, {config.rho_g_cc:g} g/cm³, Te={config.temperature_ev:g}, Ti={config.ion_temperature_ev:g} eV")
        table = paper["Table II"] if state["element"] == "Al" else paper["Table III"]
        match = (table["temperature_ev"] == config.temperature_ev) & (config.ion_temperature_ev == config.temperature_ev)
        match &= (config.rho_g_cc == 2.7 if state["element"] == "Al"
                  else table["rho_g_cc"] == config.rho_g_cc)
        for ref in table[match]:
            print(f"Paper  Z* = {ref['zstar']:g}  Zbar = {ref['zbar']:g}")
        if state["element"] == "Al" and config.rho_g_cc == 2.7 and config.ion_temperature_ev == config.temperature_ev:
            levels = paper["Table I"]
            for row in levels[levels["temperature_ev"] == config.temperature_ev]:
                if row["is_bound"]:
                    print(f"Paper {row['shell']:>3}  E = {row['energy_ha']:g} Ha"
                          f"  M(E) = {row['m_weight']:g}  gamma = {row['gamma_ha']:g} Ha")
                else:
                    print(f"Paper {row['shell']:>3}  unbound")
        for model, result in (("IS", is_result), ("SC", sc_result)):
            aa = result["electronic"]["species"][0]["result"]
            if not aa["stage2_converged"] or aa.get("threshold_state_status") == "unresolved":
                raise RuntimeError(f"{model}: electronic state is unresolved.")
            print(f"{model}  Z* = {aa['n0'] / aa['meta']['n_i_bohr3']:.4f}"
                  f"  Zbar = {aa['zbar_partition']:.4f}")
            if state["electronic_model"] == "qm":
                gamma = aa["meta"].get("ion_gamma_final", aa.get("ion_gamma"))
                print(f"gamma = {gamma:.5g} Ha")
                print("level     E [Ha]       M(E)")
                energies = aa["bound_energy_ha"]
                for row, col in zip(*np.where(np.isfinite(energies) & (energies < 0))):
                    ell = int(aa["bound_l_list"][row])
                    n = int(aa["bound_n_index"][col]) + ell
                    shell = f"{n}{'spdf'[ell]}" if ell < 4 else f"n={n},l={ell}"
                    print(f"{shell:>4} {energies[row, col]:10.5f} {aa['bound_m'][row, col]:10.5f}")


def state_definitions():
    return [
        {"element": "Al", "rho_g_cc": AL_RHO_G_CC, "temperature_ev": te, "ion_temperature_ev": ti, "electronic_model": "qm"}
        for te, ti in zip(AL_TE_VALUES_EV, AL_TI_VALUES_EV, strict=True)
    ] + [
        dict(element="Fe", rho_g_cc=rho, temperature_ev=te, ion_temperature_ev=ti, electronic_model="tf")
        for rho, te, ti in FE_HUGONIOT
    ]


def workflow_config(state):
    options = dict(over_write)
    if state["electronic_model"] == "tf":
        # The hot Fe sequence extends below the usual chemical-potential bracket.
        options["electronic_model"] = "tf"
        options["aa_overrides"] = TF_AA_OVERRIDES | options.get("aa_overrides", {})
    return PlasmaWorkflowConfig(
        elements=[state["element"]], rho_g_cc=state["rho_g_cc"],
        temperature_ev=state["temperature_ev"], ion_temperature_ev=state.get("ion_temperature_ev", state["temperature_ev"]),
        **options,
    )


def solve_pair(config):
    started = time.perf_counter()
    ion_sphere = solve_plasma_workflow(config)
    is_done = time.perf_counter()
    feedback = solve_sc_feedback_workflow(config, ion_sphere, feedback_cfg=SC_CONTROLS)
    if not feedback["sc_feedback"]["converged"]:
        raise RuntimeError(f"SC feedback did not converge at {config.temperature_ev:g} eV.")
    return ion_sphere, feedback, is_done - started, time.perf_counter() - is_done


def load_reference_tables():
    directory = REFERENCE_DATA / "starrett_saumon_2013_electronic"
    manifest = json.loads((directory / "manifest.json").read_text())
    tables = {}
    for entry in manifest["files"]:
        path = directory / entry["path"]
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Reference checksum mismatch for {path.name}.")
        tables[entry["source_table"]] = np.genfromtxt(
            path, names=True, delimiter=",", dtype=None, encoding="utf-8",
        )
    return tables


if __name__ == "__main__":
    main()
