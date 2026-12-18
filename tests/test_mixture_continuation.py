"""Mixture workflow regression tests at the electronic/ionic boundary."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

import otter.workflows as wf
from otter.io.state import StateExportOptions, build_state_arrays
from otter.ionic.validation import validated_mixture


@pytest.fixture(scope="module")
def binary():
    """A short, neutral high-density TF mixture with a real QOZ/HNC solution."""
    cfg = wf.PlasmaWorkflowConfig(
        formula="CH2", rho_g_cc=5.0, temperature_ev=10.0, ion_temperature_ev=10.0,
        electronic_model="tf", species_parallel_jobs=1, qoz_linear_n_points=512,
        show_progress=False,
    )
    return cfg, wf.solve_plasma_workflow(cfg)


def resume(cfg, state, **kwargs):
    return wf.continue_plasma_workflow_from_electronic_result(
        cfg, electronic_kind="mixture", electronic_result=state, **kwargs,
    )


def prepare(cfg, state):
    return wf.prepare_multicomponent_ion_structure_from_electronic_result(
        cfg, electronic_kind="mixture", electronic_result=state,
    )


@pytest.mark.parametrize("changes", [
    {"formula": "H2C"}, {"formula": "CH"}, {"temperature_ev": 11.0},
    {"rho_g_cc": 4.0}, {"electronic_model": "qm"}, {"xc_model": "pbe"},
])
@pytest.mark.parametrize("operation", [prepare, resume])
def test_reuse_rejects_different_material_or_state(binary, changes, operation):
    cfg, workflow = binary
    with pytest.raises(ValueError, match="match"):
        operation(replace(cfg, ion_temperature_ev=None, **changes),
                  workflow["electronic"]["result"])


def test_species_identity_inside_aa_and_equivalent_stoichiometry(binary):
    cfg, workflow = binary
    state = deepcopy(workflow["electronic"]["result"])
    result = resume(replace(cfg, formula="C2H4", ion_temperature_ev=None), state)
    assert result["species_symbols"] == ["C", "H"]
    state["species"][0]["result"]["meta"]["Z"] = 1
    with pytest.raises(ValueError, match="nuclear charge"):
        prepare(cfg, state)


@pytest.mark.parametrize("field", ["mu_residual_max_ha", "final_mu_residual_max_ha"])
@pytest.mark.parametrize("residual", [2e-5, np.nan, np.inf])
def test_previous_success_cannot_override_new_tolerance(binary, field, residual):
    cfg, workflow = binary
    state = deepcopy(workflow["electronic"]["result"])
    state["meta"][field] = residual
    with pytest.raises(RuntimeError, match=field):
        prepare(replace(cfg, mu_e_tol=1e-5), state)


def test_recheck_returned_species_mu_and_charge_signature(binary):
    cfg, workflow = binary
    state = deepcopy(workflow["electronic"]["result"])
    original = prepare(cfg, state)
    state["species"][0]["result"]["zbar_partition"] *= 1.005
    with pytest.raises(ValueError, match="does not match the supplied electronic"):
        resume(cfg, state, multicomponent_preparation=original)
    state["species"][0]["result"]["mu"] += 0.1
    with pytest.raises(RuntimeError, match="Returned AA common-mu"):
        prepare(cfg, state)


@pytest.mark.parametrize("scope", ["aa_overrides", "species_overrides"])
def test_fixed_mu_is_reserved_for_post_root_stages(binary, scope):
    cfg, _ = binary
    override = {"full_fixed_mu_ha": 0.1}
    if scope == "species_overrides":
        override = {"h": override}
    with pytest.raises(ValueError, match="full_fixed_mu_ha"):
        wf.solve_plasma_workflow(replace(cfg, **{scope: override}))


def test_equal_source_charge_errors_do_not_cancel(binary):
    cfg, workflow = binary
    state = deepcopy(workflow["electronic"]["result"])
    aa = state["species"][0]["result"]
    r = aa["r"]
    bump = np.exp(-((r - 2 * aa["r_ws"]) / 0.3)**2)
    bump /= wf.radial_charge_trapezoid(r, bump)
    aa["n_full"] += bump
    aa["n_ext"] += bump
    with pytest.raises(RuntimeError, match=r"C: full charge.*C: external charge"):
        prepare(cfg, state)


def test_workflow_honors_strict_hnc_closure_at_every_stage(binary):
    cfg, workflow = binary
    strict = replace(cfg, hnc_closure_transform_tol=1e-15, hnc_potential_scales=(1.,),
                     hnc_adaptive_continuation=False, hnc_fallback_mixing_scheme=None)
    state = workflow["electronic"]["result"]
    with pytest.raises(RuntimeError, match="closure mismatch"):
        resume(replace(strict, hnc_require_converged=True), state)
    ion = resume(replace(strict, hnc_require_converged=False), state)["ion"]
    assert ion["closure_transform_tol"] == strict.hnc_closure_transform_tol
    assert ion["closure_transform_max_abs"] > ion["closure_transform_tol"]
    assert not ion["hnc_converged"]
    assert all(stage["closure_transform_tol"] == strict.hnc_closure_transform_tol
               and not stage["converged"] for stage in ion["stage_meta"])


@pytest.mark.parametrize("field", [
    "mu_residual_max_ha", "final_mu_residual_max_ha", "hnc_output_residual",
    "closure_transform_max_abs",
])
def test_benchmark_rejects_nonfinite_residual(binary, field):
    cfg, workflow = binary
    workflow = deepcopy(workflow)
    section = (
        workflow["electronic"]["result"]["meta"]
        if field.startswith(("mu", "final")) else workflow["ion"]
    )
    section[field] = np.nan
    with pytest.raises(RuntimeError):
        validated_mixture(
            workflow, species_symbols=("C", "H"), mu_e_tol_ha=cfg.mu_e_tol,
            hnc_tol=cfg.hnc_tol, hnc_closure_tol=cfg.resolved_hnc_closure_tol,
        )


def test_legacy_fixed_mu_root_rejected_but_external_fixed_mu_allowed(binary):
    cfg, workflow = binary
    state = deepcopy(workflow["electronic"]["result"])
    assert state["species"][0]["result"]["meta"]["fixed_is_mu_used"]
    state["species"][0]["full_only_result"]["meta"]["fixed_is_mu_used"] = True
    with pytest.raises(ValueError, match="root used a fixed chemical potential"):
        prepare(cfg, state)


@pytest.mark.parametrize("scales", [
    (), (0.1, 0.8), (0.2, 0.2, 1.0), (0.0, 1.0), (np.nan, 1.0), (1.1,),
])
def test_mixture_hnc_requires_full_potential(binary, scales):
    cfg, _ = binary
    with pytest.raises(ValueError, match="hnc_potential_scales"):
        replace(cfg, hnc_potential_scales=scales)


def test_partial_strength_is_only_exported_for_diagnostics(binary):
    cfg, workflow = binary
    partial = deepcopy(workflow)
    partial["ion"]["stage_meta"][-1]["potential_scale"] = 0.8
    with pytest.raises(RuntimeError, match="HNC"):
        validated_mixture(
            partial, species_symbols=("C", "H"), mu_e_tol_ha=cfg.mu_e_tol,
            hnc_tol=cfg.hnc_tol, hnc_closure_tol=cfg.resolved_hnc_closure_tol,
        )
    with pytest.raises(ValueError, match="HNC"):
        build_state_arrays(partial)
    options = StateExportOptions(require_converged_hnc=False)
    assert "sij_k" in build_state_arrays(partial, options=options)


@pytest.mark.parametrize("field", [
    "volume_bohr3", "n_i", "vbar_bohr3", "volume_weights", "n_i_bohr3",
])
def test_reuse_and_export_reject_inconsistent_cell_volumes(binary, field):
    cfg, workflow = binary
    changed = deepcopy(workflow)
    state = changed["electronic"]["result"]
    entry = state["species"][0]
    if field == "volume_bohr3":
        entry[field] *= 1.2
    elif field == "volume_weights":
        state[field][0] *= 1.2
    elif field == "vbar_bohr3":
        state["meta"][field] *= 1.2
    elif field == "n_i_bohr3":
        entry["result"]["meta"][field] *= 1.2
    else:
        entry["result"][field] *= 1.2
    with pytest.raises(ValueError, match="volume|density"):
        prepare(cfg, state)
    with pytest.raises(ValueError, match="volume|density"):
        build_state_arrays(changed)


@pytest.mark.parametrize("cached_charge", [False, True])
def test_actual_screening_profile_precedes_cached_charge(binary, cached_charge):
    cfg, workflow = binary
    state = deepcopy(workflow["electronic"]["result"])
    cached = prepare(cfg, state)
    aa = state["species"][0]["result"]
    aa.pop("q_scr_all", None)
    if cached_charge:
        aa["q_scr_all"] = aa["zbar_partition"]
    aa["n_scr"] *= 1.2
    with pytest.raises(RuntimeError, match="native screening charge"):
        prepare(cfg, state)
    with pytest.raises(RuntimeError, match="native screening charge"):
        resume(cfg, state, multicomponent_preparation=cached)


def test_changed_is_common_mu_rejected_before_feedback(binary):
    from otter.experimental.sc_feedback import solve_sc_feedback_workflow

    cfg, workflow = binary
    changed = deepcopy(workflow)
    state = changed["electronic"]["result"]
    state["mu_common_ha"] += 0.1
    with pytest.raises(RuntimeError, match="IS AA mean"):
        resume(replace(cfg, ion_temperature_ev=None), state)
    with pytest.raises(RuntimeError, match="IS AA mean"):
        solve_sc_feedback_workflow(cfg, changed)


def test_coherently_rescaled_cells_must_reproduce_mass_density(binary):
    cfg, workflow = binary
    state = deepcopy(workflow["electronic"]["result"])
    state["meta"]["vbar_bohr3"] *= 1.2
    for sp in state["species"]:
        sp["volume_bohr3"] *= 1.2
        aa = sp["result"]
        for record in (sp, aa, aa["meta"]):
            for key in ("r_ws", "r_ws_bohr"):
                if key in record:
                    record[key] *= np.cbrt(1.2)
            for key in ("n_i", "n_i_bohr3"):
                if key in record:
                    record[key] /= 1.2
    with pytest.raises(ValueError, match="mass density from AA volumes"):
        prepare(cfg, state)
