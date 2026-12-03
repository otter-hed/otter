"""Final electronic evidence must survive gates, spectra and saved states."""
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from otter.electronic.mixture import _species_result_eligibility
from otter.workflows import (
    PlasmaWorkflowConfig, _validate_electronic_for_ion_structure,
)


def accepted_state():
    return dict(converged=True, stage2_converged=True, mu=.1,
                threshold_state_status='resolved',
                ext_status=dict(enabled=True, converged=True))


def validate(state, *, allow=False):
    cfg = PlasmaWorkflowConfig(formula='H', temperature_ev=10., rho_g_cc=1.)
    _validate_electronic_for_ion_structure(
        replace(cfg, allow_unconverged_aa=allow),
        electronic_kind='single_species', electronic_result=state,
        species_entries=[dict(element='H', result=state)],
    )


@pytest.mark.parametrize('fields,reason,message', [
    ({'continuum_matching_window_full_valid': False},
     'full_matching_invalid', 'returned full potential'),
    ({'ext_status': {'converged': True,
                     'continuum_matching_window_ext_valid': False}},
     'external_matching_invalid', "external density's input potential"),
    ({'bound_basis_saturated': True},
     'bound_basis_saturated', 'enlarge the bound basis'),
])
def test_production_gate_rejects_explicit_final_failures(fields, reason, message):
    state = accepted_state() | fields
    original = deepcopy(state)
    assert _species_result_eligibility(state, require_external=True) == (
        False, (reason,))
    with pytest.raises(RuntimeError, match=message):
        validate(state)
    validate(state, allow=True)
    assert state == original and state['converged'] is True


@pytest.mark.parametrize('fields,reason', [
    ({'continuum_matching_window_full_valid': np.bool_(False)}, 'full_matching_invalid'),
    ({'bound_basis_saturated': np.bool_(True)}, 'bound_basis_saturated'),
])
def test_full_only_root_and_cache_reject_failed_native_markers(fields, reason):
    assert _species_result_eligibility(accepted_state() | fields) == (False, (reason,))


def test_external_failure_does_not_invalidate_full_only_root():
    state = accepted_state()
    state['ext_status']['continuum_matching_window_ext_valid'] = False
    assert _species_result_eligibility(state) == (True, ())


@pytest.mark.parametrize('key,value,reason', [
    ('continuum_matching_window_full_valid', False, 'full_matching_invalid'),
    ('continuum_matching_window_ext_valid', False, 'external_matching_invalid'),
    ('bound_basis_saturated', True, 'bound_basis_saturated'),
])
def test_serialized_metadata_is_used_when_direct_marker_is_missing(key, value, reason):
    state = accepted_state() | {'meta': {key: value}, key: None}
    assert _species_result_eligibility(state, require_external=True) == (False, (reason,))


def test_final_marker_precedence_and_earlier_failures():
    state = accepted_state() | dict(
        continuum_matching_window_full_valid=True,
        continuum_matching_window_ext_valid=False,
        bound_basis_saturated=False,
        final_state_map_error=1.,
        meta={'continuum_matching_window_full_valid': False,
              'bound_basis_saturated': True},
        history=[{'continuum_matching_window_full_valid': False}],
    )
    state['ext_status'].update(
        continuum_matching_window_ext_valid=True,
        continuum_matching_window_ext_output_valid=False,
        map_err=1.,
        history=[{'continuum_matching_window_ext_valid': False}],
    )
    # The fresh external input check supersedes a stale top-level marker.
    # An unevaluated output potential and raw residual are not new gates.
    validate(state)
    assert _species_result_eligibility(state, require_external=True) == (True, ())


def test_legacy_missing_evidence_remains_unknown():
    from otter._workflow_results import electronic_result_diagnostics

    state = accepted_state()
    state['history'] = [{'continuum_matching_window_full_valid': False}]
    assert _species_result_eligibility(state, require_external=True) == (True, ())
    assert all(value is None for value in electronic_result_diagnostics(state).values())


def test_returned_spectrum_retains_partial_search_and_matching_evidence(monkeypatch):
    from otter.electronic import spectra
    from test_electronic_spectrum import atomic_state, fake_continuum

    fake_continuum(monkeypatch)
    state = atomic_state()
    state.update(
        bound_basis_mode='manual', bound_basis_saturated=True,
        bound_basis_l_list=np.array([0, 1]),
        bound_basis_n_states_by_l=np.array([2, 1]),
        bound_auto_search={'enabled': False, 'capacity_checked': False},
        continuum_matching_window_full_valid=False,
    )
    result = spectra.compute_electronic_spectrum(
        state, np.array([.1, .2]), l_max=2, max_energy_step_ha=.1)
    evidence = result['meta']['input_scf']
    assert evidence['bound_basis_saturated'] is True
    assert evidence['continuum_matching_window_full_valid'] is False
    assert evidence['bound_basis_mode'] == 'manual'
    assert evidence['certified_by_spectral_postprocessing'] is False
    np.testing.assert_array_equal(evidence['bound_basis_n_states_by_l'], [2, 1])
    evidence['bound_basis_n_states_by_l'][0] = 99
    evidence['bound_auto_search']['capacity_checked'] = True
    assert state['bound_basis_n_states_by_l'][0] == 2
    assert state['bound_auto_search']['capacity_checked'] is False


@pytest.mark.parametrize('automatic', [False, True])
def test_spectrum_preserves_recorded_complete_or_unknown_search(monkeypatch, automatic):
    from otter.electronic import spectra
    from test_electronic_spectrum import atomic_state, fake_continuum

    fake_continuum(monkeypatch)
    state = atomic_state()
    if automatic:
        state['meta'] = {'bound_basis_saturated': False,
                         'bound_auto_search': {'enabled': True, 'capacity_checked': True}}
    evidence = spectra.compute_electronic_spectrum(
        state, np.array([.1, .2]), l_max=2, max_energy_step_ha=.1)['meta']['input_scf']
    if automatic:
        assert evidence['bound_basis_saturated'] is False
        assert evidence['bound_auto_search']['capacity_checked'] is True
    else:
        assert evidence['bound_basis_saturated'] is None
        assert evidence['bound_auto_search'] is None


def test_native_save_preserves_actual_diagnostics_over_supplied_metadata(tmp_path):
    from otter.io.results import save_full_external_data

    state = accepted_state() | dict(
        r=np.linspace(.01, 2., 8), bound_basis_saturated=True,
        bound_basis_l_list=np.array([0, 1]),
        bound_basis_n_states_by_l=np.array([2, 1]),
    )
    state['ext_status']['continuum_matching_window_ext_valid'] = False
    paths = save_full_external_data(
        output_dir=tmp_path, element_symbol='H', z=1, temperature_ev=10.,
        rho_g_cc=1., result=state, metadata={'bound_basis_saturated': False},
    )
    with np.load(paths['data_npz'], allow_pickle=False) as saved:
        evidence = json.loads(saved['meta_json'].item())
        assert evidence['bound_basis_saturated'] is True
        assert evidence['continuum_matching_window_ext_valid'] is False
        assert evidence['bound_basis_n_states_by_l'] == [2, 1]
        np.testing.assert_array_equal(saved['r'], state['r'])
    with pytest.raises(RuntimeError, match='enlarge the bound basis'):
        validate(accepted_state() | {'meta': evidence})


@pytest.mark.parametrize('profile', ['electronic_summary', 'complete'])
@pytest.mark.parametrize('n_species', [1, 2])
def test_portable_metadata_roundtrip_retains_final_diagnostics(
    tmp_path, profile, n_species,
):
    from otter.io.state import StateExportOptions, load_plasma_state, save_plasma_state
    from test_state_io import _synthetic_workflow

    workflow = _synthetic_workflow(n_species)
    electronic = workflow['electronic']['result']
    state = electronic if n_species == 1 else electronic['species'][0]['result']
    state.update(
        continuum_matching_window_full_valid=False,
        bound_basis_mode='auto', bound_basis_saturated=False,
        bound_basis_l_list=np.array([0, 1]),
        bound_basis_n_states_by_l=np.array([3, 2]),
        bound_auto_search={'enabled': True, 'capacity_checked': True},
        stage2_cont_e_max_final=17., pa_charge_residual=-2e-5,
        history=[{'dn_rel': 9e-3}, {'dn_rel': 2e-7, 'dv_rel': 4e-7}],
        mu_root_diagnostics={'charge_residual_e': -1e-12},
        full_resonance_peaks=[{'l': 1, 'peak_ha': .02, 'fwhm_ha': None}],
        full_resonance_undersampled_l=[2],
    )
    state['ext_status'] = {'converged': True, 'continuum_matching_window_ext_valid': False,
                           'continuum_matching_window_ext_output_valid': True}
    path = save_plasma_state(tmp_path/'state.npz', workflow,
                            options=StateExportOptions(profile=profile))
    restored = load_plasma_state(path)
    entries = json.loads(restored['metadata_json'].item())['convergence']['electronic']
    evidence = entries[0]
    assert evidence['cont_stage2_e_max_final'] == 17.
    assert evidence['full_final_dn_rel'] == 2e-7
    assert evidence['mu_charge_residual_e'] == -1e-12
    assert evidence['pa_charge_residual'] == -2e-5
    assert evidence['full_resonance_peaks'][0]['fwhm_ha'] is None
    assert evidence['full_resonance_undersampled_l'] == [2]
    assert evidence['continuum_matching_window_full_valid'] is False
    assert evidence['continuum_matching_window_ext_valid'] is False
    assert evidence['continuum_matching_window_ext_output_valid'] is True
    assert evidence['bound_basis_n_states_by_l'] == [3, 2]
    assert evidence['bound_auto_search']['capacity_checked'] is True
    if n_species == 2:
        assert entries[1]['full_resonance_peaks'] is None
        assert entries[1]['full_resonance_undersampled_l'] is None
        assert entries[1]['bound_auto_search'] is None
        assert entries[1]['continuum_matching_window_full_valid'] is None
    with pytest.raises(RuntimeError, match='returned full potential'):
        validate(accepted_state() | {'meta': evidence})
