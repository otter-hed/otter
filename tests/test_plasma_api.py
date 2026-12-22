"""Check plasma inputs, solver selection and saved state fields."""

import json

import numpy as np
import pytest

import otter


def test_plasma_requires_named_inputs():
    with pytest.raises(TypeError, match="positional"):
        otter.Plasma(2.7, 10.0, formula="Al")

    plasma = otter.Plasma(formula="Al", rho_g_cc=2.7, Te_ev=10.0, Ti_ev=5.0)
    assert (plasma.rho_g_cc, plasma.Te_ev, plasma.Ti_ev) == (2.7, 10.0, 5.0)


@pytest.mark.parametrize(
    "composition, message",
    [
        ({}, "formula.*elements"),
        ({"formula": ""}, "non-empty"),
        ({"formula": "  "}, "non-empty"),
        ({"formula": "", "elements": ["Al"]}, "not both"),
        ({"formula": "  ", "counts": [1.0]}, "not both"),
        ({"formula": "Al", "elements": ["Al"]}, "not both"),
        ({"counts": [1.0]}, "elements"),
    ],
)
def test_invalid_composition_explains_the_expected_input(composition, message):
    with pytest.raises(ValueError, match=message):
        otter.Plasma(**composition, rho_g_cc=2.7, Te_ev=10.0)


@pytest.mark.parametrize("method", ["prepare_qoz", "solve_from_electronic"])
@pytest.mark.parametrize(
    "payload",
    [
        {"electronic": {"kind": "mixture", "result": {}}, "ion": None},
        {"kind": "mixture"},
        {"result": {}},
        {"kind": "mixture", "result": None},
        None,
    ],
)
def test_reuse_explains_which_result_to_pass(method, payload):
    plasma = otter.Plasma(formula="CH1.36", rho_g_cc=5.0, Te_ev=10.0)
    with pytest.raises(ValueError, match=r'result\["electronic"\]'):
        getattr(plasma, method)(payload)


@pytest.mark.parametrize(
    "formula, symbols, counts",
    [
        ("Al", ["Al"], [1.0]),
        ("CH1.36", ["C", "H"], [1.0, 1.36]),
        ("C10H8O4", ["C", "H", "O"], [10.0, 8.0, 4.0]),
        ("H0.25C2H0.5", ["H", "C"], [0.75, 2.0]),
    ],
)
def test_formula_dispatches_once(monkeypatch, formula, symbols, counts):
    calls = []

    def solve(cfg):
        calls.append(cfg)
        if len(symbols) == 1:
            return {"mu": 0.1, "r_ws": 1.5}
        return {
            "species": [
                dict(
                    element=s,
                    count=n,
                    x=n / sum(counts),
                    r_ws_bohr=1.5,
                    result={"mu": 0.1},
                )
                for s, n in zip(symbols, counts, strict=True)
            ],
            "meta": {"root_success": True},
        }

    plasma = otter.Plasma(formula=formula, rho_g_cc=2.3, Te_ev=10.0)
    target = (
        "solve_full_then_external"
        if len(symbols) == 1
        else "solve_mixture_full_then_ext"
    )
    monkeypatch.setattr(otter.plasma, target, solve)
    result = plasma.solve()
    (cfg,) = calls
    assert (cfg.temperature_ev, cfg.rho_g_cc) == (10.0, 2.3)
    if len(symbols) == 1:
        assert cfg.element == symbols[0]
    else:
        assert list(cfg.species) == symbols
        assert list(cfg.counts) == counts
        assert cfg.species_parallel_jobs == len(symbols)
        assert cfg.species_parallel_backend == "process"
        assert result["configuration"]["species_parallel_backend"] == "process"
    assert plasma.electronic_model == "qm" and plasma.xc_model == "dirac"
    assert result["species_symbols"] == symbols
    assert result["species_counts"] == counts
    assert result["ion"] is None
    assert result["temperature_ev"] == 10.0
    assert result["ion_temperature_ev"] is None
    assert result["citation_keys"] == list(plasma.citation_keys)


@pytest.mark.parametrize(
    "formula",
    ["C0H", "CH0.0", "CH1.", "CH.5", "CH1.2.3", "CH-1", "C" + "9" * 400],
)
def test_invalid_formula_counts(formula):
    with pytest.raises(ValueError):
        otter.Plasma(formula=formula, rho_g_cc=2.3, Te_ev=10.0)


def test_decimal_formula_matches_explicit_mixture_and_state(tmp_path):
    options = dict(
        Te_ev=10.0,
        rho_g_cc=5.0,
        electronic_model="tf",
        species_parallel_jobs=1,
        show_progress=False,
    )
    path = tmp_path / "ch.npz"
    plasma = otter.Plasma(
        formula="CH1.36",
        **options,
        save_state_npz=True,
        save_state_path=path,
        state_export_profile="electronic_summary",
    )
    result = plasma.solve()
    assert result["saved_paths"]["state_npz"] == str(path)
    state = otter.load_plasma_state(path)
    metadata = json.loads(state["metadata_json"].item())
    snapshot = result["configuration"]
    assert snapshot["temperature_ev"] == 10.0 and snapshot["ion_temperature_ev"] is None
    assert not {"Te_ev", "Ti_ev"} & snapshot.keys()
    assert metadata["configuration"]["temperature_ev"] == 10.0
    assert metadata["configuration_nondefault"]["temperature_ev"] == 10.0
    np.testing.assert_array_equal(state["species_counts"], [1.0, 1.36])
    for weights in ({"counts": [1.0, 1.36]}, {"number_fraction": [1.0, 1.36]}):
        other = otter.Plasma(elements=["C", "H"], **weights, **options)
        reused = other.solve_from_electronic(result["electronic"])
        entries = reused["electronic"]["species"]
        assert [sp["element"] for sp in entries] == ["C", "H"]
        for i, sp in enumerate(entries):
            assert (
                sp["result"] is reused["electronic"]["result"]["species"][i]["result"]
            )
            assert (
                sp["result"]["r"] is result["electronic"]["species"][i]["result"]["r"]
            )
        assert reused["ion"] is None


def test_removed_entry_points_and_temperature_names():
    removed = {
        "PlasmaConfig",
        "PlasmaWorkflowConfig",
        "run_formula_workflow",
        "solve_plasma_workflow",
        "continue_plasma_workflow_from_electronic_result",
        "prepare_multicomponent_ion_structure_from_electronic_result",
        "PreparedMulticomponentIonStructure",
    }
    for module in (otter, otter.plasma):
        assert "Plasma" in module.__all__
        assert removed.isdisjoint(vars(module))
        assert removed.isdisjoint(module.__all__)
    for old in ("temperature_ev", "ion_temperature_ev"):
        with pytest.raises(TypeError, match=old):
            otter.Plasma(formula="Al", Te_ev=10.0, rho_g_cc=2.7, **{old: 5.0})
