from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "runners" / "regenerate_carbon_ionization_levels.py"


def _load_example_module():
    spec = importlib.util.spec_from_file_location("carbon_ionization_levels", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the carbon ionization example module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_carbon_producer_requires_4096_radial_points(monkeypatch) -> None:
    module = _load_example_module()
    assert module.AA_N_POINTS == 2**12
    assert module._configuration(2.0).n_points == 2**12
    assert module.SCHEMA == "otter_carbon_ionization_levels_v3"
    assert np.all(np.diff(module.DENSITIES_G_CC) > 0.0)
    assert np.all(module.DENSITIES_G_CC > 0.0)
    # Historical archives without a matching method fingerprint remain
    # displayable, but must not seed a new calculation after source changes.
    monkeypatch.setattr(module, "_calculation_fingerprint", lambda: "different-source")
    assert module._accepted_seed_rows(module.DENSITIES_G_CC) == []
    cfg = module._configuration(2.0)
    assert module.BOUND_ENERGY_CUT_MODE == cfg.bound_energy_cut_mode == "zero"
    assert module.BOUND_ENERGY_CUT_VALUE == cfg.bound_energy_cut


def test_main_extends_a_changed_density_grid_incrementally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_example_module()
    staged_state = {"state": np.asarray("candidate")}
    observed: list[dict[str, np.ndarray]] = []

    def mismatch():
        raise module.DensityGridMismatchError("changed grid")

    monkeypatch.setattr(module, "RECOMPUTE_WITH_OTTER", False)
    monkeypatch.setattr(module, "_load_precomputed", mismatch)
    monkeypatch.setattr(module, "_compute_and_stage", lambda: staged_state)
    monkeypatch.setattr(module, "_print_state_table", observed.append)
    monkeypatch.setattr(module, "_plot", observed.append)

    module.main()

    assert observed == [staged_state, staged_state]


def test_carbon_export_records_the_configured_b3_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_example_module()
    configure = module._configuration
    monkeypatch.setattr(
        module,
        "_configuration",
        lambda rho: replace(configure(rho), b3_tail_model="three_column"),
    )
    monkeypatch.setattr(module, "DENSITIES_G_CC", np.array([1.0, 2.0]))
    monkeypatch.setattr(module, "MAX_STATE_WORKERS", 1)
    monkeypatch.setattr(module, "REUSE_ACCEPTED_POINTS_WHEN_RECOMPUTING", False)
    monkeypatch.setattr(module, "RESUME_LOCAL_RESULTS", False)
    monkeypatch.setattr(module, "POINT_CACHE_DIR", tmp_path / "points")
    monkeypatch.setattr(module, "CANDIDATE_PATH", tmp_path / "carbon.npz")
    monkeypatch.setattr(
        module,
        "_solve_density",
        lambda rho: {
            "rho_g_cc": rho,
            "zbar": 4.0,
            "zstar": 4.0,
            "mu_ha": -1.0,
            "continuum_edge_ha": 0.0,
            "threshold_status": "resolved",
            "threshold_representation": "finite_dirichlet_box",
            "levels_ev": {"1s": -10.0},
            "level_q_ion_ws": {"1s": 2.0},
            "elapsed_s": 0.0,
            "stage2_converged": True,
            "stage2_error": 1e-8,
            "stage2_iters": 12,
            "point_source": "fresh_otter_solve",
        },
    )

    module._compute_and_stage()

    with np.load(tmp_path / "carbon.npz", allow_pickle=False) as archive:
        assert archive["b3_tail_model"].item() == "three_column"
    manifest = json.loads((tmp_path / "carbon.manifest.json").read_text())
    assert manifest["configuration"]["b3_tail_model"] == "three_column"


def test_failed_point_cache_keeps_nonconvergence_out_of_aa_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_example_module()
    monkeypatch.setattr(module, "POINT_CACHE_DIR", tmp_path)
    record = {
        "record_type": "stage2_nonconvergence",
        "rho_g_cc": 500.0,
        "elapsed_s": 1.0,
        "stage": "full_aa_stage2",
        "stage2_converged": False,
        "stage2_error": np.nan,
        "stage2_iters": 180,
        "bound_charge_min_e": 0.0,
        "bound_charge_max_e": 0.9,
        "message": "did not converge",
        "point_source": "fresh_otter_solve",
    }

    module._save_point_failure(record)
    loaded = module._load_point_failure(500.0)

    assert loaded is not None
    assert loaded["stage2_converged"] is False
    assert "zbar" not in loaded

    # Same density/temperature is insufficient when the AA source changes.
    monkeypatch.setattr(module, "_calculation_fingerprint", lambda: "changed")
    assert module._load_point_failure(500.0) is None


def test_level_ion_charge_reduction_preserves_shell_labels_and_closure() -> None:
    module = _load_example_module()
    result = {
        "bound_l_list": np.asarray((0, 1)),
        "bound_q_ion_ws": np.asarray(
            (
                (1.0, np.nan),
                (0.25, 0.10),
            )
        ),
        "q_ion_ws": 1.35,
    }

    charges = module._finite_level_ion_charges(result)

    assert charges == pytest.approx({"1s": 1.0, "2p": 0.25, "3p": 0.10})

    bad = dict(result)
    bad["q_ion_ws"] = 1.5
    with pytest.raises(RuntimeError, match="does not close"):
        module._finite_level_ion_charges(bad)
