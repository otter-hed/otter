"""Material regression checks. Run explicitly with pytest on this file."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from otter.electronic import (
    FullExternalConfig,
    solve_full_only,
    solve_full_then_external,
    solve_resonance_spectrum,
)
from otter.electronic.continuum.scattering import continuum_density_scattering_adaptive
from otter.electronic.ks_dft import _electron_count
from otter.electronic.spectra import continuum_dos_in_sphere


def test_hydrogen_state_identity_and_separate_dos(tmp_path):
    cfg = FullExternalConfig("H", 20., 1., save_data=True, save_output_dir=tmp_path)
    paired_config = replace(cfg, save_suffix="dos")
    full = solve_full_then_external(paired_config)
    paired = Path(full["saved_paths"]["data_npz"])
    before = paired.read_bytes()
    reuse = replace(cfg, save_data=False, full_result_init=full)
    for changes, field in [
        ({"temperature_ev": 100.}, "temperature_ev"),
        ({"xc_model": "none"}, "xc_model"),
    ]:
        with pytest.raises(ValueError, match=field):
            solve_full_then_external(replace(reuse, **changes))
    kept = solve_full_then_external(replace(reuse, ext_initial_potential="tf"))
    assert kept["full_result_reused"] and kept["ext_status"]["converged"]
    np.testing.assert_array_equal(kept["n_full"], full["n_full"])

    neutral = replace(cfg, save_data=False)
    fixed = solve_full_only(replace(
        neutral, full_fixed_mu_ha=full["mu"] - 0.05,
        v_full_init=full["v_full"], v_full_init_r=full["r"],
    ))
    assert fixed["stage2_converged"]
    assert _electron_count(fixed["r"], fixed["n_full"], fixed["r_ws"]) < 0.99
    with pytest.raises(ValueError, match="neutral.*v_full_init"):
        solve_full_then_external(replace(neutral, full_result_init=fixed))
    restarted = solve_full_only(replace(
        neutral, v_full_init=fixed["v_full"], v_full_init_r=fixed["r"],
    ))
    assert restarted["stage2_converged"] and not restarted["full_result_reused"]
    charge = _electron_count(restarted["r"], restarted["n_full"], restarted["r_ws"])
    assert charge == pytest.approx(1.0, abs=1e-6)
    assert restarted["mu"] == pytest.approx(full["mu"], abs=1e-6)

    dos = solve_resonance_spectrum(cfg)
    assert dos["resonances"] == []
    assert dos["state"]["full_resonance_undersampled_l"] == []
    saved_dos = Path(dos["saved_paths"]["data_npz"])
    assert saved_dos == tmp_path / "dos" / paired.name
    assert paired.read_bytes() == before
    before = saved_dos.read_bytes()
    solve_full_then_external(paired_config)
    assert saved_dos.read_bytes() == before
    with np.load(paired) as state, np.load(saved_dos) as spectrum:
        assert state["meta_ext_enabled"].item()
        assert not spectrum["meta_ext_enabled"].item()
        np.testing.assert_array_equal(spectrum["dos_per_ha"], dos["dos_per_ha"])


def test_iron_d_peak_matching_and_sparse_grid():
    config = FullExternalConfig("Fe", 1., 8.)
    result = solve_resonance_spectrum(config)
    state = result["state"]
    peak, = result["resonances"]
    assert peak["l"] == 2
    # The corrected bound orbitals shift the self-consistent Fe potential.
    # Direct radial integration on the same 609 energies confirms this
    # sampled DOS maximum, half-height width and occupied d-electron count.
    assert peak["peak_ha"] == pytest.approx(.36022180, abs=1e-6)
    assert peak["fwhm_ha"] == pytest.approx(.05954974, abs=1e-6)
    assert peak["electrons"] == pytest.approx(6.73675392, abs=1e-6)
    r, v, ws = state["r"], state["v_full"], state["r_ws"]
    truncated = r <= 2 * ws
    with pytest.raises(ValueError, match="free-reference matching window"):
        continuum_dos_in_sphere(v[truncated], r[truncated], [peak["peak_ha"]], ws)
    # Compare the same three partial waves and occupied WS charge on both meshes.
    counts = []
    for nodes, threshold_grid in ((3, False), (100, True)):
        density, meta = continuum_density_scattering_adaptive(
            v_eff=v, r=r, mu=state["mu"], temperature=peak["temperature_ha"],
            e_min=1e-6, e_max=7., l_max=2, l_cap_strategy="none", e_base_grid="sqrt",
            n_e_base=nodes, e_tol=.002, e_max_depth=10, e_min_width=.01,
            near_zero_log_grid=threshold_grid, resonance_search=True,
            resonance_radius=ws,
        )
        assert any(root["l"] == 2 for root in meta["local_resonance"]["roots"])
        counts.append(_electron_count(r, density, ws))
    assert abs(counts[0] - counts[1]) < 1e-6
