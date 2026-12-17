"""Exact post-processing contracts; no AA solve is needed for these tests."""

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from otter import bound_wavefunctions, ion_orbital_form_factors
from otter.electronic.full_external import (
    FullExternalConfig,
    _build_bound_tables_and_dos,
    _final_ion_gamma_for_reporting,
)
from otter.electronic.ks_dft import _ion_density
from otter.numerics.transforms import precompute_dst_lattice_transform_like, radial_forward


@pytest.fixture
def orbital_state(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Use the retained final eigenpairs; do not solve again")
    monkeypatch.setattr("otter.electronic.full_external.solve_bound_states_sparse_numerov", forbidden)
    r_bound = np.linspace(1.0e-5, 6.0, 403)
    r = np.linspace(1.0e-4, 5.0, 251)
    energies = np.asarray([[-0.8, -0.002], [-0.3, np.inf]])
    radial = np.zeros((2, 2, r_bound.size))
    radial[0, 0] = 2 * np.exp(-r_bound)
    radial[0, 1] = (1 - r_bound) * np.exp(-0.4 * r_bound)
    radial[1, 0] = -r_bound * np.exp(-0.8 * r_bound)
    vectors = np.moveaxis(radial * np.sqrt(r_bound), -1, 1)
    cutoff = 1 / (1 + np.exp((r_bound - 2) / 0.1))
    # The final density refresh can change gamma after the last history entry.
    # Both real-space and Fourier sums below must still match the final n_ion.
    gamma = _final_ion_gamma_for_reporting(
        {"ion_gamma": 0.05, "history": [{"ion_gamma": 0.2}]},
        FullExternalConfig(element="C", temperature_ev=10.0, rho_g_cc=2.0),
    )
    tables = _build_bound_tables_and_dos(
        r=r_bound, v_full=-np.exp(-r_bound) / r_bound,
        l_list=np.array([0, 1]), n_states=2, mu=0.1, temperature_ha=0.3,
        energy_cut=0.0, gamma=gamma, n_jobs=1,
        eigvals=energies, eigvecs=vectors, ion_cutoff=cutoff, r_target=r, r_ws=2.0,
        zero_tail_bound_meta={"states": [{"l": 0, "state_index": 1, "matched_energy_ha": -0.002}]},
    )
    total = _ion_density(r_bound, energies, vectors, np.array([0, 1]),
                         0.1, 0.3, 0.0, 0.05, cutoff=cutoff, r_ws=2.0)
    tables.update(r=r, r_ws=2.0, n_ion=np.interp(r, r_bound, total), bound_energy_cut_ha=0.0)
    return tables, radial


def test_final_wavefunctions_are_raw_and_fd_is_opt_in(orbital_state):
    aa, expected = orbital_state
    np.testing.assert_allclose(bound_wavefunctions(aa), expected, rtol=1e-15, atol=1e-15)
    original = aa["bound_wavefunction_r"].copy()
    density = aa["ion_orbital_density_r"].copy()
    np.testing.assert_array_equal(bound_wavefunctions(aa, multiply_fd=True), original * aa["bound_fd"][..., None])
    np.testing.assert_array_equal(aa["bound_wavefunction_r"], original)
    np.testing.assert_array_equal(aa["ion_orbital_density_r"], density)
    # A shallow orbital remains visible outside the ion cutoff, without M(E).
    assert abs(original[0, 1, -1]) > 0.1
    assert aa["bound_m"][0, 1] < 0.1


def test_native_and_fourier_sums_close_with_different_grids(orbital_state):
    aa, _ = orbital_state
    np.testing.assert_allclose(aa["ion_orbital_density_r"].sum(axis=(0, 1)), aa["n_ion"], atol=1e-15)
    transform = precompute_dst_lattice_transform_like(np.arange(1, 513) * 0.02)
    expected = radial_forward(np.interp(transform.r, aa["r"], aa["n_ion"], right=0.0), transform)
    factors = ion_orbital_form_factors(aa, r=transform.r, k=transform.k)
    np.testing.assert_allclose(factors.sum(axis=(0, 1)), expected, rtol=1e-12, atol=1e-13)
    assert factors.shape == (2, 2, transform.k.size)
    assert np.all(factors[1, 1] == 0)


def test_zero_bound_levels(orbital_state):
    aa, _ = orbital_state
    for name in ("bound_energy_ha", "bound_fd", "bound_wavefunction_r", "ion_orbital_density_r"):
        aa[name] = aa[name][:, :0]
    transform = precompute_dst_lattice_transform_like(np.arange(1, 65) * 0.1)
    assert bound_wavefunctions(aa).shape == (2, 0, aa["r_bound"].size)
    factors = ion_orbital_form_factors(aa, r=transform.r, k=transform.k)
    assert factors.shape == (2, 0, transform.k.size)


def test_mismatched_transform_grids_are_rejected(orbital_state):
    aa, _ = orbital_state
    transform = precompute_dst_lattice_transform_like(np.arange(1, 65) * 0.1)
    with pytest.raises(ValueError, match="complete matching"):
        ion_orbital_form_factors(aa, r=transform.r, k=transform.k * 2)
    with pytest.raises(ValueError, match="aligned"):
        ion_orbital_form_factors(dict(aa, ion_orbital_density_r=np.zeros(3)), r=transform.r, k=transform.k)


def test_tf_is_not_assigned_fictitious_orbitals():
    tf = {"r": np.arange(1, 20), "n_ion": np.zeros(19)}
    with pytest.raises(ValueError, match="TF"):
        bound_wavefunctions(tf)
    with pytest.raises(ValueError, match="TF"):
        ion_orbital_form_factors(tf, r=tf["r"], k=tf["r"])


@pytest.mark.parametrize("multiply_fd", [False, True])
def test_example_plots_requested_definition(orbital_state, multiply_fd):
    aa, _ = orbital_state
    path = Path(__file__).resolve().parents[1] / "examples/bound_orbitals.py"
    spec = importlib.util.spec_from_file_location("orbital_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    transform = precompute_dst_lattice_transform_like(np.arange(1, 65) * 0.1)
    fig = module.plot_orbitals(aa, {"r": transform.r, "k": transform.k}, multiply_fd=multiply_fd)
    try:
        assert len(fig.axes) == 3
        expected = bound_wavefunctions(aa, multiply_fd=multiply_fd)
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(),
                                      (4 * np.pi * aa["r_bound"]**2 * expected[0, 0])[aa["r_bound"] <= 5.0])
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(),
                                      (4 * np.pi * aa["r"]**2 * aa["ion_orbital_density_r"][0, 0])[aa["r"] <= 5.0])
        expected_f = ion_orbital_form_factors(aa, r=transform.r, k=transform.k)
        np.testing.assert_array_equal(fig.axes[2].lines[0].get_ydata(), expected_f[0, 0, transform.k <= 10.0])
        for ax in fig.axes[:2]:
            assert ax.get_xlim()[0] == -0.25
            ws_line = ax.lines[-1]
            np.testing.assert_array_equal(ws_line.get_xdata(), [aa["r_ws"], aa["r_ws"]])
            assert ws_line.get_linestyle() == "--"
            assert ws_line.get_color() == "0.6"
        assert r"a_B^{1/2}" in fig.axes[0].get_ylabel()
        assert fig.axes[2].get_ylabel() == r"$f_{nl}(k)=n^{\rm ion}_{nl}(k)$"
        assert all("Bohr" not in ax.get_xlabel() + ax.get_ylabel() for ax in fig.axes)
        for ax in fig.axes[1:]:
            labels = [text.get_text() for text in ax.get_legend().get_texts()]
            assert "Total" in labels and "Sum" not in labels
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_al_gallery_uses_portable_orbitals_without_transform(
    orbital_state, monkeypatch, capsys,
):
    aa, _ = orbital_state
    path = Path(__file__).resolve().parents[1] / "examples/runners/plot_al_full_workflow.py"
    spec = importlib.util.spec_from_file_location("al_orbital_gallery", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    transform = precompute_dst_lattice_transform_like(np.arange(1, 65) * 0.1)
    valid = np.isfinite(aa["bound_energy_ha"])
    li, ni = np.nonzero(valid)
    angular = aa["bound_l_list"][li]
    arrays = {
        "r_bound_bohr": aa["r_bound"], "r_bohr": aa["r"],
        "orbital_k_bohr_inv": transform.k,
        "bound_wavefunction_r": bound_wavefunctions(aa)[valid],
        "ion_orbital_density_r": aa["ion_orbital_density_r"][valid],
        "ion_orbital_density_k": ion_orbital_form_factors(aa, r=transform.r, k=transform.k)[valid],
        "bound_l": angular, "bound_principal_n": ni + angular + 1,
        "r_ws_bohr": aa["r_ws"],
        "bound_energy_ha": aa["bound_energy_ha"][valid],
        "dos_cont_ws_energy_ha": np.array([1.e-6, .1, .7, 2.]),
        "dos_cont_ws": np.array([.1, .8, 6., 13.]),
    }
    state = {"species_0_" + key: value for key, value in arrays.items()}
    before = {key: np.asarray(value).copy() for key, value in state.items()}

    def forbidden(*args, **kwargs):
        raise AssertionError("Plot the stored arrays without solving or transforming again")

    monkeypatch.setattr(module, "solve_plasma_workflow", forbidden)
    monkeypatch.setattr("otter.electronic.orbitals.radial_forward", forbidden)
    title = r"Al, $T_e=1$ eV"
    fig = module.plot_bound_orbitals(state, title=title)
    try:
        from otter.plotting import grid_figsize
        np.testing.assert_array_equal(fig.get_size_inches(), grid_figsize(1, 3))
        assert fig._suptitle.get_text() == title
        flipped = dict(state, species_0_bound_wavefunction_r=-arrays["bound_wavefunction_r"])
        other = module.plot_bound_orbitals(flipped, title=title)
        try:
            for line, reverse in zip(fig.axes[0].lines, other.axes[0].lines, strict=True):
                np.testing.assert_array_equal(line.get_ydata(), reverse.get_ydata())
        finally:
            plt.close(other)
        k_mask = transform.k <= 10.0
        np.testing.assert_array_equal(fig.axes[2].lines[0].get_ydata(),
                                      arrays["ion_orbital_density_k"][0, k_mask])
        for ax in fig.axes[1:]:
            labels = [text.get_text() for text in ax.get_legend().get_texts()]
            assert "Total" in labels and "Sum" not in labels
        for key in state:
            np.testing.assert_array_equal(state[key], before[key])
        fig.canvas.draw()
    finally:
        plt.close(fig)

    state.update(
        mu_ha=np.array([.1]), species_nuclear_charge=np.array([13]),
        r_bohr=transform.r, k_bohr_inv=transform.k,
        f_k=arrays["ion_orbital_density_k"].sum(axis=0)[None, :],
        q_k=np.exp(-transform.k)[None, :], sij_k=np.exp(-transform.k)[None, None, :],
        gij_r=np.exp(-transform.r)[None, None, :], vij_r=np.exp(-transform.r)[None, None, :],
        vij_k=np.exp(-transform.k)[None, None, :], v_ei_r=-2*np.exp(-transform.r)[None, :],
        v_ei_k=-2*np.exp(-transform.k)[None, :], species_0_n0_bohr3=.1,
        species_0_n_full_r=aa["n_ion"]+.1, species_0_n_ext_r=np.full_like(aa["r"], .1),
        species_0_n_pa_r=aa["n_ion"], species_0_n_scr_r_native=np.zeros_like(aa["r"]),
    )
    for key in ("v_full_r_ha", "v_ext_r_ha", "v_hartree_r_ha", "v_xc_r_ha"):
        state["species_0_"+key] = -np.exp(-aa["r"])
    figures = []
    monkeypatch.setattr(module, "TI_EV", 2.)
    monkeypatch.setattr(module, "solve_plasma_workflow", lambda cfg: {"species_symbols": ["Al"]})
    monkeypatch.setattr(module, "save_npz_atomic", lambda path, arrays: None)
    monkeypatch.setattr(module, "build_state_arrays", lambda workflow: state)
    monkeypatch.setattr(module, "save_figure", lambda fig, *a, **kw: figures.append(fig))
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(
        [plt.figure(number) for number in plt.get_fignums()]
    ))
    try:
        module.main()
        assert capsys.readouterr().out.splitlines() == [
            "Results: benchmarks/outputs/al_full_workflow_1ev/"
        ]
        assert len(figures) == 5
        assert shown == [figures]
        assert figures[0].axes[0].get_title() == "Unweighted wavefunctions"
        assert figures[1].axes[0].get_title() == "Electronic densities"
        for figure in (figures[0], figures[1], figures[3], figures[4]):
            np.testing.assert_array_equal(figure.get_size_inches(), grid_figsize(1, 3))
        assert figures[2]._suptitle.get_text().startswith("DOS: Al,")
        bound, cont = figures[2].axes
        assert bound.get_xscale() == "log" and cont.get_xscale() == "linear"
        assert bound.get_xlim()[0] > bound.get_xlim()[1] > 0
        assert cont.get_xlim()[0] == 0
        assert bound.get_position().x1 == pytest.approx(cont.get_position().x0)
        levels = arrays["bound_energy_ha"]
        sticks = [
            line for line in bound.lines
            if line.get_transform() == bound.get_xaxis_transform()
        ]
        assert len(sticks) == len(bound.texts) == levels.size
        for energy, line, label in zip(levels, sticks, bound.texts, strict=True):
            np.testing.assert_array_equal(line.get_xdata(), [-energy, -energy])
            assert line.get_color() == cont.lines[0].get_color() == "black"
            assert label.xy[0] == -energy and 0 < label.xy[1] < 1
            assert label.get_rotation() == 90
        np.testing.assert_array_equal(cont.lines[0].get_xdata(), arrays["dos_cont_ws_energy_ha"])
        np.testing.assert_array_equal(cont.lines[0].get_ydata(), arrays["dos_cont_ws"])
        figures[2].canvas.draw()
        assert figures[0]._suptitle.get_text() == figures[1]._suptitle.get_text()
        assert "T_i" not in figures[0]._suptitle.get_text()
        assert "T_i=2" in figures[4]._suptitle.get_text()
        assert [ax.get_title() for ax in figures[3].axes + figures[4].axes] == [
            r"$q(k)=n_{\rm scr}(k)$", r"$V_{ii}(k),\ V_{ei}(k)$", r"$V_{ii}(r),\ V_{ei}(r)$",
            r"$g_{ii}(r)$", r"$S_{ii}(k)$", "Rayleigh weight",
        ]
        for ax, x, key, limit in ((figures[3].axes[1], transform.k, "v_ei_k", 8.0),
                                  (figures[3].axes[2], transform.r, "v_ei_r", 12.0)):
            np.testing.assert_array_equal(ax.lines[1].get_ydata(), state[key][0, x <= limit])
            assert ax.get_yscale() == "symlog"
            assert [text.get_text() for text in ax.get_legend().get_texts()] == [r"$V_{ii}$", r"$V_{ei}$"]
        weight = np.abs(state["f_k"][0] + state["q_k"][0])**2 * state["sij_k"][0, 0]
        np.testing.assert_array_equal(figures[4].axes[-1].lines[0].get_ydata(), weight[transform.k <= 8.0])
        np.testing.assert_allclose(
            figures[1].axes[0].lines[1].get_ydata(), 4 * np.pi * aa["r"]**2 * aa["n_ion"],
            atol=1e-14,
        )
    finally:
        for figure in figures:
            plt.close(figure)


def test_finite_bound_level_table_uses_original_indices_and_occupations():
    from otter.electronic.orbitals import finite_bound_levels

    state = dict(bound_energy_ha=np.array([[-3., -.2, np.nan], [0., -.1, .4]]),
                 bound_l_list=np.array([0, 2]), bound_fd=np.arange(6.).reshape(2, 3))
    levels = finite_bound_levels(state)
    np.testing.assert_array_equal(levels["bound_l"], [0, 0, 2])
    np.testing.assert_array_equal(levels["bound_n_index"], [1, 2, 2])
    np.testing.assert_array_equal(levels["bound_energy_ha"], [-3., -.2, -.1])
    np.testing.assert_array_equal(levels["bound_fd"], [0., 1., 4.])
    np.testing.assert_array_equal(levels["bound_occ_deg_fd"], np.zeros(3))
    assert all(column.size == 0 for column in finite_bound_levels({}).values())
