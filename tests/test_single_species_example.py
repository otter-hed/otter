"""Check the single-species example's pair potentials and DOS figures."""
from dataclasses import asdict
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pytest

from otter import PlasmaWorkflowConfig


@pytest.mark.parametrize("with_dos", [False, True])
def test_single_species_plots_keep_coordinates_and_defaults(monkeypatch, tmp_path, with_dos):
    path = Path(__file__).resolve().parents[1] / "examples/single_species_workflow.py"
    spec = importlib.util.spec_from_file_location("single_species_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    r, k = np.linspace(.01, 25., 80), np.linspace(.03, 30., 90)
    electronic = {"r": r, "r_ws": 2., "n_full": np.exp(-r), "v_full": -np.exp(-r)}
    if with_dos:
        electronic.update(
            mu=.6,
            bound_energy_ha=np.array([[-1., -.3], [-.8, np.inf]]),
            bound_l_list=np.array([0, 1]),
            dos_cont_ws_energy_ha=np.array([.1, 1., 4.]),
            dos_cont_ws=np.array([.2, 1.4, 3.]),
        )
    ion = {"r": r, "k": k, "gij_r": np.ones((1, 1, r.size)),
           "sij_k": np.ones((1, 1, k.size)),
           "vij_r": np.exp(-r)[None, None, :], "vij_k": np.exp(-k)[None, None, :],
           "v_ei_r": -2 * np.exp(-r)[None, :], "v_ei_k": -3 * np.exp(-k)[None, :]}
    calls = []

    def solve(config):
        calls.append(config)
        return {"electronic": {"species": [{"result": electronic}]}, "ion": ion}

    monkeypatch.setattr("otter.workflows.solve_plasma_workflow", solve)
    monkeypatch.setattr(example, "SAVE_NPZ", False)
    monkeypatch.setattr(example, "SAVE_FIGURES", with_dos)
    monkeypatch.setattr(example, "FIGURE_STEM", tmp_path / "workflow")
    monkeypatch.setattr(example, "DOS_FIGURE_STEM", tmp_path / "dos")
    monkeypatch.setattr(plt, "show", lambda: None)
    try:
        example.main()
        assert len(calls) == 1
        assert asdict(calls[0]) == asdict(PlasmaWorkflowConfig(
            formula="Al", rho_g_cc=8.1, temperature_ev=15., ion_temperature_ev=15.,
            save_state_path=example.OUTPUT_DIR / "al_rho8p1_T15_state.npz"))
        figures = [plt.figure(number) for number in plt.get_fignums()]
        fig = figures[0]
        assert len(fig.axes) == 6
        for ax, space, x, limit in ((fig.axes[2], "r", r, 12.), (fig.axes[5], "k", k, 8.)):
            mask = x <= limit
            for line, values in zip(ax.lines, (ion[f"vij_{space}"][0, 0], ion[f"v_ei_{space}"][0])):
                np.testing.assert_array_equal(line.get_xdata(), x[mask])
                np.testing.assert_array_equal(line.get_ydata(), values[mask])
            assert ax.get_yscale() == "symlog"
            assert [text.get_text() for text in ax.get_legend().get_texts()] == [r"$V_{ii}$", r"$V_{ei}$"]
        fig.canvas.draw()
        assert len(figures) == (2 if with_dos else 1)
        if with_dos:
            dos = figures[1]
            assert dos._suptitle.get_text().startswith("DOS: Al,")
            bound, continuum = dos.axes
            assert (bound.get_xscale(), continuum.get_xscale()) == ("log", "linear")
            assert [label.get_text() for label in bound.texts] == ["1s", "2s", "2p"]
            for line, energy in zip(bound.lines[:3], [1., .3, .8], strict=True):
                assert line.get_color() == "black"
                np.testing.assert_array_equal(line.get_xdata(), [energy, energy])
            spectrum = continuum.lines[0]
            assert spectrum.get_color() == "black"
            np.testing.assert_array_equal(spectrum.get_xdata(), electronic["dos_cont_ws_energy_ha"])
            np.testing.assert_array_equal(spectrum.get_ydata(), electronic["dos_cont_ws"])
            assert {path.name for path in tmp_path.iterdir()} == {
                "workflow.png", "workflow.pdf", "dos.png", "dos.pdf",
            }
    finally:
        plt.close("all")
