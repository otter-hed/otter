"""Check the two spatial DOS integrals against the analytic free electron gas."""
import numpy as np
import pytest

from otter.electronic.continuum.spectrum import compute_continuum_spectrum
from otter.electronic.spectra import continuum_dos_in_sphere


def test_free_gas_total_dos_inside_two_spheres():
    # The WS surface falls between nodes. kR exceeds 20 in the outer sphere,
    # so omitting high-l waves would be visible on this energy grid.
    r = np.linspace(0., np.sqrt(16.), 1201)[1:]**2
    ws = 2.61
    energy = np.array([1e-5, .05, .36, 1.5])
    for radius in (r[-1], ws):
        measured = continuum_dos_in_sphere(np.zeros_like(r), r, energy, radius)
        expected = (4*np.pi*radius**3/3) * np.sqrt(2*energy) / np.pi**2
        np.testing.assert_allclose(measured, expected, rtol=2e-6, atol=0.)


@pytest.mark.parametrize("truncated", [False, True])
def test_spectra_require_a_free_reference_window(truncated):
    r = np.linspace(.02, 3., 801)**2
    potential = np.where(r < 4., .6, 0.)
    if truncated:
        potential, r = potential[r < 4.], r[r < 4.]
    energies = np.array([.2, .3, .4])
    if truncated:
        with pytest.raises(ValueError, match="free-reference matching window"):
            continuum_dos_in_sphere(potential, r, energies, 2.)
        with pytest.raises(ValueError, match="free-reference matching window"):
            compute_continuum_spectrum(
                potential, r, energies, l_max=2, radii_bohr=(2.,),
                max_energy_step_ha=.1,
            )
    else:
        assert np.all(continuum_dos_in_sphere(potential, r, energies, 2.) > 0)


def test_gallery_runs_from_the_user_input(monkeypatch):
    import matplotlib.pyplot as plt
    from unittest.mock import Mock

    from examples.runners import plot_iron_resonance_dos as gallery

    r = np.linspace(.01, 8., 200)
    result = dict(state={"r": r, "v_full": np.zeros_like(r), "r_ws": 1.},
                  energy_ha=np.array([.1, .5, 1.]), dos_per_ha=np.array([1., 2., 3.]),
                  resonances=[])
    solve, save = Mock(return_value=result), Mock()
    monkeypatch.setattr(gallery, "ELEMENT", "H")
    monkeypatch.setattr(gallery, "RHO_G_CC", 1.0)
    monkeypatch.setattr(gallery, "TE_EV", 20.0)
    monkeypatch.setattr(gallery, "solve_resonance_spectrum", solve)
    monkeypatch.setattr(gallery, "save_figure", save)
    monkeypatch.setattr(gallery.plt, "show", Mock())
    try:
        gallery.main()
        config, = solve.call_args.args
        assert (config.element, config.rho_g_cc, config.temperature_ev) == ("H", 1., 20.)
        assert [c.args[1].name for c in save.call_args_list] == ["potential", "dos"]
        dos = save.call_args.args[0].axes[0].lines[0]
        np.testing.assert_array_equal(dos.get_ydata(), result["dos_per_ha"])
    finally:
        for call in save.call_args_list:
            plt.close(call.args[0])


def test_gallery_narrative_uses_reviewed_resonance_results():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    narrative = (root / "docs/examples/plot_iron_resonance_dos.rst").read_text()
    assert narrative.count(".. include:: /_static/gallery_results/plot_iron_resonance_dos/results.rst") == 1
