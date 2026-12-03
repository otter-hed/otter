"""Finite-volume DOS interpolation needs its own energy-resolution check."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator

from otter.electronic.continuum.scattering import fermi_dirac
from otter.electronic.continuum.spectrum import compute_continuum_spectrum
from otter.numerics.grids import create_sqrt_grid


def spectrum(**options):
    r = create_sqrt_grid(10., 1024, rmin=1e-7).r
    return compute_continuum_spectrum(
        np.zeros_like(r), r, np.array([1e-6, .1]), l_max=8,
        max_energy_step_ha=.05, radii_bohr=(1., 3.),
        **options)


def count_error(value):
    energy = value["energy_ha"]
    interpolant = PchipInterpolator(energy, value["spectrum_per_ha"][:, 0])

    def occupation(e):
        return fermi_dirac(np.array([e]), .0001, .0002)[0]

    actual = quad(lambda e: interpolant(e)*occupation(e), 1e-6, .1,
                  points=energy[1:-1], epsabs=1e-14, limit=2000)[0]
    ideal = quad(lambda e: (4*np.pi/3)*np.sqrt(2*e)/np.pi**2*occupation(e),
                 1e-6, .1, epsabs=1e-14)[0]
    return abs(actual-ideal)/ideal


def test_default_dos_sampling_resolves_a_smooth_phase_threshold_spectrum():
    original = spectrum(spectrum_tol=None)
    resolved = spectrum()
    assert count_error(original) > .5
    assert count_error(resolved) < 2e-3
    assert len(resolved["energy_ha"]) > len(original["energy_ha"])
    assert resolved["meta"]["spectrum_sampling_status"] == "curvature_checks_satisfied"
    assert original["meta"]["spectrum_sampling_status"] == "not_checked"
    # The issue is interpolation between correct nodes, not incorrect free waves.
    for trial in (original, resolved):
        energy = trial["energy_ha"]
        exact = (np.sqrt(2*energy[:, None])
                 * (4*np.pi/3)*np.array([1., 27.])[None, :]/np.pi**2)
        np.testing.assert_allclose(trial["spectrum_per_ha"], exact, rtol=2e-5)


def test_tighter_spectrum_tolerance_improves_the_occupied_count():
    coarse, fine = spectrum(spectrum_tol=1e-2), spectrum(spectrum_tol=1e-4)
    assert count_error(fine) < count_error(coarse)
    assert len(fine["energy_ha"]) >= len(coarse["energy_ha"])


@pytest.mark.parametrize("tolerance", [0., -1., np.nan, np.inf, 1.])
def test_invalid_spectrum_tolerance_is_rejected(tolerance):
    with pytest.raises(ValueError, match="spectrum_tol"):
        spectrum(spectrum_tol=tolerance)


def test_spectrum_curvature_cannot_silently_exhaust_the_node_budget():
    r = create_sqrt_grid(10., 512).r
    options = dict(l_max=0, radii_bohr=(1.,), max_energy_step_ha=1.,
                   max_nodes=5)
    diagnostic = compute_continuum_spectrum(
        np.zeros_like(r), r, np.array([1e-6, .1]), spectrum_tol=None, **options)
    assert len(diagnostic["energy_ha"]) == 3
    with pytest.raises(RuntimeError, match="unresolved"):
        compute_continuum_spectrum(
            np.zeros_like(r), r, np.array([1e-6, .1]), **options)
