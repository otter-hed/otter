import numpy as np
import pytest

from otter.electronic.spectra import spectrum_peak


def test_isolated_lorentzian_width_and_truncated_window():
    center, half_width = 0.51, 0.025
    energy = np.linspace(0.2, 0.8, 601)
    dos = 1 / (1 + ((energy-center)/half_width)**2)
    peak, left, right = spectrum_peak(energy, dos)
    assert energy[peak] == pytest.approx(center)
    assert right-left == pytest.approx(2*half_width)
    mask = energy < center + half_width/2
    with pytest.raises(ValueError, match="crossings"):
        spectrum_peak(energy[mask], dos[mask])


def test_peak_uses_absolute_half_height_on_an_irregular_mesh():
    e = np.array([0., .1, .4, .8, 1.4])
    dos = np.array([1., 2., 6., 4., 1.])
    peak, left, right = spectrum_peak(e, dos)
    assert peak == 2
    assert (left, right) == pytest.approx((.175, 1.0))
    with pytest.raises(ValueError, match="isolated peak"):
        spectrum_peak(e, [1., 6., 5., 5.5, 1.])
