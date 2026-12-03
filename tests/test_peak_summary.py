import numpy as np
import pytest

from otter.electronic.continuum._peak_summary import measure_peaks
from otter.electronic.full_external import _print_resonance_peaks


def summarize(x, y, seed=1.0):
    root = dict(l=2, energy=seed, width_est=0.03, window_lo=0.1, window_hi=2.0)
    return measure_peaks([root], {2: dict(zip(x, y))})[0]


def test_displaced_dos_peak_and_width():
    x = np.linspace(0.2, 1.8, 601)
    y = 1 / (1 + ((x - 1.02) / 0.037) ** 2)
    record = summarize(x, y)
    assert record["peak_ha"] == pytest.approx(1.02, abs=0.002)
    assert record["fwhm_ha"] == pytest.approx(0.074, abs=0.0003)


def test_missing_flank_and_blended_peak():
    x = np.linspace(0.2, 1.8, 601)
    shape = lambda c: 1 / (1 + ((x - c) / 0.037) ** 2)
    # Background stays above half the absolute maximum.
    assert summarize(x, 3 + shape(1.0))["fwhm_ha"] is None
    assert summarize(x, shape(1.0) + shape(1.07))["peak_ha"] is None


def test_empty_and_unavailable_differ(capsys):
    _print_resonance_peaks([])
    assert capsys.readouterr().out.strip() == "Full continuum resonances (0 detected)"
    _print_resonance_peaks(None)
    assert "unavailable" in capsys.readouterr().out
    _print_resonance_peaks([], [2])
    assert "0 detected, insufficient sampling for l = 2" in capsys.readouterr().out


def test_terminal_peak_table_uses_dos_position_and_marks_unresolved(capsys):
    _print_resonance_peaks(
        [
            dict(l=2, seed_ha=0.25, peak_ha=0.251, fwhm_ha=0.00000075),
            dict(l=3, seed_ha=0.4, peak_ha=None, fwhm_ha=None),
        ]
    )
    title, header, _, first, second = capsys.readouterr().out.strip().splitlines()
    assert title == "Full continuum resonances (2 detected)"
    assert [c.strip() for c in header.split("|")] == ["l", "E_peak [Ha]", "FWHM [Ha]"]
    assert [c.strip() for c in first.split("|")] == ["2 (d)", "0.251", "7.5e-07"]
    assert [c.strip() for c in second.split("|")] == [
        "3 (f)",
        "unresolved",
        "unresolved",
    ]
