"""Measure confirmed peak locations and full widths on the sampled partial WS DOS."""

import numpy as np
from scipy.signal import find_peaks


def half_height_crossings(energies, heights, j, maxima):
    """Interpolate both crossings at half the absolute DOS peak height in Ha.

    Return None if the window cuts a flank or a second maximum lies between
    the crossings. The energy mesh may be nonuniform.
    """
    half = heights[j] / 2
    left = np.flatnonzero(heights[:j] <= half)
    right = np.flatnonzero(heights[j + 1 :] <= half) + j + 1
    if not left.size or not right.size:
        return None
    a, b = left[-1], right[0]
    if np.count_nonzero((maxima > a) & (maxima < b)) != 1:
        return None
    lower = np.interp(half, heights[[a, a + 1]], energies[[a, a + 1]])
    upper = np.interp(half, heights[[b, b - 1]], energies[[b, b - 1]])
    return float(lower), float(upper)


def measure_peaks(roots, spectra):
    """Measure the DOS peak width (FWHM, Ha) before Fermi weighting, using a zero baseline.

    Use only samples in the confirmed window. Interpolate the two half-height
    crossings in energy. Keep an unresolved width if an edge or another
    maximum interrupts either flank.
    """
    records = []
    for root in sorted(roots, key=lambda item: (item["l"], item["energy"])):
        ell, seed = root["l"], root["energy"]
        record = {"l": ell, "seed_ha": seed, "peak_ha": None, "fwhm_ha": None}
        records.append(record)
        samples = spectra.get(ell, {})
        lo, hi = root["window_lo"], root["window_hi"]
        # Assign each sampled maximum to at most one seed of the same l.
        for other in roots:
            if other["l"] != ell:
                continue
            midpoint = (seed + other["energy"]) / 2
            if other["energy"] < seed:
                lo = max(lo, midpoint)
            elif other["energy"] > seed:
                hi = min(hi, midpoint)
        energies = np.array(sorted(e for e in samples if lo < e < hi))
        heights = np.array([samples[e] for e in energies])
        if not np.all(np.isfinite(heights)):
            continue
        maxima = find_peaks(heights)[0]
        close = maxima[abs(energies[maxima] - seed) <= 8 * root["width_est"]]
        if len(close) != 1:
            continue
        j = close[0]
        if not np.isfinite(heights[j]) or heights[j] <= 0:
            continue
        record["peak_ha"] = float(energies[j])
        crossings = half_height_crossings(energies, heights, j, maxima)
        if crossings is not None:
            record["fwhm_ha"] = crossings[1] - crossings[0]
    return records
