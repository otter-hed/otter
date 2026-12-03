"""Replace background panels with checked quadrature of the real scattering spectrum."""

import itertools

import numpy as np


def narrow_panel_weights(left, right, nodes, thermal=None):
    """Integrate the interpolant on the actual floating-point nodes.

    In a very narrow resonance, rounding E_left + t*width can appreciably
    shift normalized abscissas. Legendre moments avoid treating those
    rounded abscissas as the exact tabulated Gauss nodes.
    """
    from numpy.polynomial.legendre import legvander
    from scipy.special import expit

    width = right - left
    energies = np.unique(nodes)
    u = 2 * ((energies - left) / width) - 1
    degree = len(u) - 1
    moments = np.zeros(degree + 1)
    moments[0] = width
    if thermal is not None:
        mu, temperature, gx, gw = thermal
        mu_rel = (mu - left) / width
        temp_rel = max(temperature, 1e-12) / width
        cuts = np.unique(
            np.clip(
                np.r_[
                    0.0,
                    mu_rel + temp_rel * np.array([-32.0, -8.0, 0.0, 8.0, 32.0]),
                    1.0,
                ],
                0.0,
                1.0,
            )
        )
        moments[:] = 0.0
        for a, b in itertools.pairwise(cuts):
            t = (a + b) / 2 + (b - a) / 2 * gx
            weights = gw * (width * (b - a) / 2) * expit((mu_rel - t) / temp_rel)
            moments += weights @ legvander(2 * t - 1, degree)
    return energies, np.linalg.solve(legvander(u, degree).T, moments)


def replace_windows(
    density, simpson, gauss, weights, cache, roots, integrate, rule, *, search_min
):
    """Subtract the original contribution once, including for overlapping windows."""
    original = sorted(
        [(a, b, False) for a, b in simpson] + [(a, b, True) for a, b in gauss]
    )
    kept_simpson, kept_gauss, kept_weights = [], [], {}
    blocks, replaced = [], []
    for left, right, is_gauss in original:
        nodes, panel_weights = rule(left, right, is_gauss)
        if not any(
            left < root["window_hi"] and root["window_lo"] < right for root in roots
        ):
            kept = kept_gauss if is_gauss else kept_simpson
            kept.append((left, right))
            for energy, weight in zip(nodes, panel_weights):
                kept_weights[energy] = kept_weights.get(energy, 0.0) + weight
            continue
        density -= panel_weights @ np.stack([cache[e][0] for e in nodes])
        replaced.append([left, right])
        if blocks and blocks[-1][1] == left:
            blocks[-1][1] = right
        else:
            blocks.append([left, right])

    if not replaced:
        return replaced
    simpson[:] = kept_simpson
    gauss[:] = kept_gauss
    weights.clear()
    weights.update(kept_weights)
    for left, right in blocks:
        anchors = [left, right]
        # A wide peak window can include the continuum threshold. Keep the
        # existing subdivisions there, including adaptive and logarithmic cuts.
        if left < search_min:
            anchors.extend(
                b for _, b in replaced if left < b < right and b <= search_min
            )
        for root in roots:
            if root["window_hi"] <= left or root["window_lo"] >= right:
                continue
            center = root["energy"]
            anchors.append(center)
            offset = root["width_est"]
            while offset < 2 * max(abs(center - left), abs(right - center)):
                anchors.extend(
                    [max(left, center - offset), min(right, center + offset)]
                )
                offset *= 2
        cuts = np.unique(np.clip(anchors, left, right))
        for start, stop in itertools.pairwise(cuts):
            density += integrate(float(start), float(stop))
    return replaced
