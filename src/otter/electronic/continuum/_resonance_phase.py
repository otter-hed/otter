"""Check isolated-line phase estimates between sampled phase crossings."""

import numpy as np


def _isolated_line(e, phase):
    """Infer a candidate center/HWHM from three phase samples modulo pi.

    For x = E - E_middle, d = E_center - E_middle and half-width w,
    x / tan(delta - delta_middle) = (d*d + w*w - d*x) / w.
    The slope remains defined when the center coincides with the middle
    sample. This model proposes energies for direct scattering checks.
    """
    x, y = e[[0, 2]] - e[1], np.tan(phase[[0, 2]] - phase[1])
    if np.min(abs(y)) < 32 * np.finfo(float).eps:
        return None
    inv = x / y
    slope = (inv[1] - inv[0]) / (x[1] - x[0])
    width = (inv[0] - slope * x[0]) / (1 + slope**2)
    center = e[1] - slope * width
    if 0 < width < (e[2] - e[0]) / 4 and e[0] < center < e[2]:
        return center, width
    return None


def verified_phase_lines(nodes, phases, caps, l_min, direct, screen=None):
    """Test a phase estimate against a held-out point and direct phase increments."""
    rows = np.asarray(phases)
    found = []
    for i in range(1, len(nodes) - 1):
        first, last = i - 1, i + 1
        energies = nodes[first : last + 1]
        # An exactly flat triplet contains no information about a peak.
        lo, mid, hi = rows[first : last + 1]
        max_l = min(caps[first : last + 1])
        delta_lo = np.tan(lo[l_min : max_l + 1] - mid[l_min : max_l + 1])
        delta_hi = np.tan(hi[l_min : max_l + 1] - mid[l_min : max_l + 1])
        # A pole between the endpoints reverses one of the two secant slopes.
        # Positive phase slope and small HWHM yield two equal-sign tangents.
        eligible = np.flatnonzero(delta_lo * delta_hi > 0) + l_min
        for ell in eligible:
            ph = rows[first : last + 1, ell]
            pred = _isolated_line(energies, ph)
            if pred is None:
                continue
            center, width = pred
            if any(
                old_l == ell and abs(center - old_c) < old_w
                for old_l, old_c, old_w in found
            ):
                continue
            hold = i + 2 if center < energies[1] else i - 2
            if not (0 <= hold < len(nodes)) or caps[hold] < ell:
                continue

            def phi(e, c, w):
                return np.arctan2(w, c - e)

            expected = phi(nodes[hold], center, width) - phi(nodes[i], center, width)
            observed = rows[hold, ell] - ph[1]
            mismatch = abs(np.sin(observed - expected))
            if mismatch > 0.2 * abs(np.sin(expected)) + 64 * np.finfo(float).eps:
                continue
            # A close sample substantially improves center accuracy when only
            # the tails were visible on the original mesh.
            if screen is not None and not screen(int(ell), center, width):
                continue
            es = energies.copy()
            ds = ph.copy()
            for attempt in range(3):
                test = center + np.array([-1.0, 0.0, 1.0]) * width
                if (
                    test[0] <= nodes[0]
                    or test[-1] >= nodes[-1]
                    or len(np.unique(test)) < 3
                ):
                    break
                vals = np.array([direct(float(e), int(ell))[ell] for e in test])
                inc = 0.5 * np.angle(np.exp(2j * np.diff(vals)))
                if np.all((inc > 0.45) & (inc < 1.1)):
                    if not any(
                        l == ell and abs(center - c) < min(width, w) / 2
                        for l, c, w in found
                    ):
                        found.append((int(ell), float(center), float(width)))
                    break
                es = np.r_[es, test[1]]
                ds = np.r_[ds, vals[1]]
                order = np.argsort(abs(es - center), kind="stable")[:3]
                ids = order[np.argsort(es[order])]
                if len(np.unique(es[ids])) < 3:
                    break
                pred = _isolated_line(es[ids], ds[ids])
                if pred is None:
                    break
                center, width = pred
    for ell, center, width, i in _tail_proposals(nodes, rows, caps, l_min):
        if any(l == ell and abs(center - c) < max(w, width) for l, c, w in found):
            continue
        # The initial prediction uses only far tails. One direct evaluation
        # near its center may still be many linewidths away. Correct from
        # the measured residual phase relative to the smooth local baseline.
        if screen is not None and not screen(ell, center, width):
            continue
        raw = np.unwrap(2 * rows[i : i + 4, ell]) * 0.5
        back = raw - np.arctan(width / (center - nodes[i : i + 4]))
        for attempt in range(5):
            tests = center + np.array([-1.0, 0.0, 1.0]) * width
            if (
                tests[0] <= nodes[i + 1]
                or tests[-1] >= nodes[i + 2]
                or len(np.unique(tests)) < 3
            ):
                break
            measured = np.array([direct(float(e), ell)[ell] for e in tests])
            inc = 0.5 * np.angle(np.exp(2j * np.diff(measured)))
            if np.all((inc > 0.45) & (inc < 1.1)):
                if not any(
                    l == ell and abs(center - c) < min(width, w) / 2
                    for l, c, w in found
                ):
                    found.append((ell, center, width))
                break
            background = np.interp(center, nodes[i : i + 4], back)
            tangent = np.tan(measured[1] - background)
            if abs(tangent) < np.finfo(float).eps:
                break
            center += width / tangent
    return found


def _tail_proposals(nodes, rows, caps, l_min):
    """Infer a tail after eliminating smooth background terms on nearby scouts.

    Divided differences of order m eliminate polynomials of degree < m.
    For -w/(E-c) the result is (-1)**(m+1) w divided by the product
    of the m+1 offsets. Two successive differences locate c, and two
    additional differences check the prediction before new wave solves.
    """
    differences = 0.5 * np.unwrap(2 * rows, axis=0)
    cap = np.asarray(caps)
    for order in range(1, 5):
        differences = (
            np.diff(differences, axis=0) / (nodes[order:] - nodes[:-order])[:, None]
        )
        if order == 1 or len(differences) < 4:
            continue
        a, b = differences[1:-2, l_min:], differences[2:-1, l_min:]
        block_ids, channels = np.nonzero(a * b < 0)
        for block, channel in zip(block_ids, channels):
            i, ell = block + 1, channel + l_min
            if ell > min(cap[i - 1 : i + order + 3]):
                continue
            left, right = a[block, channel], b[block, channel]
            last = i + order + 1
            center = nodes[i] - right * (nodes[last] - nodes[i]) / (left - right)
            if not nodes[i + 1] < center < nodes[last - 1]:
                continue
            j = np.searchsorted(nodes, center) - 1
            nearest = min(center - nodes[j], nodes[j + 1] - center)
            sign = (-1) ** (order + 1)
            width = sign * left * np.prod(nodes[i:last] - center)
            if not 8 * np.spacing(center) < width < 0.1 * nearest:
                continue
            for h in [i - 1, i + 2]:
                offsets = nodes[h : h + order + 1] - center
                predicted = sign * width / np.prod(offsets)
                noise = 64 * np.finfo(float).eps / min(np.diff(offsets)) ** order
                if abs(differences[h, ell] - predicted) > 0.2 * abs(predicted) + noise:
                    break
            else:
                yield int(ell), float(center), float(width), j - 1
