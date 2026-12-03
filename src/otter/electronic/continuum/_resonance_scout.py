"""Find shape-resonance candidates on a single full-system scattering potential."""

import numpy as np
from scipy.optimize import brentq
from scipy.signal import find_peaks

from ._resonance_filter import PhaseProbeFilter
from ._resonance_phase import _isolated_line, verified_phase_lines


def _scout_channel(
    points, sampled, caps, l_min, probe, probe_filter, e_min, barrier_top
):
    """Confirm phase hints on one partial wave using cached and held-out phases."""
    phases = np.asarray([row[1] for row in sampled])
    known = dict(zip(points, phases))
    calls = {}
    hints = []

    def phase(energy, ell):
        if energy in known:
            return known[energy]
        key = (float(energy), int(ell))
        if key not in calls:
            calls[key] = probe(*key)
        return calls[key]

    credible = []

    def screen(ell, c, w):
        if not e_min <= c <= barrier_top or not probe_filter.accepts_hint(
            points, phases, caps, ell, c, w
        ):
            return False
        j = np.searchsorted(points, c)
        sl = slice(max(0, j - 4), min(len(points), j + 4))
        es = points[sl]
        if len(es) < 5 or np.min(caps[sl]) < ell:
            return False
        sig = 0.5 * np.unwrap(2 * phases[sl, ell])
        model = np.arctan2(w, c - es)
        residual = 0.5 * np.unwrap(2 * (sig - model))
        x = (es - c) / max(abs(es - c))
        design = np.polynomial.polynomial.polyvander(x, min(3, len(es) - 4))
        # Remove exactly the same polynomial backgrounds from both hypotheses.
        q, _ = np.linalg.qr(design)

        def noise(y):
            y = y - y[0]
            return np.linalg.norm(y - q @ (q.T @ y))

        credible_fit = (
            noise(residual) < 0.55 * noise(sig)
            and noise(sig) > 64 * np.finfo(float).eps
        )
        if credible_fit:
            credible.append((ell, c, w))
        return credible_fit

    found = verified_phase_lines(points, phases, caps, l_min, phase, screen=screen)
    # A close pair may have a credible far tail but two displaced local maxima.
    # Require directly observed positive phase motion near the predicted pole.
    for ell, c, w in credible:
        if any(k == ell and abs(c - v) < 4 * max(w, z) for k, v, z in found):
            continue
        es = c + w * np.array(
            [-8.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
        )
        es = np.unique(es[(es >= points[0]) & (es <= points[-1])])
        if len(es) < 3:
            continue
        vals = np.array([phase(t, ell)[ell] for t in es])
        inc = 0.5 * np.angle(np.exp(2j * np.diff(vals)))
        for j in range(len(inc) - 1):
            if min(inc[j : j + 2]) > 0.15 and sum(inc[j : j + 2]) > 1.0:
                found.append((ell, es[j + 1], (es[j + 2] - es[j]) / 2))
                break

    theta = np.sin(2 * phases)
    phase_step = 0.5 * np.angle(np.exp(2j * np.diff(phases, axis=0)))
    eligible = (theta[:-1] >= 0) & (theta[1:] < 0) & (phase_step > 0.025)
    eligible &= (np.cos(2 * phases[:-1]) < 0) | (np.cos(2 * phases[1:]) < 0)
    for j, l in zip(*np.nonzero(eligible)):
        if l < l_min or l > min(caps[j : j + 2]):
            continue
        a, b = points[j : j + 2]
        if any(k == l and a - 4 * z <= v <= b + 4 * z for k, v, z in found):
            continue
        ell = int(l)
        if a > barrier_top or not probe_filter.accepts_crossing(
            points, phases, caps, ell, j, phase_step[j, ell]
        ):
            continue
        center = brentq(
            lambda e, ell=ell: np.sin(2 * phase(e, ell)[ell]),
            a,
            b,
            xtol=8 * np.spacing(float(b)),
        )
        if np.cos(2 * phase(center, ell)[ell]) >= 0:
            continue
        scale = (b - a) / phase_step[j, ell]
        test = center + np.array([-4.0, 0.0, 4.0]) * scale
        if test[0] <= points[0] or test[-1] >= points[-1]:
            continue
        angles = np.array([phase(e, ell)[ell] for e in test])
        pred = _isolated_line(test, angles)
        if pred is None:
            continue
        c, w = pred
        es = c + np.array([-1.0, 0.0, 1.0]) * w
        if es[0] <= points[0] or es[-1] >= points[-1]:
            continue
        inc = 0.5 * np.angle(np.exp(2j * np.diff([phase(e, ell)[ell] for e in es])))
        if np.all((inc > 0.45) & (inc < 1.1)):
            found.append((ell, c, w))
    for ell, c, w in found:
        if not any(k == ell and abs(c - old) < min(w, s) / 2 for k, old, s in hints):
            hints.append((ell, c, w))
    return hints, len(calls)


def _channel_grid(energies, caps, ell, lower, upper):
    eligible = energies[(caps >= ell) & (energies >= lower)]
    stop = eligible.searchsorted(upper, side="right")
    return eligible[:stop + 4], int(stop)


def locate(
    r, potential, nodes, cap, batch, probe, counts, l_min, e_min,
    radius=None, cached_nodes=(),
):
    """Inspect only partial waves with a well followed by a positive barrier."""
    hints = []
    calls = 0
    tested = []
    if not len(nodes):
        nodes = np.sort(cached_nodes)
    caps = np.array([cap(e) for e in nodes])
    if not caps.size:
        return hints, {"additional_phase_requests": 0, "channels": tested}
    gate = PhaseProbeFilter(r, potential)
    cached_grid = None
    for ell in range(max(1, l_min), int(max(caps)) + 1):
        centrifugal = np.divide(
            ell * (ell + 1), 2 * r**2, out=np.full(r.shape, np.inf), where=r > 0
        )
        radial = potential + centrifugal
        wells = find_peaks(-radial)[0]
        crests = find_peaks(radial)[0]
        crests = [j for j in crests if radial[j] > e_min and np.any(wells < j)]
        if not crests:
            continue
        top = max(radial[j] for j in crests)
        grid, inside = _channel_grid(nodes, caps, ell, e_min, top)
        if inside < 2 or len(grid) < 5:
            if cached_grid is None:
                energies = np.union1d(nodes, cached_nodes)
                cached_grid = energies, np.array([cap(e) for e in energies])
            grid, inside = _channel_grid(*cached_grid, ell, e_min, top)
        record = {
            "l": ell,
            "barrier_height": float(top),
            "barrier_radii": [float(r[j]) for j in crests],
            "nodes_below_barrier": inside,
        }
        if inside < 2 or len(grid) < 5:
            tested.append(dict(record, status="insufficient_sampling",
                               confirmed_peaks=None, added_probe_solves=0))
            continue
        before_channel = sum(counts())
        sampled = [
            (density, phase[: ell + 1]) for density, phase in batch(grid.tolist())
        ]
        found, work = _scout_channel(
            grid,
            sampled,
            np.minimum([cap(e) for e in grid], ell),
            ell,
            probe,
            gate,
            e_min,
            top,
        )
        # A threshold-broadened line need not fit the constant-width model.
        # Require both a measured phase crossing and an existing density crest.
        ph = np.array([p[1][ell] for p in sampled])
        step = 0.5 * np.angle(np.exp(2j * np.diff(ph)))
        cross = (np.sin(2 * ph[:-1]) >= 0) & (np.sin(2 * ph[1:]) < 0) & (step > 0.025)
        inner = r <= (r[-1] if radius is None else radius)
        weight = np.where(inner, r * r * np.gradient(r), 0.0)
        amplitudes = np.array([weight @ p[0] for p in sampled])
        for j in np.flatnonzero(cross):
            left, right = max(0, j - 3), min(len(grid) - 1, j + 4)
            k = left + int(np.argmax(amplitudes[left : right + 1]))
            if not left < k < right or abs(k - j) > 1:
                continue
            c = float(grid[k])
            if c > top or amplitudes[k] <= 1.05 * max(
                amplitudes[left], amplitudes[right]
            ):
                continue
            if any(abs(c - old_c) < 4 * w for l, old_c, w in found):
                continue
            half = (amplitudes[k] + max(amplitudes[left], amplitudes[right])) / 2
            li = [q for q in range(left, k) if amplitudes[q] <= half]
            ri = [q for q in range(k + 1, right + 1) if amplitudes[q] <= half]
            if not li or not ri:
                continue
            width = (grid[ri[0]] - grid[li[-1]]) / 2
            found.append((ell, c, float(width)))
        accepted = [h for h in found if e_min <= h[1] <= top]
        hints.extend(accepted)
        calls += work
        tested.append(
            {
                **record,
                "status": "searched",
                "added_probe_solves": sum(counts()) - before_channel,
                "confirmed_peaks": len(accepted),
            }
        )
    roots = [
        {"l": int(l), "energy": float(c), "width_est": float(w / 2)}
        for l, c, w in hints
    ]
    return roots, {"additional_phase_requests": calls, "channels": tested}
