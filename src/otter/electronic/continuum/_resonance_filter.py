"""Pre-screen requests for additional scattering phases on a fixed potential."""

from functools import cache

import numpy as np
from numpy.polynomial.polynomial import polyvander

from ._resonance_phase import _isolated_line


def _wings_support_line(
    nodes, phases, caps, ell, center, width, *, omit_nearest, ratio
):
    """Compare smooth-background and isolated-line predictions on alternate nodes.

    The line parameters come from the original scout. The alternate nodes are
    held out from the quadratic background fit, not from the initial proposal.
    A one-sided stencil is allowed close to the continuum threshold.
    """
    knot = np.searchsorted(nodes, center)
    start = max(0, min(knot - 5, len(nodes) - 10))
    ids = np.arange(start, min(len(nodes), start + 10))
    ids = ids[caps[ids] >= ell]
    if len(ids) < 8 or not nodes[ids[0]] < center < nodes[ids[-1]]:
        return False
    if omit_nearest:
        ids = np.delete(ids, np.argmin(abs(nodes[ids] - center)))

    offsets = nodes[ids] - center
    design = polyvander(offsets / max(abs(offsets)), 2)
    observed = phases[ids, ell]
    line = np.arctan2(width, -offsets)
    backgrounds = np.column_stack(
        [
            0.5 * np.unwrap(2 * observed),
            0.5 * np.unwrap(2 * (observed - line)),
        ]
    )
    backgrounds -= backgrounds[len(ids) // 2]
    for parity in (0, 1):
        held = np.arange(len(ids)) % 2 == parity
        fit = np.linalg.lstsq(design[~held], backgrounds[~held], rcond=None)[0]
        errors = np.linalg.norm(np.sin(backgrounds[held] - design[held] @ fit), axis=0)
        if errors[0] <= 64 * np.finfo(float).eps or errors[1] > ratio * errors[0]:
            return False
    return True


class PhaseProbeFilter:
    """Gate direct phase probes. Neither predicate assigns quadrature weights."""

    def __init__(self, radius, potential):
        keep = radius > 0
        radii, values = radius[keep], potential[keep]

        @cache
        def pockets(ell):
            barrier = ell * (ell + 1) / (2 * radii**2)
            # Include the vacuum-side value at the edge of a finite well.
            effective = np.r_[values + barrier, barrier[-1]]
            rising = np.diff(effective) > 0
            starts = np.flatnonzero(rising & ~np.r_[False, rising[:-1]])
            ends = np.flatnonzero(rising & ~np.r_[rising[1:], False]) + 1
            floors = np.minimum.accumulate(effective)[starts]
            return [
                (low, high) for low, high in zip(floors, effective[ends]) if high > 0
            ]

        self._pockets = pockets

    def accepts_hint(self, nodes, phases, caps, ell, center, width):
        return _wings_support_line(
            nodes, phases, caps, ell, center, width, omit_nearest=True, ratio=0.55
        )

    def accepts_crossing(self, nodes, phases, caps, ell, j, phase_change):
        left, right = nodes[j : j + 2]
        scale = (right - left) / phase_change
        # The old post-root check always requires center +/- 4*scale in domain.
        if right - 4 * scale <= nodes[0] or left + 4 * scale >= nodes[-1]:
            return False
        if any(low < right and left < high for low, high in self._pockets(ell)):
            return True
        # A trapping pocket is supporting evidence, not a required condition.
        for first in (j - 1, j):
            if first < 0 or first + 3 > len(nodes):
                continue
            sl = slice(first, first + 3)
            predicted = _isolated_line(nodes[sl], phases[sl, ell])
            if predicted is None or not left <= predicted[0] <= right:
                continue
            if _wings_support_line(
                nodes, phases, caps, ell, *predicted, omit_nearest=False, ratio=0.1
            ):
                return True
        return False
