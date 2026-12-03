"""Short regular-origin expansion of the radial Kohn--Sham solution.

The radial equation is Starrett and Saumon (2014), Eq. (A4). The
Frobenius recurrence below is derived in Otter's continuum method notes;
it changes the starting representation, not the differential operator.
"""

import numpy as np
from numba import njit
from numpy.polynomial import Polynomial


def validate_origin_points(value):
    """Zero retains the two-point initializer; sixteen selects the short series."""
    if (not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_)) or value not in (0, 16)):
        raise ValueError("origin_points must be 0 or 16.")
    return int(value)


def prepare_origin(r, potential, points, nuclear_charge):
    """Fit the regular potential once, with the known Coulomb cusp removed."""
    points = validate_origin_points(points)
    if not points:
        return None
    if nuclear_charge is None or not np.isfinite(nuclear_charge) or nuclear_charge < 0:
        raise ValueError(
            "A finite nonnegative nuclear_charge is required for the series."
        )
    stop = int(np.searchsorted(r, 0.03))
    if len(r) <= points or stop < 9 or stop >= len(r):
        raise ValueError(
            "The regular-origin fit requires nine samples inside 0.03 Bohr."
        )
    nodes = r[:stop+1]
    scale = float(nodes[-1])
    regular = potential[:stop+1] + nuclear_charge/nodes
    fit = Polynomial.fit(nodes/scale, regular, 6).convert()
    coefficients = np.r_[-nuclear_charge*scale, scale**2*fit.coef]
    # An arbitrary amplitude at the joining radius avoids high-l underflow.
    join = float(r[points-1])
    coefficients *= (join/scale)**np.arange(1, len(coefficients)+1)
    return join, coefficients


@njit(cache=True)
def wave_series(r, energy, ell, scale, coefficients, order=40):
    """Regular solution u = (r/scale)^(l+1) sum a_n (r/scale)^n."""
    b = coefficients.copy()
    b[1] -= energy*scale**2
    a = np.zeros(order)
    a[0] = 1.
    for n in range(1, order):
        for j in range(min(n, len(b))):
            a[n] += 2*b[j]*a[n-1-j]
        a[n] /= n*(n+2*ell+1)
    t = r/scale
    value = np.zeros_like(r)
    for n in range(order-1, -1, -1):
        value = value*t+a[n]
    return t**(ell+1)*value


@njit(cache=True)
def _series_prefixes(r, energy, cap, scale, coefficients):
    values = np.empty((cap+1, 16))
    for ell in range(cap+1):
        values[ell] = wave_series(r[:16], energy, ell, scale, coefficients)
    return values


def origin_seeds(r, energy, cap, prepared):
    """Return short u_l prefixes; no physical normalization is applied here."""
    if prepared is None:
        return None
    scale, coefficients = prepared
    return _series_prefixes(r, energy, cap, scale, coefficients)
