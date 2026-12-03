"""Finite-temperature response used by the retained density continuation.

The ideal-gas derivatives are direct derivatives of the Fermi occupation.
The imaginary-wave-number response is the Feynman-parameter continuation
of the static independent-electron response. Its dielectric zero includes
Dirac exchange. This is the existing Otter response approximation; it is
not part of the original Starrett--Saumon Appendix-B formula. A missing
axis root is reported explicitly, not replaced by a different response.
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


class ResponsePoleError(ValueError):
    """The selected density response has no qualified screening pole."""

    def __init__(self, mu, temperature, n0, diagnostics):
        self.details = dict(diagnostics, mu_ha=mu, temperature_ha=temperature,
                            n0_bohr3=n0)
        status = diagnostics['status']
        reason = ('no purely imaginary screening pole in the retained response'
                  if status == 'no_imaginary_axis_pole'
                  else 'screening pole unresolved in the retained response')
        super().__init__(
            f'Density-tail response: {reason}; status={status}, '
            f'mu={mu:.12g} Ha, T={temperature:.12g} Ha, n0={n0:.12g} a0^-3.'
        )

    def __reduce__(self):
        d = self.details
        return type(self), (d['mu_ha'], d['temperature_ha'], d['n0_bohr3'], d)


@lru_cache(maxsize=8)
def gaussian_rule(order):
    """Cache immutable Gaussian nodes and weights, independent of state."""
    x, w = np.polynomial.legendre.leggauss(order)
    x.flags.writeable = w.flags.writeable = False
    return x, w


def derivatives(mu, temperature, order=32):
    """Uniform dn/dmu and d²n/dmu² with panels around the Fermi surface.

    Integrating in sqrt(E) removes the density-of-states endpoint cusp.
    Panel boundaries track (E-mu)/T; the exponentially small omitted upper
    tail has occupation below exp(-45). No AA energy cutoff is changed.
    """
    mu = np.asarray(mu)
    if temperature <= 0 or not np.isfinite(temperature) or not np.all(np.isfinite(mu)):
        raise ValueError('Finite chemical potential and positive temperature required.')
    x, w = gaussian_rule(order)
    knots = np.maximum(mu[..., None] + temperature * np.array(
        [-45., -12., -4., 0., 4., 12., 45.]), 0.)
    knots = np.concatenate((np.zeros_like(mu[..., None]), knots,
        (np.maximum(mu, 0.) + 45 * temperature)[..., None]), axis=-1)
    knots = np.sqrt(knots)
    half = np.diff(knots, axis=-1) / 2
    nodes = (knots[..., 1:] + knots[..., :-1])[..., None] / 2 + half[..., None] * x
    f = expit((mu[..., None, None] - nodes**2) / temperature)
    weight = 2 * np.sqrt(2) / (np.pi**2 * temperature) * half[..., None] * w * nodes**2
    first = np.sum(weight * f * (1 - f), axis=(-2, -1))
    second = np.sum(weight * f * (1 - f) * (1 - 2 * f), axis=(-2, -1)) / temperature
    return first, second


def imaginary_response(kappa, mu, temperature, *, order=96):
    """Evaluate positive chi(i kappa), with spin two and atomic units.

    The retained Feynman-parameter identity is
    chi(i kappa) = integral_0^1 n0'(mu+s(1-s)kappa²/2) ds.
    Its derivation and continuation domain are recorded in the private
    screening-response study. This is not the published B3 prescription.
    """
    if kappa < 0 or not np.isfinite(kappa):
        raise ValueError('A finite nonnegative imaginary wave number is required.')
    x, w = gaussian_rule(order)
    s = (x + 1) / 2
    shifted = mu + s * (1 - s) * kappa**2 / 2
    values = derivatives(shifted, temperature)[0]
    return float(w @ values / 2)


def _axis_absence_bound(response, fx, upper, *, panels=128):
    """Bound the dielectric equation on its positive-stiffness interval.

    For a three-dimensional ideal gas at T>0, n0''(mu)>0, hence chi(i*k)
    increases with k. With Dirac fx<0, S(k)=1+fx*chi(k) decreases. Once S
    is nonpositive, D(k)=k²*S(k)-4*pi*chi(k) is strictly negative. On a
    preceding interval [a,b], D(k) <= b²*S(a)-4*pi*chi(a). This bound tests
    the retained formula; it does not assume a different screening mode.
    Its numerical use relies on the separately checked response quadrature.
    """
    def stiffness(k):
        return 1 + fx * response(k)

    for _ in range(12):
        if stiffness(upper) <= 0:
            break
        upper *= 2
    else:
        return dict(absence_bound_resolved=False)
    edge = brentq(stiffness, 0., upper, xtol=1e-13)
    grid = np.linspace(0., edge, panels + 1)
    chi = np.array([response(k) for k in grid[:-1]])
    bounds = grid[1:]**2 * (1 + fx*chi) - 4*np.pi*chi
    bound = float(np.max(bounds))
    scale = max(float(np.max(abs(bounds))), 4*np.pi*float(chi[0]))
    separated = bound < -64*np.finfo(float).eps*scale
    return dict(absence_bound_resolved=bool(separated),
                positive_stiffness_upper=float(edge),
                equation_upper_bound=bound, bound_panels=panels)


def axis_poles(mu, temperature, n0):
    """Find the first bracketed dielectric zero on a finite imaginary-axis scan.

    Successful scan results retain their existing values. A failed scan is
    distinguished from a negative bound on the entire possible axis-root
    domain. Neither finding nor excluding an axis pole classifies complex
    poles or certifies the density tail.
    """
    if not np.isfinite(n0) or n0 <= 0:
        raise ValueError('A positive finite background density is required.')
    chi = float(derivatives(mu, temperature)[0])
    fx = -(3 / np.pi)**(1 / 3) / (3 * n0**(2 / 3))
    stiffness = 1 + fx * chi
    radius = float(np.sqrt(8 * abs(min(mu, 0.) - 1j * np.pi * temperature)))
    result = dict(chi=chi, fx=fx, stiffness=stiffness,
        k_tf=float(np.sqrt(4 * np.pi * chi)), analytic_radius=radius,
        continuation_domain='connected_strip_preimage')
    if stiffness <= 0:
        return dict(result, status='nonpositive_stiffness')
    local = float(np.sqrt(4 * np.pi * chi / stiffness))
    result['k_local'] = local

    def equation(k):
        response = imaginary_response(k, mu, temperature)
        return k*k*(1 + fx*response) - 4*np.pi*response

    grid = np.linspace(0., 4 * local, 101)
    previous = equation(0.)
    for left, right in zip(grid[:-1], grid[1:]):
        value = equation(right)
        if previous * value < 0:
            root = float(brentq(equation, left, right, xtol=1e-13))
            return dict(result, status='qualified_pole', k_quantum=root,
                chi_pole=imaginary_response(root, mu, temperature),
                pole_over_radius=root / radius, scanned_upper=float(right))
        previous = value
    control = _axis_absence_bound(
        lambda k: imaginary_response(k, mu, temperature), fx, grid[-1]
    )
    status = ('no_imaginary_axis_pole' if control['absence_bound_resolved']
              else 'no_bracketed_axis_root')
    return dict(result, **control, status=status, scanned_upper=float(grid[-1]))


@lru_cache(maxsize=64)
def response_coefficients(mu, temperature, n0):
    """Return susceptibility, curvature and pole for an exact state key.

    Cache entries contain three scalars. Failed pole searches are not cached.
    """
    pole = axis_poles(mu, temperature, n0)
    if pole['status'] != 'qualified_pole':
        raise ResponsePoleError(mu, temperature, n0, pole)
    return (pole['chi_pole'], float(derivatives(mu, temperature)[1]),
            pole['k_quantum'])
