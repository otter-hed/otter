"""Finite-grid Hartree preconditioning of potential mixing.

The tridiagonal elimination reuses the discrete radial-response construction.
Here the boundary is the existing finite-box Hartree map: no exterior density
or screening pole is added. The physical density and potential maps are not
modified; only their residual supplied to the SCF mixer is transformed.
"""

import numpy as np
from scipy.linalg import solveh_banded


def screened_residual(r, residual, susceptibility):
    """Solve ``step + H(chi*step) = residual`` on the native radial grid.

    ``H`` is Otter's trapezoidal spherical Hartree operator. Arrays have
    axis (radius); r is in Bohr, potentials in Ha and nonnegative chi in
    Bohr**-3/Ha. With y=r*H(chi*step), the two boundary rows enforce zero
    enclosed charge at r[0] and zero exterior density at r[-1]. The symmetric
    tridiagonal system is positive definite, including when chi vanishes.
    Its inverse preserves the zero of the physical SCF residual.
    """
    r, residual, chi = [np.asarray(a, dtype=float)
                         for a in (r, residual, susceptibility)]
    if (r.ndim != 1 or r.size < 3 or residual.shape != r.shape
            or chi.shape != r.shape or np.any(r <= 0) or np.any(chi < 0)
            or np.any(np.diff(r) <= 0)
            or not all(np.all(np.isfinite(a)) for a in (r, residual, chi))):
        raise ValueError('Finite potentials, nonnegative chi and ordered r required.')
    if not np.any(chi):
        return residual.copy()
    h = np.diff(r)
    weights = np.r_[h[0], h[:-1]+h[1:], h[-1]]
    diagonal = np.r_[1/h[0]+1/r[0], 1/h[:-1]+1/h[1:], 1/h[-1]]
    diagonal += 2*np.pi*weights*chi
    band = np.zeros((2, r.size))
    band[0], band[1, :-1] = diagonal, -1/h
    rhs = 2*np.pi*weights*r*chi*residual
    y = solveh_banded(band, rhs, lower=True, check_finite=False)
    return residual-y/r


def tail_mixing_target(r, previous, mapped, mu, temperature, params):
    """Apply the explicit tail-response preconditioner to a mixing target.

    The local ideal susceptibility approximates the long-range Hartree
    Jacobian outside the fit handoff. Exchange and fitted-column derivatives
    remain in the nonlinear map and are not approximated in the final density.
    """
    if (
        not params.get('tail_response_precondition', False)
        or params.get('tail_mode') != 'in_scf'
        or params.get('tail_model')
        not in ('response_linear', 'three_column', 'starrett')
    ):
        return mapped
    from .continuum.tail_response import derivatives

    chi = np.zeros_like(r)
    cut = float(params['tail_r_cut'])
    chi[r >= cut] = float(derivatives(float(mu), float(temperature))[0])
    return previous + screened_residual(r, mapped-previous, chi)
