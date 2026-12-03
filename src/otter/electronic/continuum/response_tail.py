"""Explicit finite-radius extension of the Appendix-B density tail.

The screened term follows :cite:t:`StarrettSaumon2014`, Appendix B.
The inverse-cubic Friedel term uses :cite:t:`PironBlenski2011`,
Eqs. (39)--(41). Otter adds an inverse-square sine/cosine pair for the
finite-radius fit. The default prescribed density is the first-order
expansion of the local Fermi density in Eqs. (2) and (6) of
:cite:t:`StarrettSaumon2014`. Its amplitude is fixed before fitting.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import lstsq

from .tail import _hermite_bridge_segment, _tail_fit_indices, tail_parameters


def match_response_tail(
    r: np.ndarray,
    density_prefix: np.ndarray,
    particular: np.ndarray,
    n0: float,
    mu: float,
    temperature: float,
    idx_cut: int,
    *,
    fit_width: float,
    fit_points: int = 20,
    blend_points: int = 8,
) -> tuple[np.ndarray, dict]:
    """Match a response-assisted tail to a strictly bounded quantum prefix.

    Parameters
    ----------
    r : ndarray
        Positive, strictly increasing radial grid in Bohr.
    density_prefix : ndarray
        Quantum density on an initial segment of ``r``, in Bohr**-3.
        The complete fit and blend stencils must lie inside this segment.
    particular : ndarray
        Prescribed response density on all of ``r``, in Bohr**-3. It is
        neither fitted nor normalized. Its physical validity is the caller's
        responsibility; this routine does not construct a response model.
    n0, mu, temperature : float
        Nonnegative background density, chemical potential and positive temperature in
        atomic units, using the same potential zero as the quantum density.
    idx_cut : int
        First radial index replaced by the fitted continuation.
    fit_width : float
        Local fit width in Bohr; it must precede the quantum boundary.
    fit_points, blend_points : int
        Number of sampled fit rows and Hermite blend points.

    Returns
    -------
    density : ndarray
        Original quantum density before the cut and fitted density beyond it.
    diagnostics : dict
        Actual stencil, scaled coefficients, rank, condition number and RMS
        fit residual. A small local residual is not a tail-accuracy estimate.

    Notes
    -----
    The five columns are exp(-k_TF*r)/r and the sine/cosine pairs with
    exp(-2*b*r)/r**2 and exp(-2*b*r)/r**3. Constant column rescaling at the
    cut avoids exponential underflow without changing their span. The same
    centered difference is used on the density and basis slope rows; their
    value and slope weights are the existing B3 values, two and six.
    No charge constraint, positivity clipping or automatic radius change is
    applied. Invalid support, a rank-deficient fit or negative output raises
    ValueError. Held-out orbital validation is required before SCF adoption.
    """
    r = np.asarray(r, dtype=float)
    density = np.asarray(density_prefix, dtype=float)
    particular = np.asarray(particular, dtype=float)
    if (r.ndim != 1 or density.ndim != 1 or particular.shape != r.shape
            or not 4 <= density.size <= r.size or np.any(r <= 0)
            or np.any(np.diff(r) <= 0)
            or not all(np.all(np.isfinite(a)) for a in (r, density, particular))):
        raise ValueError('Finite densities on a positive ordered grid are required.')
    if (not np.all(np.isfinite([n0, mu, temperature, fit_width]))
            or n0 < 0 or temperature <= 0 or fit_width <= 0):
        raise ValueError('Finite inputs, nonnegative n0 and positive T/width required.')
    if (not isinstance(idx_cut, (int, np.integer))
            or not 1 <= idx_cut < density.size - 2
            or not isinstance(fit_points, (int, np.integer)) or fit_points < 5
            or not isinstance(blend_points, (int, np.integer)) or blend_points < 0):
        raise ValueError('An interior cut and integer fit/blend sizes are required.')
    end = idx_cut + max(blend_points, 1)
    if (r[idx_cut] + fit_width >= r[density.size - 1]
            or end >= density.size):
        raise ValueError('The quantum prefix must contain the entire fit and blend.')
    indices, _ = _tail_fit_indices(
        r[:density.size], idx_cut=idx_cut, fit_points=fit_points,
        r_fit_max=r[idx_cut] + fit_width,
    )
    if len(indices) < 5:
        raise ValueError('At least five distinct quantum samples are required.')
    a, b, k = tail_parameters(mu, temperature)
    start = idx_cut - 1
    radius, anchor = r[start:], r[idx_cut]
    ratio = anchor / radius
    envelope = np.exp(-2*b*(radius-anchor)) * ratio**2
    oscillation = envelope[:, None] * np.column_stack(
        (np.sin(2*a*radius), np.cos(2*a*radius))
    )
    basis = np.column_stack((np.exp(-k*(radius-anchor))*ratio,
                             oscillation, oscillation*ratio[:, None]))
    target = density - n0 - particular[:density.size]
    width = r[idx_cut+1] - r[idx_cut]
    span = r[idx_cut+1] - r[idx_cut-1]
    design = np.vstack((basis[indices-start], 2*basis[1],
                        6*width*(basis[2]-basis[0])/span))
    rhs = np.r_[target[indices], 2*target[idx_cut],
                6*width*(target[idx_cut+1]-target[idx_cut-1])/span]
    scales = np.hypot.reduce(design, axis=0)
    coefficients, _, rank, _ = lstsq(design/scales, rhs, lapack_driver='gelsy')
    if rank != 5:
        raise ValueError('The five-column density tail is rank deficient.')
    coefficients /= scales
    fitted = basis @ coefficients
    if blend_points > 1:
        fitted[1:end-start] = _hermite_bridge_segment(
            r[idx_cut:end], y_left=target[idx_cut],
            dy_left=(target[idx_cut+1]-target[idx_cut-1])/span,
            y_right=fitted[end-start-1],
            dy_right=(fitted[end-start]-fitted[end-start-2])/(r[end]-r[end-2]),
        )
    result = np.empty_like(r)
    result[:idx_cut] = density[:idx_cut]
    result[idx_cut:] = n0 + particular[idx_cut:] + fitted[1:]
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError('The density continuation is nonfinite or negative.')
    return result, dict(
        model='response_five', anchor_bohr=float(anchor),
        fit_r_min=float(r[indices[0]]), fit_r_max=float(r[indices[-1]]),
        quantum_radius_bohr=float(r[density.size-1]),
        scaled_coefficients=coefficients.tolist(), rank=int(rank),
        scaled_condition=float(np.linalg.cond(design/scales)),
        fit_rms=float(np.linalg.norm(design@coefficients-rhs)/np.sqrt(len(rhs))),
        approximation='finite_radius', charge_constraint=False,
    )
