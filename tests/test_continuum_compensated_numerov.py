"""Check continuum propagation against independent high-precision arithmetic."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from otter.electronic.continuum import scattering as sc
from otter.numerics.grids import create_sqrt_grid


CASES = (
    (3, 16.601960865251908, 0.004992466643070133),
    (4, 24.39021352690204, 0.019981932622089044),
)


def decimal_wave(r, potential, energy, ell, step):
    """Evaluate the original recurrence with 60 decimal digits, without Numba."""
    with localcontext() as context:
        context.prec = 60
        rr = [Decimal.from_float(float(x)) for x in r]
        vv = [Decimal.from_float(float(x)) for x in potential]
        e, dx = Decimal.from_float(energy), Decimal.from_float(step)
        charge = max(Decimal(0), -(rr[0]*vv[0]+rr[1]*vv[1])/2)
        power = Decimal(ell)+Decimal("0.75")
        centrifugal = 4*ell*(ell+1)+Decimal("0.75")
        h = dx*dx/12
        psi = [rr[i]**power*(1-charge*rr[i]/(ell+1)) for i in range(2)]
        w = [8*x*(e-v)-centrifugal/x for x, v in zip(rr, vv)]
        for i in range(1, len(r)-1):
            psi.append((2*(1-5*h*w[i])*psi[i]
                        -(1+h*w[i-1])*psi[i-1])/(1+h*w[i+1]))
        return np.array([float(value*x.sqrt().sqrt()) for value, x in zip(psi, rr)])


@pytest.mark.parametrize("ell,depth,energy", CASES)
@pytest.mark.parametrize("offset", [-1e-10, 0., 1e-10])
def test_narrow_resonance_phase_matches_decimal_numerov(ell, depth, energy, offset):
    energy += offset
    grid = create_sqrt_grid(8, 4096, rmin=1e-7)
    r = grid.r
    potential = np.where(r < 1., -depth, 0.)
    before = potential.copy()
    step = float(np.diff(np.sqrt(r))[0])
    phases = []
    for propagate in (decimal_wave, sc._numerov_propagate_sqrt_compensated):
        raw = propagate(r, potential, energy, ell, step)
        wave, phase, _, _ = sc._match_scattering_u(
            raw, r, potential, energy, ell, match_fraction=0.2,
            match_kr_min=None, match_v_tol=1e-4,
            match_asymptotic="free", match_fallback="raise",
        )
        assert np.all(np.isfinite(wave))
        phases.append(phase)
    difference = np.angle(np.exp(2j*(phases[1]-phases[0])))/2
    assert abs(difference) < 2.5e-5
    np.testing.assert_array_equal(potential, before)


@pytest.mark.parametrize("ell", [0, 1, 4, 12])
def test_compensated_wave_rescaling_preserves_the_normalized_solution(ell):
    r = create_sqrt_grid(12, 1024, rmin=1e-7).r
    potential = -np.exp(-r)
    step = float(np.diff(np.sqrt(r))[0])
    waves = []
    # The inherited rescaling divides by this factor; positive factors must
    # exceed one to reduce amplitudes.
    for limit in (0., 2., 1e6):
        raw = sc._numerov_propagate_sqrt_compensated(
            r, potential, 0.4, ell, step, limit)
        waves.append(raw/np.linalg.norm(raw))
    np.testing.assert_allclose(waves, np.broadcast_to(waves[0], (3, len(r))),
                               rtol=1e-9, atol=1e-11)


def test_coefficient_retains_energy_increments_smaller_than_the_potential_ulp():
    radius, potential, energy = 0.731, -24.39021352690204, 0.019981932622089044
    h = 1.234567890123456e-7
    with localcontext() as context:
        context.prec = 60
        convert = Decimal.from_float
        reference = []
        actual = []
        for value in (energy, np.nextafter(energy, np.inf)):
            exact = convert(h)*(8*convert(radius)*(convert(value)-convert(potential))
                                -convert(80.75)/convert(radius))
            high, low = sc._numerov_sqrt_coefficient(
                radius, potential, value, 80.75, h, 0.)
            observed = convert(high)+convert(low)
            assert abs(observed-exact) < Decimal("1e-34")
            actual.append(observed)
            reference.append(exact)
        assert actual[1] > actual[0]
        assert abs((actual[1]-actual[0])-(reference[1]-reference[0])) < Decimal("1e-34")
