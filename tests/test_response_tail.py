"""Analytic and support controls for the explicit five-column continuation."""

import numpy as np
import pytest

from otter.electronic.continuum.response_tail import match_response_tail
from otter.electronic.continuum.tail import tail_parameters


def sample(mu=.3, temperature=.03):
    r = np.linspace(.2, 15., 1601)
    cut = int(np.searchsorted(r, 6.5))
    stop = int(np.searchsorted(r, 8.))
    n0 = .2
    a, b, k = tail_parameters(mu, temperature)
    p = 1e-5*np.exp(-r/3.)
    # Independent unscaled analytic expression, not the fitting implementation.
    density = n0 + p + .03*np.exp(-k*r)/r
    density += np.exp(-2*b*r) * (
        (.01*np.sin(2*a*r)-.02*np.cos(2*a*r))/r**2
        + (.004*np.sin(2*a*r)+.005*np.cos(2*a*r))/r**3)
    return r, cut, stop, n0, p, density


@pytest.mark.parametrize('mu,t', [(.3, .03), (1., .04), (-1., 1.), (2., .2)])
def test_analytic_density_and_prefix_preservation(mu, t):
    r, cut, stop, n0, p, density = sample(mu, t)
    prefix = density[:stop].copy()
    result, meta = match_response_tail(r, prefix, p, n0, mu, t, cut, fit_width=.9)
    np.testing.assert_array_equal(result[:cut], prefix[:cut])
    np.testing.assert_array_equal(prefix, density[:stop])
    np.testing.assert_allclose(result[cut+8:], density[cut+8:], rtol=0, atol=3e-13)
    assert meta['fit_r_max'] < r[stop-1]
    assert not meta['charge_constraint']
    assert meta['rank'] == 5


def test_outer_quantum_samples_do_not_enter_the_fit():
    r, cut, stop, n0, p, density = sample()
    first, meta = match_response_tail(r, density[:stop], p, n0, .3, .03,
                                      cut, fit_width=.9)
    changed = density.copy()
    changed[r > 7.5] += .01*np.sin(r[r > 7.5])
    second, detail = match_response_tail(r, changed, p, n0, .3, .03,
                                         cut, fit_width=.9)
    np.testing.assert_array_equal(first, second)
    assert meta['scaled_coefficients'] == detail['scaled_coefficients']


@pytest.mark.parametrize('option,value', [
    ('fit_width', 2.), ('blend_points', 500), ('fit_points', 4),
    ('fit_points', 5.5), ('blend_points', -1), ('idx_cut', 0),
])
def test_invalid_support_is_rejected(option, value):
    r, cut, stop, n0, p, density = sample()
    options = dict(fit_width=.9, idx_cut=cut)
    options[option] = value
    with pytest.raises(ValueError):
        match_response_tail(r, density[:stop], p, n0, .3, .03, **options)


@pytest.mark.parametrize('invalid', ['unordered', 'nan', 'response_shape'])
def test_invalid_arrays(invalid):
    r, cut, stop, n0, p, density = sample()
    if invalid == 'unordered':
        r[50] = r[49]
    elif invalid == 'nan':
        density[cut] = np.nan
    else:
        p = p[:-1]
    with pytest.raises(ValueError):
        match_response_tail(r, density[:stop], p, n0, .3, .03, cut, fit_width=.9)


def test_underflowed_unscaled_columns_are_supported():
    r = np.linspace(300., 320., 2001)
    cut, stop = 100, 900
    mu, t = -.5, 1.
    a, b, k = tail_parameters(mu, t)
    anchor = r[cut]
    z = r-anchor
    density = .2 + 1e-4*np.exp(-k*z)*anchor/r
    density += 1e-5*np.exp(-2*b*z)*(anchor/r)**2 * (
        np.sin(2*a*z) + .7*np.cos(2*a*z)*anchor/r)
    assert np.all(np.exp(-2*b*r) == 0.)
    output, _ = match_response_tail(r, density[:stop], np.zeros_like(r), .2,
                                    mu, t, cut, fit_width=1.)
    np.testing.assert_allclose(output[cut+8:], density[cut+8:], atol=2e-13, rtol=0.)


def test_negative_continuation_is_not_clipped():
    r, cut, stop, n0, p, density = sample()
    p[r > 10.] = -1.
    with pytest.raises(ValueError, match='negative'):
        match_response_tail(r, density[:stop], p, n0, .3, .03, cut, fit_width=.9)
