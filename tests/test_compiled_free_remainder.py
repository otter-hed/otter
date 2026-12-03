"""Compiled and SciPy evaluation of the identical free angular remainder."""

import numpy as np
import pytest
from scipy.special import spherical_jn

from otter.electronic.continuum import scattering as sc


def scipy_remainder(radius, energy, cap):
    k = np.sqrt(2 * energy)
    z = k * radius
    a, b = spherical_jn(cap, z), spherical_jn(cap + 1, z)
    return k / np.pi**2 * (z*z*(a*a + b*b) - 2*(cap + 1)*z*a*b)


@pytest.mark.parametrize("energy", [1e-10, 1e-5, .01, 1., 10., 100.])
@pytest.mark.parametrize("radius", [1., 10., 40.])
def test_compiled_remainder_preserves_the_qualified_formula(energy, radius):
    r = np.linspace(1e-4, np.sqrt(radius), 257)**2
    before = r.copy()
    cap = int(np.ceil(np.sqrt(2 * energy) * radius)) + 8
    expected = scipy_remainder(r, energy, cap)
    actual = sc._free_channel_remainder_uncached(r, energy, cap)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-300)
    assert max(abs(actual - expected)) < np.sqrt(2 * energy) * 1e-12
    np.testing.assert_array_equal(r, before)


@pytest.mark.parametrize("radius,energy,cap", [
    (np.array([1., 10.]), .5, 2),
    (np.array([2., 1.]), .5, 8),
    (np.array([1., 2.], dtype=np.float32), .5, 8),
    (np.array([-1., 2.]), .5, 8),
    (np.empty(0), .5, 8),
    (np.array([1., 500.]), .5, 512),
])
def test_inputs_outside_the_qualified_domain_keep_scipy(monkeypatch, radius, energy, cap):
    def unexpected(*args):
        pytest.fail("The compiled kernel must not evaluate an unqualified input")

    monkeypatch.setattr(sc, "_free_channel_remainder_miller", unexpected)
    np.testing.assert_array_equal(
        sc._free_channel_remainder_uncached(radius, energy, cap),
        scipy_remainder(radius, energy, cap),
    )


def test_zero_radius_and_zero_energy_keep_their_limits():
    radius = np.array([0., 1.])
    assert sc._free_channel_remainder_uncached(radius, .5, 8)[0] == 0.
    np.testing.assert_array_equal(
        sc._free_channel_remainder_uncached(radius, 0., 8), np.zeros(2))


def test_aa_cache_reuses_the_compiled_result(monkeypatch):
    original = sc._free_channel_remainder_miller
    calls = []

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(sc, "_free_channel_remainder_miller", counted)
    radius = np.linspace(0., 1., 100)
    with sc._free_basis_cache_scope():
        first = sc._free_channel_remainder(radius, .5, 8)
        second = sc._free_channel_remainder(radius.copy(), .5, 8)
        assert first is second
        assert not first.flags.writeable
    assert len(calls) == 1
