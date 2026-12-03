"""Exact free-remainder reuse preserves values and AA-local ownership."""

import weakref

import numpy as np
import pytest

from otter.electronic.continuum import scattering as sc
from otter.numerics.grids import create_sqrt_grid


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_free_remainder_cache_is_exact_bounded_and_immutable(dtype):
    r = np.linspace(.01, 5., 64).astype(dtype)
    cache = sc._FreeBasisCache(4 * r.nbytes)
    expected = sc._free_channel_remainder_uncached(r, .2, 4)
    actual = cache.remainder(r, .2, 4)
    np.testing.assert_array_equal(actual, expected)
    assert cache.remainder(r.copy(), .2, 4) is actual
    assert not actual.flags.writeable
    for radius, energy, ell in ((r, .3, 4), (r, .2, 5), (r * 1.01, .2, 4)):
        np.testing.assert_array_equal(cache.remainder(radius, energy, ell),
            sc._free_channel_remainder_uncached(radius, energy, ell))
        assert cache.remainder_nbytes <= cache.remainder_max_bytes
    other = r.astype(np.float64 if dtype == np.float32 else np.float32)
    np.testing.assert_array_equal(cache.remainder(other, .2, 4),
        sc._free_channel_remainder_uncached(other, .2, 4))
    cache = sc._FreeBasisCache(1)
    cache.remainder(r, .2, 4)
    assert not cache.remainders and cache.remainder_nbytes == 0


def test_remainder_and_reference_budgets_are_independent():
    cache = sc._FreeBasisCache(4096)
    r = np.linspace(.01, 5., 64)
    result = cache.remainder(r, .2, 4)
    for ell in range(16):
        cache.tables(r, ell)
    assert cache.remainder(r, .2, 4) is result
    assert cache.nbytes <= cache.max_bytes
    assert cache.remainder_nbytes <= cache.remainder_max_bytes


def test_remainder_scope_released_after_failure():
    reference = None
    with pytest.raises(RuntimeError), sc._free_basis_cache_scope():
        value = sc._free_channel_remainder(np.linspace(.1, 1., 32), .2, 4)
        reference = weakref.ref(value)
        del value
        raise RuntimeError("exercise cache cleanup")
    assert sc._FREE_BASIS_CACHE.get() is None
    assert reference() is None


def test_different_potentials_share_only_the_exact_free_remainder(monkeypatch):
    r = create_sqrt_grid(8., 257).r
    build = sc._free_channel_remainder_uncached
    calls = []

    def counted(radius, energy, ell):
        calls.append((energy, ell))
        return build(radius, energy, ell)

    monkeypatch.setattr(sc, "_free_channel_remainder_uncached", counted)
    with sc._free_basis_cache_scope():
        for potential in (-.1 * np.exp(-r*r), -.11 * np.exp(-r*r)):
            cached, _ = sc.continuum_density_scattering_basis(
                potential, r, [.1, .2], 12, free_completion=True,
                l_cap_strategy="none", match_v_tol=None, match_kr_min=None,
                return_meta=True)
            with monkeypatch.context() as patch:
                patch.setattr(sc, "_free_channel_remainder", build)
                direct, _ = sc.continuum_density_scattering_basis(
                    potential, r, [.1, .2], 12, free_completion=True,
                    l_cap_strategy="none", match_v_tol=None, match_kr_min=None,
                    return_meta=True)
            np.testing.assert_array_equal(cached, direct)
    assert calls == [(.1, 12), (.2, 12)]
