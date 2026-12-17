from __future__ import annotations

import numpy as np
import pytest

from otter.electronic.continuum.scattering import (
    _numerov_propagate_sqrt_numba,
    _prepare_numerov_geometry,
    continuum_density_scattering_basis,
)
from otter.numerics.grids import create_sqrt_grid


def test_continuum_numerov_seed_includes_coulomb_cusp() -> None:
    charge = 6.0
    grid = create_sqrt_grid(rmax=2.0, N=512, rmin=1.0e-5)
    r = grid.r
    potential = -charge / r

    radial = _numerov_propagate_sqrt_numba(
        r,
        potential,
        1.0,
        0,
        float(grid.dxi),
    )
    reduced = radial[:2] / r[:2]
    slope = (reduced[1] - reduced[0]) / (r[1] - r[0])
    intercept = reduced[0] - slope * r[0]

    np.testing.assert_allclose(slope / intercept, -charge, rtol=2.0e-4)
    geometry = _prepare_numerov_geometry(r, potential)
    assert float(np.asarray(geometry["origin_charge"])) == charge


def test_external_continuum_has_zero_origin_charge() -> None:
    grid = create_sqrt_grid(rmax=2.0, N=128, rmin=1.0e-5)
    geometry = _prepare_numerov_geometry(grid.r, np.zeros_like(grid.r))

    assert float(np.asarray(geometry["origin_charge"])) == 0.0


def test_explicit_cusp_is_independent_of_the_regular_potential():
    grid = create_sqrt_grid(30., 4096, rmin=1e-5)
    for z in (0., 13.):
        potential = -z / grid.r - 3.
        geom = _prepare_numerov_geometry(grid.r, potential, nuclear_charge=z)
        assert geom["origin_charge"] == z
        inferred = _prepare_numerov_geometry(grid.r, potential)
        assert inferred["origin_charge"] == pytest.approx(z, abs=1e-12)


def test_default_origin_cache_respects_the_supplied_charge():
    r = create_sqrt_grid(30., 512, rmin=1e-5).r
    v = -np.exp(-r)/r
    args = (v, r, np.array([.1]), 0)
    opts = dict(energy_cache={}, nuclear_charge=1.)
    basis = continuum_density_scattering_basis(*args, **opts)
    reused = continuum_density_scattering_basis(*args, **opts)
    np.testing.assert_array_equal(reused, basis)
    opts["nuclear_charge"] = 0.
    with pytest.raises(ValueError, match="origin controls"):
        continuum_density_scattering_basis(*args, **opts)
