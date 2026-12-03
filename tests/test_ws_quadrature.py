"""WS occupations must not inherit a trapezoid bias from the background."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, root
from scipy.special import expit

from otter.electronic.ks_dft import _electron_count, _ws_cubic_weights


@pytest.mark.parametrize("size", [17, 128, 4096])
@pytest.mark.parametrize("radius", [0.731, 1.0, 3.0, 4.0])
def test_uniform_density_on_irregular_mesh(size, radius):
    r = np.linspace(1e-4, np.sqrt(3.0), size)**2
    expected = 4*np.pi*0.13*(min(radius, r[-1])**3-r[0]**3)/3
    assert _electron_count(r, np.full_like(r, 0.13), radius) == pytest.approx(
        expected, rel=4e-15, abs=1e-14)


def test_charge_cubic_is_exact_at_an_off_grid_boundary():
    r = np.array([0.01, 0.04, 0.2, 0.7, 1.1, 1.9, 3.0])
    charge = 2 + 0.3*r - 0.2*r*r + 0.1*r**3
    integral = lambda x: 2*x + 0.15*x*x - 0.2*x**3/3 + 0.025*x**4
    radius = 1.37
    assert _electron_count(r, charge/r**2, radius) == pytest.approx(
        4*np.pi*(integral(radius)-integral(r[0])), rel=2e-15)


@pytest.mark.parametrize("z", [1., 6., 13.])
def test_hydrogenic_density_against_independent_quadrature(z):
    r = np.linspace(1e-5, np.sqrt(15.), 4096)**2
    radius = 1.37/z
    density = z**3/np.pi*np.exp(-2*z*r)
    expected = quad(lambda x: 4*z**3*x*x*np.exp(-2*z*x),
                    r[0], radius, epsabs=1e-13, epsrel=1e-13)[0]
    assert _electron_count(r, density, radius) == pytest.approx(expected, abs=2e-10)


def test_smooth_density_refines_at_fourth_order():
    radius, errors = 1.137, []
    expected = quad(lambda x: 4*np.pi*x*x*np.exp(-x), 0., radius,
                    epsabs=1e-13, epsrel=1e-13)[0]
    for size in (65, 129, 257):
        r = np.linspace(0., np.sqrt(3.), size)**2
        errors.append(abs(_electron_count(r, np.exp(-r), radius)-expected))
    assert errors[0]/errors[1] > 12
    assert errors[1]/errors[2] > 12


def test_boundary_is_continuous_at_grid_nodes():
    r = np.linspace(0., 2., 81)**2
    density = 0.3 + np.exp(-r)
    node = r[37]
    values = [_electron_count(r, density, node+offset)
              for offset in (-1e-10, 0., 1e-10)]
    expected_derivative = 4*np.pi*node*node*density[37]
    assert (values[2]-values[0])/2e-10 == pytest.approx(
        expected_derivative, rel=3e-6)
    assert values[0] < values[1] < values[2]


def test_linearity_preserves_spectral_occupations_and_inputs():
    r = np.linspace(0., np.sqrt(3.), 257)**2
    basis = np.array([np.exp(-r), np.ones_like(r), r*np.exp(-2*r)])
    original = basis.copy()
    weights = np.array([0.7, 0.2, 0.1])
    counts = [_electron_count(r, row, 1.317) for row in basis]
    assert _electron_count(r, weights@basis, 1.317) == pytest.approx(
        weights@counts, rel=3e-15)
    np.testing.assert_array_equal(basis, original)


def test_sphere_occupation_root_is_continuous_and_neutral():
    # Uniform spectral densities give analytic roots at continuously varying
    # sphere radii, including crossings of radial grid nodes.
    r = np.linspace(0., np.sqrt(5.), 65)**2
    radius, temperature = 1.137, 0.7
    target_mu, energies, amplitudes = -0.4, np.array([0.1, 1.3]), np.array([0.2, 0.7])
    volume = 4*np.pi*radius**3/3
    charge = volume*(amplitudes@expit((target_mu-energies)/temperature))
    roots = []
    for sphere in (radius, r[33]-1e-8, r[33], r[33]+1e-8):
        target = charge*(sphere/radius)**3
        counts = np.array([_electron_count(r, np.full_like(r, a), sphere)
                           for a in amplitudes])
        root = brentq(lambda mu: counts@expit((mu-energies)/temperature)-target,
                      -10., 10., xtol=1e-13)
        roots.append(root)
        assert abs(counts@expit((root-energies)/temperature)-target) < 1e-12
    np.testing.assert_allclose(roots, target_mu, rtol=0., atol=1e-12)


def test_two_sphere_common_mu_and_volume_constraint():
    fractions = np.array([0.4, 0.6])
    radii = np.array([1.137, 1.717])
    temperature, expected_mu = 0.7, -0.4
    background = lambda mu: 0.2*expit(mu/temperature)
    volume = fractions@(4*np.pi*radii**3/3)
    grids = [np.linspace(0., np.sqrt(4.), size)**2 for size in (513, 1025)]
    amplitudes = [0.3, 0.7]
    charges = np.array([quad(lambda r: 4*np.pi*r*r*(a*np.exp(-r)
        + background(expected_mu)), 0., radius, epsabs=1e-12)[0]
        for a, radius in zip(amplitudes, radii)])

    def residual(values):
        mu, log_ratio = values
        ratio = np.exp(log_ratio)
        second = (3*volume/(4*np.pi*(fractions[0]*ratio**3+fractions[1])))**(1/3)
        spheres = [second*ratio, second]
        return np.array([_electron_count(r, a*np.exp(-r)+background(mu), radius)-q
            for r, a, radius, q in zip(grids, amplitudes, spheres, charges)])

    answer = root(residual, [0., 0.])
    assert answer.success
    assert max(abs(residual(answer.x))) < 1e-10
    np.testing.assert_allclose(answer.x, [expected_mu, np.log(radii[0]/radii[1])],
                               rtol=0., atol=2e-9)


def test_explicit_legacy_rule_and_small_spheres_are_preserved():
    r = np.array([0.1, 0.7, 1.1, 1.9, 3.0])
    density = np.full_like(r, 0.4)
    mask = r <= 1.37
    expected = 4*np.pi*np.trapezoid(density[mask]*r[mask]**2, r[mask])
    assert _electron_count(r, density, 1.37, interpolate_boundary=False) == expected
    assert _electron_count(r, density, 0.05) == pytest.approx(4*np.pi*0.4*0.05**3/3)
    assert _electron_count([], [], 1.) == 0.
    assert _electron_count([0.1], [1.], 1.) == 0.


def test_unsolved_outer_density_is_not_needed_for_a_supported_sphere():
    r = np.linspace(0., 3., 601)
    density = 0.3 + np.exp(-r)
    partial = density.copy()
    partial[400:] = np.nan
    assert _electron_count(r, partial, 1.37) == pytest.approx(
        _electron_count(r, density, 1.37), rel=1e-14)
    # The same continuous radius integral is used at adjacent grid nodes.
    assert _electron_count(r, partial, r[399]) == pytest.approx(
        _electron_count(r[:400], density[:400], r[399]), rel=1e-15)
    with pytest.raises(ValueError, match="cover the WS sphere"):
        _electron_count(r, partial, 2.1)
    partial[100] = np.nan
    with pytest.raises(ValueError, match="cover the WS sphere"):
        _electron_count(r, partial, 1.37)


@pytest.mark.parametrize("r,n", [([0., 1., 0.5], [1., 1., 1.]),
                                 ([0., 1.], [1.])])
def test_invalid_grid_or_density_fails(r, n):
    with pytest.raises(ValueError):
        _electron_count(r, n, 0.7)


@pytest.mark.parametrize("size", [2, 3, 4, 5, 17, 257, 4096])
@pytest.mark.parametrize("fraction", [0.001, 0.317, 1.0, 1.3])
def test_cached_weights_preserve_the_direct_spline(size, fraction):
    random = np.random.default_rng(size)
    r = 0.01 + np.r_[0., np.cumsum(random.uniform(0.2, 2., size-1))]
    r *= 3. / r[-1]
    density = random.normal(size=size)
    radius = r[0] + fraction * (r[-1]-r[0])
    expected = 4*np.pi*CubicSpline(r, density*r**2).integrate(
        r[0], min(radius, r[-1]))
    assert _electron_count(r, density, radius) == pytest.approx(
        expected, rel=1e-13, abs=1e-11)


def test_cached_geometry_tracks_contents_radius_and_supported_domain():
    _ws_cubic_weights.cache_clear()
    r = np.linspace(.001, 3., 601)
    density = 0.3 + np.exp(-r)
    _electron_count(r, density, 1.37)
    original = density.copy()
    _electron_count(r.copy(), density*2, 1.37)
    assert _ws_cubic_weights.cache_info().hits == 1
    assert _ws_cubic_weights.cache_info().misses == 1
    # An in-place grid edit must not reuse an identity-based cache entry.
    r[12] += .001
    _electron_count(r, density, 1.37)
    _electron_count(r, density, 1.38)
    partial = density.copy()
    partial[400:] = np.nan
    result = _electron_count(r, partial, 1.37)
    expected = 4*np.pi*CubicSpline(r[:400], density[:400]*r[:400]**2).integrate(
        r[0], 1.37)
    assert result == pytest.approx(expected, rel=1e-13, abs=1e-11)
    assert _ws_cubic_weights.cache_info().misses == 4
    np.testing.assert_array_equal(density, original)
    np.testing.assert_array_equal(partial[:400], original[:400])


def test_cache_is_bounded_and_its_weights_are_read_only():
    _ws_cubic_weights.cache_clear()
    r = np.linspace(.01, 3., 71)
    for radius in np.linspace(.1, 2.9, 40):
        _electron_count(r, np.exp(-r), radius)
    info = _ws_cubic_weights.cache_info()
    assert info.currsize == info.maxsize == 16
    weights = _ws_cubic_weights(r.tobytes(), 2.9)
    with pytest.raises(ValueError):
        weights[0] = 0.


def test_strided_inputs_and_signed_cancellation_preserve_spline():
    r = np.linspace(1e-4, np.sqrt(15.), 8192)**2
    density = np.sin(8*r)*np.exp(-r)
    for grid, values in ((r, density), (r[::2], density[::2])):
        expected = 4*np.pi*CubicSpline(grid, values*grid**2).integrate(grid[0], 1.37)
        assert _electron_count(grid, values, 1.37) == pytest.approx(
            expected, rel=1e-13, abs=1e-11)


def test_unresolved_positive_profile_retains_its_negative_spline_integral():
    r = np.linspace(0., 1., 6)
    density = np.exp(-((r-.4)/.03)**2)
    expected = 4*np.pi*CubicSpline(r, density*r**2).integrate(0., .18)
    assert expected < 0.
    assert _electron_count(r, density, .18) == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_radial_grid_is_rejected(bad):
    with pytest.raises(ValueError):
        _electron_count([0., 1., bad], [1., 1., 1.], .7)


@pytest.mark.parametrize("identity", [None, "exact_boundary_linear"])
def test_full_reuse_rejects_an_unrecorded_or_old_quadrature(identity):
    from otter.electronic import full_external as fe

    state = {key: np.ones(2) for key in
             ("r", "r_ws", "mu", "n0", "g_ii", "n_full", "n_ion", "v_full")}
    state.update(converged=True, scf_convergence_steps=3,
                 meta={"ws_charge_quadrature": identity})
    cfg = fe.FullExternalConfig("H", 20., 10., full_result_init=state)
    with pytest.raises(ValueError, match="incompatible or unrecorded WS"):
        fe.solve_full_then_external(cfg)


def test_direct_ks_and_full_external_share_the_cubic_default():
    from otter.electronic import full_external as fe, ks_dft as ks

    direct = ks.KSDTFConfig(Z=1, temperature=0.5, mu=0., r_ws=1.)
    workflow = fe.FullExternalConfig("H", 20., 10.)
    r = np.array([0., 0.1, 0.4, 0.9, 1.3, 2.])
    density = np.full_like(r, 0.2)
    expected = 4*np.pi*0.2/3
    for cfg in (direct, workflow):
        assert _electron_count(r, density, 1.,
            interpolate_boundary=cfg.exact_ws_boundary_quadrature) == pytest.approx(
                expected, abs=2e-15)
