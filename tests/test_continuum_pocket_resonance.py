"""Exact spectral controls for the full-system resonance quadrature."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from otter.electronic import ks_dft
from otter.electronic.continuum import scattering


@pytest.mark.parametrize("width,doublet", [(1e-5, False), (1e-10, False), (1e-5, True)])
def test_peak_area_and_radial_density(monkeypatch, width, doublet):
    r = np.linspace(0.01, 2.0, 241) ** 2
    centers = [0.65003, 0.65009] if doublet else [0.65003]
    widths = [width * (1 + 0.7 * j) for j in range(len(centers))]
    profiles = [np.exp(-r * (j + 1)) for j in range(len(centers))]
    strengths = [0.3, 0.2][: len(centers)]
    background = 0.04 * np.exp(-r)

    def spectrum(*args, **kwargs):
        energy = kwargs.get("energy", args[4] if len(args) > 4 else None)
        density = background.copy()
        phase = 0.4
        for c, w, p, strength in zip(centers, widths, profiles, strengths):
            density += strength * p * w / (np.pi * ((energy - c) ** 2 + w**2))
            phase += np.arctan2(w, c - energy)
        phases = np.zeros(3)
        phases[2] = phase
        return density, phases

    def no_fallback(*args):
        pytest.fail("A resolved peak must retain its original midpoint mesh")

    monkeypatch.setattr(scattering, "_matching_energy_breaks", no_fallback)
    # The exact spectrum replaces the wave solver. This pocket only enables
    # the production selector; it is not the physical origin of the fixture.
    monkeypatch.setattr(scattering, "_scattering_density_and_phase", spectrum)
    density, meta = scattering.continuum_density_scattering_adaptive(
        v_eff=np.where(r < 0.8, -50.0, 0.0),
        r=r,
        mu=0.7,
        temperature=0.035,
        e_min=0.1,
        e_max=1.2,
        l_max=2,
        l_cap_strategy="none",
        n_e_base=100,
        e_tol=0.002,
        e_max_depth=10,
        e_min_width=0.01,
        near_zero_log_grid=False,
        apply_occ=False,
        resonance_search=True,
        resonance_radius=2.0,
    )
    exact = background * 1.1
    for c, w, p, strength in zip(centers, widths, profiles, strengths):
        area = (np.arctan((1.2 - c) / w) - np.arctan((0.1 - c) / w)) / np.pi
        exact = exact + strength * p * area
    assert meta["local_resonance"]["roots"]
    assert np.max(abs(density - exact) / exact) < 1e-7

    energies = np.array(meta["quadrature_energies"])
    occupied = ks_dft._occupied_simpson_weights(
        energies,
        meta["quadrature_panels"],
        0.7,
        0.035,
        gauss_panels=meta["quadrature_gauss_panels"],
    ) @ np.array([spectrum(energy=e)[0] for e in energies])
    exact_occ = background * quad(lambda e: expit((0.7 - e) / 0.035), 0.1, 1.2)[0]
    for c, w, p, strength in zip(centers, widths, profiles, strengths):
        left, right = np.arctan((np.array([0.1, 1.2]) - c) / w)
        area = quad(
            lambda t: expit((0.7 - c - w * np.tan(t)) / 0.035) / np.pi,
            left,
            right,
            epsabs=1e-11,
        )[0]
        exact_occ = exact_occ + strength * p * area
    assert np.max(abs(occupied - exact_occ) / exact_occ) < 1e-7


@pytest.mark.parametrize("has_peak", [True, False])
def test_sparse_pocket_reuses_only_available_samples(monkeypatch, has_peak):
    r = np.linspace(.01, 3., 241)**2
    center, width = .36, .03
    profile = np.exp(-r)
    lo, hi = 1e-6, 7.

    def spectrum(*args, **kwargs):
        e = kwargs.get("energy", args[4] if len(args) > 4 else None)
        phases = np.zeros(3)
        density = profile
        if has_peak:
            phases[2] = np.arctan2(width, center - e)
            density = profile * (1 + width / (np.pi * ((e-center)**2 + width**2)))
        return density, phases

    monkeypatch.setattr(scattering, "_scattering_density_and_phase", spectrum)
    density, meta = scattering.continuum_density_scattering_adaptive(
        v_eff=np.where(r < 2.2, -50., 0.), r=r, mu=0., temperature=.04,
        e_min=lo, e_max=hi, l_max=2, l_cap_strategy="none", n_e_base=3,
        e_base_grid="sqrt", e_tol=.002, near_zero_log_grid=False,
        apply_occ=False, resonance_search=True, resonance_theta_l_min=2,
    )
    search = meta["local_resonance"]
    channel, = search["channels"]
    if has_peak:
        assert channel["status"] == "searched" and channel["nodes_below_barrier"] > 1
        root, = search["roots"]
        assert root["l"] == 2 and abs(root["energy"]-center) < width
        area = np.diff(np.arctan((np.array([lo, hi])-center)/width))[0]/np.pi
        np.testing.assert_allclose(density, profile*(hi-lo+area), rtol=1e-7)
    else:
        assert channel["status"] == "insufficient_sampling"
        assert channel["confirmed_peaks"] is None
        assert not search["roots"] and search["added_probe_solves"] == 0


def test_flat_channel_does_not_request_resonance_solves(monkeypatch):
    r = np.linspace(0.01, 2.0, 241) ** 2

    def spectrum(*args, **kwargs):
        return np.exp(-r), np.zeros(3)

    monkeypatch.setattr(scattering, "_scattering_density_and_phase", spectrum)
    _, meta = scattering.continuum_density_scattering_adaptive(
        v_eff=np.where(r < 0.8, -50.0, 0.0),
        r=r,
        mu=0.0,
        temperature=1.0,
        e_min=0.1,
        e_max=1.2,
        l_max=2,
        l_cap_strategy="none",
        n_e_base=100,
        near_zero_log_grid=False,
        apply_occ=False,
        resonance_search=True,
    )
    local = meta["local_resonance"]
    assert local["roots"] == []
    assert local["added_probe_solves"] == local["local_solves"] == 0


def test_unresolved_nonintegrable_peak_is_rejected(monkeypatch):
    r = np.linspace(0.01, 2.0, 241) ** 2
    center, width = 0.65003, 1e-5

    def spectrum(*args, **kwargs):
        energy = kwargs.get("energy", args[4] if len(args) > 4 else None)
        phases = np.zeros(3)
        phases[2] = 0.4 + np.arctan2(width, center - energy)
        # Deliberately nonintegrable: the interface must reject the unresolved
        # area instead of silently accepting its subdivision limit.
        density = np.exp(-r) / max(abs(energy - center), 1e-100)
        return density, phases

    monkeypatch.setattr(scattering, "_scattering_density_and_phase", spectrum)
    with pytest.raises(RuntimeError, match="Resonance quadrature did not converge"):
        scattering.continuum_density_scattering_adaptive(
            v_eff=np.where(r < 0.8, -50.0, 0.0),
            r=r,
            mu=0.7,
            temperature=0.035,
            e_min=0.1,
            e_max=1.2,
            l_max=2,
            l_cap_strategy="none",
            n_e_base=100,
            e_tol=0.002,
            e_max_depth=10,
            e_min_width=0.01,
            near_zero_log_grid=False,
            apply_occ=False,
            resonance_search=True,
        )


@pytest.mark.parametrize(
    "mode, enabled, expected",
    [
        ("simpson", True, "pocket"),
        ("simpson", False, "off"),
        ("phase-root", True, "phase-root"),
        ("theta-scout", False, "phase-root"),
        ("bisection", True, "off"),
    ],
)
def test_public_full_and_external_method_selection(mode, enabled, expected):
    from otter.electronic import full_external as fe
    from otter.electronic.ks_dft import _split_continuum_params_for_full_ext

    cfg = fe.FullExternalConfig("C", 1.0, 1.0, cont_resonance_search=enabled)
    options = dict(
        l_max=3,
        r_ws=2.0,
        rmax=30.0,
        adaptive_mode=mode,
        b3_stage_mode="in_scf",
        e_max_mode="fixed",
    )
    base = fe._build_continuum_params(cfg, **options)
    full, internal_ext = _split_continuum_params_for_full_ext(base)
    assert fe._full_resonance_method(full) == expected
    standalone_ext = fe._build_continuum_params(cfg, **options, for_external=True)
    for ext in (internal_ext, standalone_ext):
        assert ext["adaptive_mode"] == "simpson" and not ext["resonance_search"]
        assert np.isinf(ext["delta_tol"]) and ext["resonance_tol"] is None


def test_sharp_structure_inside_peak_wing(monkeypatch):
    """A narrow, smooth step needs more than 18 subdivisions in one wing."""
    r = np.linspace(0.01, 2.0, 241) ** 2
    center, width = 0.65003, 1e-5
    step = center + width * (256 + 256 / 3)
    profile = np.exp(-r)

    def spectrum(*args, **kwargs):
        energy = kwargs["energy"] if "energy" in kwargs else args[4]
        phases = np.zeros(3)
        phases[2] = 0.4 + np.arctan2(width, center - energy)
        peak = width / (np.pi * ((energy - center) ** 2 + width**2))
        return profile * (0.1 + peak + expit((energy - step) / 2e-11)), phases

    monkeypatch.setattr(scattering, "_scattering_density_and_phase", spectrum)
    options = dict(
        r=r,
        v_eff=np.where(r < 0.8, -50.0, 0.0),
        mu=0.7,
        temperature=0.035,
        e_min=0.1,
        e_max=1.2,
        l_max=2,
        l_cap_strategy="none",
        n_e_base=100,
        e_tol=0.002,
        e_min_width=0.01,
        near_zero_log_grid=False,
        apply_occ=False,
        resonance_search=True,
    )
    with pytest.raises(scattering.ResonanceQuadratureError):
        scattering.continuum_density_scattering_adaptive(**options, e_max_depth=10)
    density, meta = scattering.continuum_density_scattering_adaptive(
        **options, e_max_depth=32
    )
    assert len(meta["local_resonance"]["roots"]) == 1
    area = (
        np.arctan((1.2 - center) / width) - np.arctan((0.1 - center) / width)
    ) / np.pi
    np.testing.assert_allclose(
        density, profile * (0.11 + area + 1.2 - step), rtol=2e-7, atol=0
    )


def test_peak_wing_crosses_a_discrete_matching_window_boundary(monkeypatch):
    """A moving kr cutoff changes the fitted spectrum by a finite step."""
    from otter.electronic.continuum import _resonance_scout

    center, width = 0.65003, 1e-5
    step = center + width * (256 + 256 / 3)
    r = np.linspace(0.01, 2.0, 241)**2
    i = 194
    kr_min = np.sqrt(2 * step) * r[i]
    profile = np.exp(-r)

    def spectrum(*args, **kwargs):
        energy = kwargs["energy"] if "energy" in kwargs else args[4]
        start = np.searchsorted(r, kr_min / np.sqrt(2 * energy))
        peak = width / (np.pi * ((energy - center)**2 + width**2))
        return profile * (0.1 + peak + (start <= i)), np.zeros(3)

    def locate(*args, **kwargs):
        roots = [dict(l=2, energy=center, width_est=width)]
        return roots, dict(channels=[], additional_phase_requests=0)

    monkeypatch.setattr(scattering, "_scattering_density_and_phase", spectrum)
    monkeypatch.setattr(_resonance_scout, "locate", locate)
    options = dict(
        r=r, v_eff=np.zeros_like(r), mu=0.7, temperature=0.035,
        e_min=0.1, e_max=1.2, l_max=2, l_cap_strategy="none",
        n_e_base=100, e_tol=0.002, e_min_width=0.01, e_max_depth=10,
        near_zero_log_grid=False, apply_occ=False, resonance_search=True,
        match_slice=(180, 220), match_kr_min=kr_min,
    )
    with monkeypatch.context() as ordinary:
        ordinary.setattr(scattering, "_matching_energy_breaks", lambda *a: np.empty(0))
        with pytest.raises(scattering.ResonanceQuadratureError):
            scattering.continuum_density_scattering_adaptive(**options)
    density, meta = scattering.continuum_density_scattering_adaptive(**options)
    area = np.diff(np.arctan((np.array([0.1, 1.2]) - center) / width))[0] / np.pi
    exact = profile * (0.11 + area + 1.2 - step)
    np.testing.assert_allclose(density, exact, rtol=2e-7, atol=0)
    edges = np.asarray(meta["quadrature_gauss_panels"])
    assert np.min(np.abs(edges - step)) <= 2 * np.spacing(step)


def test_peak_window_retains_preexisting_threshold_subdivisions(monkeypatch):
    from otter.electronic.continuum import _resonance_scout

    radius = np.linspace(0.01, 2.0, 41)
    profile = np.exp(-radius)
    center, width = 0.09, 0.008

    def spectral_weight(energy):
        peak = width / (np.pi * ((energy - center) ** 2 + width**2))
        return np.sqrt(energy) * (1 + peak)

    def spectrum(*args, **kwargs):
        return profile * spectral_weight(args[4]), np.zeros(3)

    def locate(*args):
        roots = [dict(l=2, energy=center, width_est=width)]
        return roots, dict(channels=[], additional_phase_requests=0)

    monkeypatch.setattr(scattering, "_scattering_density_and_phase", spectrum)
    monkeypatch.setattr(_resonance_scout, "locate", locate)
    options = dict(
        v_eff=np.zeros_like(radius),
        r=radius,
        mu=0.0,
        temperature=1.0,
        e_min=1e-10,
        e_max=7.0,
        l_max=2,
        l_cap_strategy="none",
        n_e_base=100,
        e_base_grid="sqrt",
        near_zero_log_points_per_decade=8,
        near_zero_log_max_nodes=80,
        e_tol=2e-4,
        e_min_width=1e-10,
        apply_occ=False,
    )
    _, background = scattering.continuum_density_scattering_adaptive(**options)
    _, peak_rule = scattering.continuum_density_scattering_adaptive(
        **options, resonance_search=True
    )
    threshold_edges = {
        e for panel in background["quadrature_panels"] for e in panel if e <= 1e-6
    }
    panels = peak_rule["quadrature_gauss_panels"]
    assert len(threshold_edges) > 2
    assert threshold_edges <= {e for panel in panels for e in panel}

    # Compare the replacement window's true area, using k to resolve its
    # square-root threshold independently of the production energy rule.
    gx, gw = np.polynomial.legendre.leggauss(8)
    area = 0.0
    for lo, hi in panels:
        e = (lo + hi) / 2 + (hi - lo) * gx / 2
        area += (hi - lo) / 2 * (gw @ spectral_weight(e))
    lo, hi = panels[0][0], panels[-1][1]
    exact = quad(
        lambda k: spectral_weight(k**2 / 2) * k,
        np.sqrt(2 * lo), np.sqrt(2 * hi), points=[np.sqrt(2 * center)],
    )[0]
    assert area == pytest.approx(exact, rel=1e-7)
