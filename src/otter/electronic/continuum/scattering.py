"""
otter/electronic/continuum/scattering.py

Purpose
-------
Prototype quantum continuum model using the A3 energy-integral form.

Methods
-------
- Integrate continuum density over energy.
- Sum partial waves using free-electron spherical Bessel functions
  as a baseline (V_eff = 0).
- Adaptive energy integration to resolve sharp resonances (optional).

Equations
---------
  n_c(r) = ∫_0^∞ dε g(ε) Σ_l [ 2(2l+1)/(4π) ] | y_{k,l}(r) / r |^2
  ε = k^2 / 2
  y_{k,l}(r) = sqrt(2k/π) r j_l(k r)  (energy normalization for dE)

References
----------
- :cite:`StarrettSaumon2014`, Eq. (A3). The free-wave baseline, adaptive
  quadrature, and resonance diagnostics are Otter implementation choices.
"""
from typing import Dict, Tuple, Any
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import math
import time
import warnings
import numpy as np
import multiprocessing as mp
from numba import njit
from scipy.optimize import brentq, minimize_scalar
from scipy.special import spherical_jn, spherical_yn, loggamma

try:
    from scipy.special import coulombf, coulombg

    _HAVE_COULOMB = True
    _COULOMB_BACKEND = "scipy"
except Exception:
    coulombf = None
    coulombg = None
    _HAVE_COULOMB = False
    _COULOMB_BACKEND = "none"

# The production basis is deliberately deterministic across SciPy builds:
# use the analytic large-r Coulomb phase below even when one installation
# happens to expose exact ``coulombf/g`` functions.  Exact special functions
# can be compared in diagnostics, but an undeclared optional package must not
# silently change a continuum density.
_HAVE_COULOMB_ASYM = True

from .interface import ContinuumModel
from .origin import prepare_origin, origin_seeds, validate_origin_points


_FREE_BASIS_CACHE = ContextVar("otter_free_basis_cache", default=None)
_LOCAL_GAUSS_RULES = tuple(np.polynomial.legendre.leggauss(n) for n in (4, 8))


class _CompletedEnergyResult(tuple):
    """Mark a completed (density, phases) pair without changing its tuple shape."""

    free_completion = True


def _validate_completion_cache(
    cache, free_completion, origin_points=0, nuclear_charge=None
):
    """Reject cached densities with incompatible completion or origin settings."""
    if cache is not None and any(
        getattr(value, "free_completion", False) != free_completion
        for value in cache.values()
    ):
        raise ValueError(
            "energy_cache has a different free_completion setting; use a new cache."
        )

    if cache is not None and any(
        getattr(value, "origin_points", 0) != origin_points
        or getattr(value, "nuclear_charge", None) != nuclear_charge
        for value in cache.values()
    ):
        raise ValueError("energy_cache has different origin controls; use a new cache.")


def _energy_result(
    density, phases, free_completion, origin_points=0, nuclear_charge=None
):
    pair = (density, phases)
    if not free_completion and not origin_points and nuclear_charge is None:
        return pair
    value = _CompletedEnergyResult(pair)
    value.free_completion = free_completion
    value.origin_points = origin_points
    value.nuclear_charge = nuclear_charge
    return value


class _FreeBasisCache:
    """Byte-bounded LRU for potential-independent j_l(kr), y_l(kr) tables.

    Bessel payload uses at most 64 MiB by default; analytic remainder payload
    has a separate budget of at most 32 MiB. Both include exact argument bytes.
    Exact arguments, including l_max, are required: Miller normalization can
    depend on the recurrence length. Never slice a larger-l table to answer a
    smaller-l request. No interacting wave, phase or matching decision is cached.
    """

    def __init__(self, max_bytes=64 * 1024**2):
        self.max_bytes = max_bytes
        self.nbytes = 0
        self.entries = OrderedDict()
        self.remainders = OrderedDict()
        self.remainder_nbytes = 0
        self.remainder_max_bytes = min(max_bytes, 32 * 1024**2)

    def remainder(self, r, energy, l_cap):
        """Cache the analytic free remainder; never retain interacting density.

        Keep a separate 32-MiB payload budget so large Bessel tables cannot
        evict every small remainder during an SCF energy sweep. Exact grid,
        energy and angular cutoff are required. The AA scope owns both LRUs.
        """
        radius = np.asarray(r)
        key = (float(energy), type(energy), int(l_cap), radius.dtype.str,
               radius.shape, radius.tobytes())
        entry = self.remainders.pop(key, None)
        if entry is not None:
            self.remainders[key] = entry
            return entry[0]
        value = _free_channel_remainder_uncached(r, energy, l_cap)
        size = len(key[-1]) + value.nbytes
        if size <= self.remainder_max_bytes:
            while self.remainder_nbytes + size > self.remainder_max_bytes:
                _, (_, removed_size) = self.remainders.popitem(last=False)
                self.remainder_nbytes -= removed_size
            value.flags.writeable = False
            self.remainders[key] = (value, size)
            self.remainder_nbytes += size
        return value

    def tables(self, z, l_max):
        key = (int(l_max), np.asarray(z, dtype=np.float64).tobytes())
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.entries[key] = entry
            return entry[0]
        tables = _free_bessel_tables_numba(z, l_max)
        size = len(key[1]) + sum(a.nbytes for a in tables)
        if size <= self.max_bytes:
            while self.nbytes + size > self.max_bytes:
                _, (_, removed_size) = self.entries.popitem(last=False)
                self.nbytes -= removed_size
            for a in tables:
                a.flags.writeable = False
            self.entries[key] = (tables, size)
            self.nbytes += size
        return tables


@contextmanager
def _free_basis_cache_scope():
    """Own one cache per AA call; nested refinements share it, then release it.

    Only potential-independent free functions are memoized: A3 reference
    matching (Starrett--Saumon 2014, Appendix A) and analytic angular
    completion (DLMF 10.60.12). This changes no physical approximation.
    """
    token = None
    if _FREE_BASIS_CACHE.get() is None:
        token = _FREE_BASIS_CACHE.set(_FreeBasisCache())
    try:
        yield
    finally:
        if token is not None:
            _FREE_BASIS_CACHE.reset(token)


def _free_bessel_tables(z, l_max):
    cache = _FREE_BASIS_CACHE.get()
    return (_free_bessel_tables_numba(z, l_max) if cache is None
            else cache.tables(z, l_max))


def _trapz(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Numpy-version-safe trapezoidal integration helper.
    """
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x, axis=axis)
    return np.trapz(y, x, axis=axis)


def _init_scatter_perf_accum() -> dict[str, float]:
    """Allocate one accumulator for fine-grained continuum timings."""
    return {
        "plan_s": 0.0,
        "propagate_s": 0.0,
        "match_s": 0.0,
        "accumulate_s": 0.0,
        "eval_total_s": 0.0,
    }


def _scatter_perf_meta(perf_accum: dict[str, float] | None, wall_s: float) -> dict[str, float]:
    """Convert raw scattering accumulators into exported metadata fields."""
    if perf_accum is None:
        return {}
    eval_total = float(perf_accum.get("eval_total_s", 0.0))
    return {
        "perf_plan_s": float(perf_accum.get("plan_s", 0.0)),
        "perf_propagate_s": float(perf_accum.get("propagate_s", 0.0)),
        "perf_match_s": float(perf_accum.get("match_s", 0.0)),
        "perf_accumulate_s": float(perf_accum.get("accumulate_s", 0.0)),
        "perf_eval_total_s": float(eval_total),
        "perf_control_s": float(max(float(wall_s) - eval_total, 0.0)),
        "perf_wall_s": float(wall_s),
    }


def scattering_default_params() -> Dict[str, Any]:
    """
    Return baseline parameters for the scattering continuum model.

    Notes
    -----
    This helper is intended for tests/benchmarks. Callers should still
    supply problem-specific values for l_max, e_min/e_max, and energy grids.
    """
    return {
        "l_pad": 2,
        "match_fraction": 0.2,
        "match_kr_min": 4.0,
        "match_v_tol": 1e-4,
        "match_min_points": 12,
        "match_asymptotic": "auto",
        "match_coulomb_tol": 0.1,
        "match_allow_shift": True,
        "match_fallback": "free",
        "prop_rescale_limit": 1e6,
        "energy_mode": "adaptive",
        "e_tol": 1e-3,
        "e_max_depth": 10,
        "e_min_width": 1e-4,
        "n_e_base": 8,
        "e_base_grid": "linear",
        # Low-energy threshold guard.  A sqrt(E) base mesh can leave a wide
        # first panel even when e_min is small; logarithmic anchors make that
        # panel observable to the ordinary adaptive quadrature.  This is not
        # an l=0 "resonance" classifier.
        "near_zero_log_grid": True,
        "near_zero_log_points_per_decade": 4,
        "near_zero_log_max_nodes": 24,
        "near_zero_log_max_energy": 1.0e-2,
        "adaptive_parallel_mode": "batch",
        "adaptive_shards": None,
        "delta_tol": np.pi / 2.0,
        "delta_mode": "max",
        # Experimental Wilson-inspired narrow-resonance scout.  It remains
        # off unless adaptive_mode="phase-root" (or "theta-scout") is selected
        # explicitly.  This is not Wilson et al.'s exact relativistic Theta.
        "resonance_theta_l_min": 1,
        "resonance_theta_probe_count": 1,
        # A finite phase-root scout cannot guarantee an arbitrarily narrow
        # even pair of roots.  Dyadic levels nevertheless make its achieved
        # energy resolution explicit and reproducible at bounded cost.
        "resonance_theta_scan_depth": 3,
        "resonance_theta_scout_max_extra_nodes": 128,
        "resonance_theta_root_tol": None,
        "resonance_theta_sharpness_min": 2.0,
        "resonance_theta_max_roots": None,
        "resonance_theta_refine_depth": None,
        "tail_match": False,
        "tail_auto_fallback": "fraction",
        "tail_fit_points": 16,
        "tail_blend_points": 0,
    }


def fermi_dirac(energy: np.ndarray, mu: float, temperature: float) -> np.ndarray:
    """
    Fermi-Dirac occupation for continuum energies.
    """
    T = max(float(temperature), 1e-12)
    beta = 1.0 / T
    x = (energy - mu) * beta
    x = np.clip(x, -60, 60)
    return 1.0 / (1.0 + np.exp(x))


def unwrap_scattering_phases(phases: np.ndarray, axis: int = 0) -> np.ndarray:
    """Return a continuous scattering-phase branch along ``axis``.

    A partial-wave S matrix depends on ``exp(2j*delta_l)``, so ``delta_l`` is
    defined modulo pi rather than modulo 2*pi.  Unwrapping ``2*delta_l`` and
    dividing by two avoids spurious pi-sized jumps in phase derivatives and
    density-of-states diagnostics.
    """
    phase_arr = np.asarray(phases, dtype=float)
    return 0.5 * np.unwrap(2.0 * phase_arr, axis=int(axis))


class ResonanceQuadratureError(RuntimeError):
    """A confirmed peak window reached its refinement limit without converging."""


def phase_root_resonance_scout(phases: np.ndarray) -> np.ndarray:
    """Return a Wilson-inspired phase-root scout for narrow resonances.

    In the asymptotic matching convention used here, an unnormalised regular
    solution is fitted as

    ``u = c_F F_l + c_G G_l``.  The propagated regular solution has an
    arbitrary overall sign, so both coefficients can change sign and the
    reported phase can change by pi without changing the scattering state.
    A scout based on ``cos(delta_l)`` is therefore not sign invariant and can
    manufacture a root at that harmless branch change.

    We instead use ``T_l = sin(2 delta_l)``.  It is invariant under
    ``delta_l -> delta_l + pi`` and crosses zero at a purely irregular
    exterior solution.  The caller additionally requires
    ``cos(2 delta_l) < 0`` at the root, which selects the resonance crossing
    ``delta_l = pi/2 (mod pi)`` and rejects ordinary zero-phase crossings.
    For ``l > 0`` a narrow shape resonance produces a sharp zero of this
    function and a simultaneous maximum of the energy-normalised interior
    charge.

    This criterion is *inspired by*, but is not identical to, the smooth
    relativistic ``Theta(epsilon)`` construction used to catch sub-grid
    continuum resonances in Sec. 6 of Wilson et al., *JQSRT* **99**, 658-679
    (2006).  Wilson's expression combines both Dirac components and additional
    Wronskians.  Here we only use the non-relativistic regular/irregular fit
    already available in this code.

    Notes
    -----
    This function is deliberately *not* a generic resonance classifier.  An
    ``l=0`` threshold crossing and a broad ``delta=pi/2`` crossing also give a
    zero.  Production scouting therefore defaults to ``l >= 1`` and estimates
    the local slope before carving out a refinement window.

    The adaptive scout only locates roots bracketed by its base/probe nodes.
    A non-Breit-Wigner feature whose phase rises and falls so that an even
    number of roots lies wholly between two scout nodes can still be missed.
    Increasing ``resonance_theta_scan_depth`` reduces, but cannot eliminate,
    that limitation.  The adaptive integrator reports the smallest and
    largest achieved scout spacing and whether its node budget was exhausted;
    a Green-function contour treatment would be the more complete solution
    for arbitrary ultra-narrow spectra.
    """
    return np.sin(2.0 * np.asarray(phases, dtype=float))


def free_electron_y(r: np.ndarray, k: float, l: int) -> np.ndarray:
    """
    Free-electron radial function y_{k,l}(r) with energy normalization.

    Notes
    -----
    The continuum density uses an energy integral
    (:cite:t:`StarrettSaumon2014`, p. 40, Eq. A3). In atomic units,
    ``dE = k dk``, so the momentum-normalized reduced free wave
    ``sqrt(2/pi) k r j_l(kr)`` is divided by ``sqrt(k)`` for energy
    normalization. See :cite:t:`StarrettEtAl2019`, p. 52, Eq. 23.
    """
    if k <= 0.0:
        return np.zeros_like(r)
    return np.sqrt(2.0 * k / np.pi) * r * spherical_jn(l, k * r)


def continuum_density_free(r: np.ndarray,
                           mu: float,
                           temperature: float,
                           e_grid: np.ndarray,
                           l_max: int) -> np.ndarray:
    """
    Compute continuum density with free-electron wavefunctions.

    Notes
    -----
    This is a V_eff = 0 reference implementation for A3.
    """
    r = np.asarray(r)
    e_grid = np.asarray(e_grid)
    k_grid = np.sqrt(2.0 * e_grid)
    occ = fermi_dirac(e_grid, mu, temperature)

    n_e_r = np.zeros((e_grid.size, r.size), dtype=float)
    for i, (e, k) in enumerate(zip(e_grid, k_grid)):
        if k <= 0:
            continue
        sum_l = np.zeros_like(r, dtype=float)
        for l in range(l_max + 1):
            y = free_electron_y(r, k, l)
            factor = (2.0 * (2 * l + 1)) / (4.0 * np.pi)
            sum_l += factor * (np.abs(y / r) ** 2)
        n_e_r[i] = occ[i] * sum_l

    n_r = _trapz(n_e_r, e_grid, axis=0)
    return n_r


def continuum_density_scattering_basis(v_eff: np.ndarray,
                                       r: np.ndarray,
                                       e_grid: np.ndarray,
                                       l_max: int,
                                       grid_kind: str = "sqrt",
                                       grid_step: float | None = None,
                                       l_pad: int = 2,
                                       match_fraction: float = 0.2,
                                       match_slice: tuple[int, int] | None = None,
                                       match_r_cut: float | None = None,
                                       match_fraction_mode: str = "r",
                                       match_width: float | None = None,
                                       match_kr_min: float | None = 4.0,
                                       match_v_tol: float | None = 1e-4,
                                       match_min_points: int = 12,
                                       match_asymptotic: str = "auto",
                                       match_coulomb_tol: float = 0.1,
                                       match_allow_shift: bool = True,
                                       match_fallback: str = "free",
                                       prop_rescale_limit: float | None = 1e6,
                                       l_cap_strategy: str = "match",
                                       energy_cache: dict[float, tuple[np.ndarray, np.ndarray]] | None = None,
                                       n_jobs: int | None = None,
                                       return_meta: bool = False,
                                       l_max_soft: int | None = None,
                                       partial_wave_tol: float = 1e-7,
                                       free_completion: bool = False,
                                       origin_points: int = 0,
                                       nuclear_charge: float | None = None
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """
    Continuum scattering density basis (no Fermi-Dirac occupancy applied).

    This precomputes the energy-resolved density kernel B(E,r) so that
    n_cont(r) = ∫ dE B(E,r) f_FD(E; μ,T). It is used to accelerate inner-μ
    searches by reusing scattering states for many μ values.

    Inputs
    ------
    v_eff, r : ndarray
        Effective potential and radial grid.
    e_grid : ndarray
        Energy grid (Ha) for continuum integration.
    l_max : int
        Maximum angular momentum for partial-wave sum.
    grid_kind, grid_step : str, float
        Grid type and step (sqrt only).
    matching params
        Control asymptotic matching and phase-shift extraction.
    free_completion : bool, optional
        Add the analytic omitted free angular density after native angular
        acceptance. Defaults to False. This leaves propagation and matching
        unchanged and does not supply omitted interacting channels.
    origin_points : {0, 16}, optional
        Use the default first-order regular start or the 16-point series.
    nuclear_charge : float or None, optional
        Nonnegative Z in a -Z/r core. Use zero for a finite potential.
        The default start estimates Z from the first two samples if omitted.
        The 16-point series requires an explicit value.

    Returns
    -------
    ndarray
        Basis array with shape (n_e, n_r); integrate over E with FD weights.

    Notes
    -----
    A caller energy cache belongs to one potential, grid, completion setting
    and origin specification. Changing completion or origin settings while
    reusing entries raises ValueError.
    """
    free_completion = _validate_free_completion(free_completion)
    origin_points = validate_origin_points(origin_points)
    _validate_completion_cache(
        energy_cache, free_completion, origin_points, nuclear_charge
    )
    r = np.asarray(r)
    v_eff = np.asarray(v_eff)
    e_grid = np.asarray(e_grid)
    if grid_kind != "sqrt":
        raise ValueError("continuum_density_scattering_basis supports only grid_kind='sqrt'.")
    if grid_step is None:
        grid_step = float(np.sqrt(r[1]) - np.sqrt(r[0]))

    t_wall = time.perf_counter() if bool(return_meta) else 0.0
    perf_accum = _init_scatter_perf_accum() if bool(return_meta) else None
    cache_hits = 0
    n_eval_new = 0

    # Allocate basis: rows are energies, columns are radii.
    n_e_r = np.zeros((e_grid.size, r.size), dtype=float)
    cache = energy_cache if energy_cache is not None else {}
    numerov_geom = _prepare_numerov_geometry(r, v_eff, origin_points, nuclear_charge)
    r_eval = np.asarray(numerov_geom["r"], dtype=float)
    v_eval = np.asarray(numerov_geom["v_eff"], dtype=float)
    # Parallel branch: distribute energies across processes.
    if n_jobs is not None and int(n_jobs) > 1:
        if cache:
            warnings.warn("energy_cache ignored when n_jobs>1 for continuum scattering.")
        ctx = mp.get_context("fork")
        with ctx.Pool(
            processes=int(n_jobs),
            initializer=_init_scatter_worker,
            initargs=(
                v_eval,
                r_eval,
                0.0,
                0.0,
                l_max,
                grid_kind,
                grid_step,
                l_pad,
                match_fraction,
                match_slice,
                match_r_cut,
                match_fraction_mode,
                match_width,
                match_kr_min,
                match_v_tol,
                match_min_points,
                match_asymptotic,
                match_coulomb_tol,
                match_allow_shift,
                match_fallback,
                prop_rescale_limit,
                False,
                l_cap_strategy,
                None,
                partial_wave_tol,
                l_max_soft,
                free_completion,
                origin_points,
                nuclear_charge,
            ),
        ) as pool:
            results = pool.map(_scatter_worker, [float(e) for e in e_grid])
        # Collect per-energy densities.
        for i, (e_val, n_e, delta_vec) in enumerate(results):
            n_e_r[i] = n_e
            cache[e_val] = _energy_result(
                n_e, delta_vec, free_completion, origin_points, nuclear_charge)
        n_eval_new = int(e_grid.size)
    else:
        # Serial branch with optional cache reuse.
        for i, e in enumerate(e_grid):
            e_val = float(e)
            if e_val in cache:
                cached = cache[e_val]
                n_e_r[i] = cached[0] if isinstance(cached, tuple) else cached
                cache_hits += 1
                continue
            n_e, delta_vec = _scattering_density_and_phase(
                v_eval,
                r_eval,
                0.0,
                0.0,
                e_val,
                l_max,
                grid_kind,
                grid_step,
                l_pad,
                match_fraction,
                match_slice,
                match_r_cut,
                match_fraction_mode,
                match_width,
                match_kr_min,
                match_v_tol,
                match_min_points,
                match_asymptotic,
                match_coulomb_tol,
                match_allow_shift,
                match_fallback,
                prop_rescale_limit,
                apply_occ=False,
                l_cap_strategy=l_cap_strategy,
                numerov_geom=numerov_geom,
                perf_accum=perf_accum,
                l_max_soft=l_max_soft,
                partial_wave_tol=partial_wave_tol,
                free_completion=free_completion,
                origin_points=origin_points, nuclear_charge=nuclear_charge,
            )
            cache[e_val] = _energy_result(
                n_e, delta_vec, free_completion, origin_points, nuclear_charge)
            n_e_r[i] = n_e
            n_eval_new += 1

    if not bool(return_meta):
        return n_e_r

    wall_s = time.perf_counter() - t_wall
    meta = {
        "n_eval": int(n_eval_new),
        "n_cache_hits": int(cache_hits),
        "n_cache_total": int(len(cache)),
        "n_e_basis": int(e_grid.size),
        "free_completion": free_completion,
        "origin_points": origin_points,
        "nuclear_charge": nuclear_charge,
        "adaptive_mode": "linear",
    }
    meta.update(_scatter_perf_meta(perf_accum, wall_s))
    return n_e_r, meta


@njit(cache=True)
def _infer_origin_charge(r, v):
    """Extrapolate -r V to zero, cancelling the constant part of V."""
    q0, q1 = -r[0]*v[0], -r[1]*v[1]
    # Avoid extrapolating roundoff for a pure Coulomb field.
    if abs(q0 - q1) <= np.finfo(np.float64).eps * max(abs(q0), abs(q1)):
        return max(0., .5*(q0 + q1))
    return max(0., q0 + (q0 - q1)*r[0]/(r[1] - r[0]))


@njit(cache=True)
def _seed_regular_wave(psi, r, ell, charge):
    """Start at the same regular row as the bound Numerov stencil.

    Expanding the regular solution of Starrett and Saumon (2014), p. 40,
    Eq. (A4), gives d log(P/r^(ell+1))/dr = -Z/(ell+1) at zero. Use this slope
    through row three, avoiding two poorly resolved steps near x = 0.
    The exponential reproduces the linear term in r. Here psi = P/r^0.25.
    """
    start = min(3, r.size - 1)
    for i in range(start + 1):
        psi[i] = max(1e-300, r[i]**(ell + .75) * math.exp(-charge*r[i]/(ell + 1)))
    return start


@njit(cache=True, fastmath=True)
def _numerov_propagate_sqrt_numba(r: np.ndarray,
                                  v_eff: np.ndarray,
                                  energy: float,
                                  l: int,
                                  dxi: float,
                                  rescale_limit: float = 1e6) -> np.ndarray:
    return _numerov_propagate_sqrt_wbase_numba(
        r, np.sqrt(np.sqrt(r)), 1.0/r, 8.0*r*(energy - v_eff),
        l, dxi, rescale_limit, _infer_origin_charge(r, v_eff),
    )


def _numerov_propagate_sqrt(r: np.ndarray,
                            v_eff: np.ndarray,
                            energy: float,
                            l: int,
                            dxi: float,
                            rescale_limit: float = 1e6) -> np.ndarray:
    r = np.asarray(r)
    if r.size > 0 and r[0] <= 0.0:
        r = r.copy()
        r[0] = 1e-14
    v_eff = np.asarray(v_eff)
    return _numerov_propagate_sqrt_numba(
        r, v_eff, float(energy), int(l), float(dxi), float(rescale_limit)
    )


@njit(cache=True, inline="always")
def _numerov_two_sum(a, b):
    """Error-free sum; Ogita, Rump and Oishi (2005), Algorithm 3.1."""
    value = a+b
    part = value-a
    return value, (a-(value-part))+(b-part)


@njit(cache=True, inline="always")
def _numerov_two_product(a, b):
    """Dekker product split; Ogita et al. (2005), Algorithms 3.2--3.3."""
    splitter = 134217729.0  # 2**27+1 for a 53-bit significand.
    ac, bc = splitter*a, splitter*b
    ah, bh = ac-(ac-a), bc-(bc-b)
    al, bl = a-ah, b-bh
    value = a*b
    return value, al*bl-(((value-ah*bh)-al*bh)-ah*bl)


@njit(cache=True, inline="always")
def _numerov_sqrt_coefficient(radius, potential, energy, centrifugal, h, h_low):
    """Retain the low part of hW, including the E-V subtraction.

    An energy increment much smaller than |V| must survive coefficient
    construction near a narrow resonance. Error-free sums and products
    follow Ogita et al. (2005), doi:10.1137/030601818; the division residual
    supplies the low part of centrifugal/r.
    """
    difference, difference_low = _numerov_two_sum(energy, -potential)
    high, low = _numerov_two_product(8*radius, difference)
    low += 8*radius*difference_low
    quotient = centrifugal/radius
    product, product_low = _numerov_two_product(quotient, radius)
    quotient_low = ((centrifugal-product)-product_low)/radius
    high, correction = _numerov_two_sum(high, -quotient)
    low += correction-quotient_low
    value, error = _numerov_two_product(h, high)
    return _numerov_two_sum(value, error+h*low+h_low*high)


@njit(cache=True)
def _numerov_propagate_sqrt_compensated(
    r: np.ndarray, v_eff: np.ndarray, energy: float, l: int, dxi: float,
    rescale_limit: float = 1e6,
) -> np.ndarray:
    """Propagate the same Numerov equation using compensated differences.

    With h=dxi²/12, z=(1+hW)Psi and d[i]=z[i]-z[i-1], the existing
    recurrence becomes d[i+1]=d[i]-12hW[i]Psi[i], z[i+1]=z[i]+d[i+1].
    Compensate both running sums following Higham (1993), pp. 790–791,
    doi:10.1137/0914050. Retain coefficient low parts using error-free
    transforms from Ogita et al. (2005), Algorithms 3.1–3.3, doi:10.1137/030601818.
    Reassociation would remove these corrections; fastmath is disabled.

    Only the arithmetic changes: retain the origin, grid, Numerov order,
    rescaling and u=r**(1/4)*Psi convention of the existing scalar kernel.
    """
    n = r.size
    psi = np.empty(n, dtype=np.float64)
    start = _seed_regular_wave(psi, r, l, _infer_origin_charge(r, v_eff))
    centrifugal = 4.0*l*(l+1.0)+0.75
    square, square_low = _numerov_two_product(dxi, dxi)
    h = square/12.0
    product, product_low = _numerov_two_product(h, 12.0)
    h_low = ((square-product)+(square_low-product_low))/12.0
    qp, qpl = _numerov_sqrt_coefficient(
        r[start-1], v_eff[start-1], energy, centrifugal, h, h_low)
    qc, qcl = _numerov_sqrt_coefficient(
        r[start], v_eff[start], energy, centrifugal, h, h_low)
    z = (1+qc)*psi[start]+qcl*psi[start]
    delta = z-((1+qp)*psi[start-1]+qpl*psi[start-1])
    carry_delta, carry_z = 0.0, 0.0
    for i in range(start, n-1):
        qn, qnl = _numerov_sqrt_coefficient(
            r[i+1], v_eff[i+1], energy, centrifugal, h, h_low)
        for force in (-12*qc*psi[i], -12*qcl*psi[i]):
            increment = force-carry_delta
            updated = delta+increment
            carry_delta = (updated-delta)-increment
            delta = updated
        increment = delta-carry_z
        updated = z+increment
        carry_z = (updated-z)-increment
        z = updated
        denominator, denominator_low = _numerov_two_sum(1.0, qn)
        denominator_low += qnl
        value = z/denominator
        psi[i+1] = value-value*denominator_low/denominator
        if rescale_limit > 0.0 and abs(psi[i+1]) > rescale_limit:
            psi[:i+2] /= rescale_limit
            z /= rescale_limit
            delta /= rescale_limit
            carry_delta /= rescale_limit
            carry_z /= rescale_limit
        qc, qcl = qn, qnl
    return np.sqrt(np.sqrt(r))*psi



def _prepare_numerov_geometry(r: np.ndarray,
                              v_eff: np.ndarray,
                              origin_points: int = 0,
                              nuclear_charge: float | None = None) -> dict[str, Any]:
    """
    Precompute grid-only Numerov factors for one continuum solve.

    Parameters
    ----------
    r : ndarray
        Radial grid in Bohr.
    v_eff : ndarray
        Effective potential on `r` in Ha.

    Returns
    -------
    dict
        Dictionary containing the sanitized `r`, `v_eff`, and grid factors
        reused across all continuum energies on the current SCF iterate.

    Notes
    -----
    The sqrt-grid Numerov recurrence uses

    `W_i(E,l) = 8 r_i (E - V_i) - (4 l(l+1) + 0.75) / r_i`.

    For a fixed SCF iterate, `r_i` and `V_i` are reused across many energies
    and partial waves. This helper precomputes the grid-only pieces once so
    each energy needs only `w_base(E) = 8 r_i E - 8 r_i V_i`, and each
    l-channel needs only the centrifugal correction.
    """
    r_safe = np.asarray(r, dtype=float)
    if r_safe.size > 0 and r_safe[0] <= 0.0:
        r_safe = r_safe.copy()
        r_safe[0] = 1e-14
    v_eff = np.asarray(v_eff, dtype=float)
    if nuclear_charge is None:
        origin_charge = _infer_origin_charge(r_safe, v_eff)
    elif not np.isfinite(nuclear_charge) or nuclear_charge < 0:
        raise ValueError("nuclear_charge must be finite and nonnegative.")
    else:
        origin_charge = float(nuclear_charge)
    return {
        "r": r_safe,
        "v_eff": v_eff,
        "origin": prepare_origin(r_safe, v_eff, origin_points, nuclear_charge),
        "r_quarter": np.sqrt(np.sqrt(r_safe)),
        "inv_r": 1.0 / r_safe,
        "inv_r2": 1.0 / (r_safe * r_safe),
        "r8": 8.0 * r_safe,
        "v_term": -8.0 * r_safe * v_eff,
        "origin_charge": np.asarray(origin_charge, dtype=float),
    }


@njit(cache=True, fastmath=True)
def _numerov_propagate_sqrt_wbase_inplace_numba(r: np.ndarray,
                                                r_quarter: np.ndarray,
                                                inv_r: np.ndarray,
                                                w_base: np.ndarray,
                                                l: int,
                                                dxi: float,
                                                out: np.ndarray,
                                                rescale_limit: float = 1e6,
                                                origin_charge: float = 0.0,
                                                origin_values=None) -> None:
    """
    Numerov propagation with precomputed grid geometry into a caller buffer.

    Notes
    -----
    `w_base[i] = 8 r_i (E - V_i)` is shared by all l-channels at a fixed
    continuum energy, so the per-channel recurrence only adds the centrifugal
    correction `-(4 l(l+1)+0.75)/r_i`.
    """
    N = r.size
    do_rescale = rescale_limit > 0.0
    l_term = 4.0 * float(l) * (float(l) + 1.0) + 0.75
    h = (dxi ** 2) / 12.0
    if origin_values is None:
        start = _seed_regular_wave(out, r, l, origin_charge)
    else:
        start = len(origin_values)-1
        for i in range(start+1):
            out[i] = origin_values[i]/r_quarter[i]
    w_prev = w_base[start-1] - l_term * inv_r[start-1]
    w_curr = w_base[start] - l_term * inv_r[start]
    for i in range(start, N - 1):
        w_next = w_base[i + 1] - l_term * inv_r[i + 1]
        out[i + 1] = (
            2.0 * (1.0 - 5.0 * h * w_curr) * out[i]
            - (1.0 + h * w_prev) * out[i - 1]
        ) / (1.0 + h * w_next)
        if do_rescale and abs(out[i + 1]) > rescale_limit:
            for j in range(i + 2):
                out[j] /= rescale_limit
        w_prev = w_curr
        w_curr = w_next

    for i in range(N):
        out[i] *= r_quarter[i]


@njit(cache=True, fastmath=True)
def _numerov_propagate_sqrt_wbase_numba(r: np.ndarray,
                                        r_quarter: np.ndarray,
                                        inv_r: np.ndarray,
                                        w_base: np.ndarray,
                                        l: int,
                                        dxi: float,
                                        rescale_limit: float = 1e6,
                                        origin_charge: float = 0.0,
                                        origin_values=None) -> np.ndarray:
    """
    Numerov propagation with precomputed grid geometry and per-energy base term.
    """
    out = np.empty(r.size, dtype=np.float64)
    _numerov_propagate_sqrt_wbase_inplace_numba(
        r,
        r_quarter,
        inv_r,
        w_base,
        l,
        dxi,
        out,
        rescale_limit=rescale_limit,
        origin_charge=origin_charge,
        origin_values=origin_values,
    )
    return out


@njit(cache=True, fastmath=True)
def _numerov_propagate_sqrt_wbase_batch_numba(r: np.ndarray,
                                              r_quarter: np.ndarray,
                                              inv_r: np.ndarray,
                                              w_base: np.ndarray,
                                              l_vals: np.ndarray,
                                              dxi: float,
                                              rescale_limit: float = 1e6,
                                              origin_charge: float = 0.0,
                                        origin_values=None) -> np.ndarray:
    """
    Propagate all partial waves for one energy on a shared radial sweep.

    Parameters
    ----------
    r : ndarray
        Radial grid in Bohr.
    r_quarter : ndarray
        Precomputed ``r^(1/4)`` factor for the sqrt-grid wavefunction map.
    inv_r : ndarray
        Precomputed reciprocal radial grid ``1/r``.
    w_base : ndarray
        Shared per-energy term ``8 r (E - V_eff)``.
    l_vals : ndarray
        Integer partial waves to propagate for this energy.
    dxi : float
        Uniform sqrt-grid spacing.
    rescale_limit : float, optional
        Overflow-protection threshold for the raw Numerov solution ``psi``.

    Returns
    -------
    ndarray
        Array with shape ``(n_l, n_r)`` containing ``u_l(r) = r^(1/4) psi_l``.

    Notes
    -----
    For a fixed continuum energy, all channels share the same radial sweep and
    differ only by the centrifugal correction. The radial recurrence advances all requested
    angular momentum channels in one pass per energy.
    """
    N = r.size
    n_l = l_vals.size
    psi = np.empty((N, n_l), dtype=np.float64)
    l_terms = np.empty(n_l, dtype=np.float64)
    w_prev = np.empty(n_l, dtype=np.float64)
    w_curr = np.empty(n_l, dtype=np.float64)
    do_rescale = rescale_limit > 0.0
    h = (dxi ** 2) / 12.0

    start = 1
    for j in range(n_l):
        ell = l_vals[j]
        if origin_values is None:
            start = _seed_regular_wave(psi[:, j], r, ell, origin_charge)
        else:
            start = origin_values.shape[1]-1
            for i in range(start+1):
                psi[i, j] = origin_values[j, i]/r_quarter[i]
        l_terms[j] = 4.0 * ell * (ell + 1.0) + 0.75
        w_prev[j] = w_base[start-1] - l_terms[j]*inv_r[start-1]
        w_curr[j] = w_base[start] - l_terms[j]*inv_r[start]

    # March once over radius and update every l-channel in place.
    rescale_channels = np.empty(n_l, dtype=np.int64)
    for i in range(start, N - 1):
        n_rescale = 0
        inv_next = inv_r[i + 1]
        for j in range(n_l):
            w_next = w_base[i + 1] - l_terms[j] * inv_next
            psi[i + 1, j] = (
                2.0 * (1.0 - 5.0 * h * w_curr[j]) * psi[i, j]
                - (1.0 + h * w_prev[j]) * psi[i - 1, j]
            ) / (1.0 + h * w_next)
            if do_rescale and abs(psi[i + 1, j]) > rescale_limit:
                rescale_channels[n_rescale] = j
                n_rescale += 1
            w_prev[j] = w_curr[j]
            w_curr[j] = w_next

        # Channels are independent: finish this radius, then rescale every
        # affected prefix before advancing again. Group simultaneous events
        # for better locality, retaining the same divisions and threshold.
        if n_rescale == 1:
            j = rescale_channels[0]
            for k in range(i + 2):
                psi[k, j] /= rescale_limit
        elif n_rescale > 1:
            for k in range(i + 2):
                for event in range(n_rescale):
                    psi[k, rescale_channels[event]] /= rescale_limit

    # (3) Return contiguous row-major u_l(r) buffers for downstream matching.
    out = np.empty((n_l, N), dtype=np.float64)
    for i in range(N):
        scale = r_quarter[i]
        for j in range(n_l):
            out[j, i] = psi[i, j] * scale
    return out




@njit(cache=True)
def _numerov_propagate_sqrt_wbase_suffix_numba(
    r: np.ndarray, r_quarter: np.ndarray, inv_r: np.ndarray,
    w_base: np.ndarray, l_vals: np.ndarray, dxi: float,
    rescale_limit: float = 1e6, origin_charge: float = 0.0,
    origin_values=None,
) -> np.ndarray:
    """Propagate a recovery suffix with contiguous per-channel rescaling.

    High-l overflow protection repeatedly revisits earlier radial samples.
    Contiguous rows avoid strided prefix writes on these added channels.
    Reuse the existing scalar recurrence, origin condition and scale limit;
    ordinary initial batches retain their vectorized radial sweep.
    """
    out = np.empty((l_vals.size, r.size), dtype=np.float64)
    for j, l in enumerate(l_vals):
        _numerov_propagate_sqrt_wbase_inplace_numba(
            r, r_quarter, inv_r, w_base, l, dxi, out[j], rescale_limit, origin_charge,
            None if origin_values is None else origin_values[j])
    return out


@njit(cache=True, inline="always")
def _spherical_j0_exact(x: float) -> float:
    ax = abs(x)
    if ax < 1e-5:
        x2 = x * x
        return 1.0 - x2 / 6.0 + x2 * x2 / 120.0 - x2 * x2 * x2 / 5040.0
    return math.sin(x) / x


@njit(cache=True, inline="always")
def _spherical_j1_exact(x: float) -> float:
    ax = abs(x)
    if ax < 1e-4:
        x2 = x * x
        return x / 3.0 - x * x2 / 30.0 + x * x2 * x2 / 840.0 - x * x2 * x2 * x2 / 45360.0
    return math.sin(x) / (x * x) - math.cos(x) / x


@njit(cache=True, inline="always")
def _spherical_y0_exact(x: float) -> float:
    return -math.cos(x) / x


@njit(cache=True, inline="always")
def _spherical_y1_exact(x: float) -> float:
    return -math.cos(x) / (x * x) - math.sin(x) / x


@njit(cache=True)
def _spherical_jn_yn_all_inplace_numba(l_max, x, j, y, tmp):
    """
    Fill j_0..j_lmax and y_0..y_lmax for one real x using caller scratch.

    Notes
    -----
    - j_l(x) uses Miller downward recurrence + normalization.
    - y_l(x) uses upward recurrence.
    """
    if x == 0.0:
        j[0] = 1.0
        y[0] = -math.inf
        for l_val in range(1, l_max + 1):
            j[l_val] = 0.0
            y[l_val] = -math.inf
        return

    y[0] = _spherical_y0_exact(x)
    if l_max >= 1:
        y[1] = _spherical_y1_exact(x)
        for l_val in range(1, l_max):
            y[l_val + 1] = ((2.0 * l_val + 1.0) / x) * y[l_val] - y[l_val - 1]

    L = l_max + int(max(50.0, x + 25.0))
    tmp[L + 1] = 0.0
    tmp[L] = 1.0

    for n_val in range(L, 0, -1):
        prev = ((2.0 * n_val + 1.0) / x) * tmp[n_val] - tmp[n_val + 1]
        ap = abs(prev)
        if ap > 1e200:
            scale = 1e-200
            for m_val in range(n_val, L + 2):
                tmp[m_val] *= scale
            prev *= scale
        elif 0.0 < ap < 1e-200:
            scale = 1e200
            for m_val in range(n_val, L + 2):
                tmp[m_val] *= scale
            prev *= scale
        tmp[n_val - 1] = prev

    j0 = _spherical_j0_exact(x)
    j1 = _spherical_j1_exact(x)
    if abs(j0) >= abs(j1):
        scale = j0 / tmp[0]
    else:
        scale = j1 / tmp[1]

    for l_val in range(l_max + 1):
        j[l_val] = tmp[l_val] * scale


@njit(cache=True)
def _spherical_jn_yn_all_numba(l_max: int, x: float) -> tuple[np.ndarray, np.ndarray]:
    """Allocate a standalone pair; table construction reuses its own scratch."""
    j = np.empty(l_max + 1, dtype=np.float64)
    y = np.empty(l_max + 1, dtype=np.float64)
    L = l_max + int(max(50.0, x + 25.0))
    tmp = np.empty(L + 2, dtype=np.float64)
    _spherical_jn_yn_all_inplace_numba(l_max, x, j, y, tmp)
    return j, y


@njit(cache=True)
def _free_bessel_tables_numba(z_grid: np.ndarray, l_max: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Build exact free spherical-Bessel tables for one energy grid z = k r.

    Returns
    -------
    j_tab, y_tab : ndarray
        Arrays with shape (l_max + 1, n_z).
    """
    n_z = z_grid.size
    j_tab = np.empty((l_max + 1, n_z), dtype=np.float64)
    y_tab = np.empty((l_max + 1, n_z), dtype=np.float64)
    if n_z == 0:
        return j_tab, y_tab
    # Each x has an independent Miller recurrence. Reuse storage, not its
    # values or recurrence length: the active L and rescaling bounds below
    # remain exactly those of the scalar calculation, even for unsorted x.
    longest = l_max + 50
    for i in range(n_z):
        longest = max(longest, l_max + int(max(50.0, float(z_grid[i]) + 25.0)))
    tmp = np.empty(longest + 2, dtype=np.float64)
    j_vals = np.empty(l_max + 1, dtype=np.float64)
    y_vals = np.empty(l_max + 1, dtype=np.float64)
    for i in range(n_z):
        _spherical_jn_yn_all_inplace_numba(l_max, float(z_grid[i]), j_vals, y_vals, tmp)
        for l_val in range(l_max + 1):
            j_tab[l_val, i] = j_vals[l_val]
            y_tab[l_val, i] = y_vals[l_val]
    return j_tab, y_tab


@njit(cache=True, fastmath=True)
def _solve_match_amplitude_phase_numba(u: np.ndarray,
                                       i0: int,
                                       u_f: np.ndarray,
                                       u_g: np.ndarray) -> tuple[int, float, float]:
    """
    Solve the scaled 2x2 asymptotic matching system for one channel.

    Parameters
    ----------
    u : ndarray
        Raw propagated channel on the full radial grid.
    i0 : int
        Start index of the matching window inside ``u``.
    u_f, u_g : ndarray
        Exact asymptotic basis functions on the matching window.

    Returns
    -------
    status_code : int
        ``0`` for success, ``1`` for invalid propagated amplitude,
        ``2`` for invalid asymptotic basis, ``3`` when the scaled 2x2 system
        is too ill-conditioned and should fall back to Python ``lstsq``,
        and ``4`` for a non-physical fitted amplitude.
    amp : float
        Extracted asymptotic amplitude.
    delta : float
        Extracted phase shift (radians).

    Notes
    -----
    The helper mirrors the production least-squares normalization, but keeps
    the common well-conditioned case inside one numba loop nest to avoid
    repeated tiny NumPy allocations.
    """
    n = u_f.size
    if n < 2 or u_g.size != n or i0 < 0 or (i0 + n) > u.size:
        return 2, np.nan, 0.0

    # (1) Find robust channel scales before forming the 2x2 normal system.
    scale_b = 0.0
    scale_f = 0.0
    scale_g = 0.0
    for j in range(n):
        b_val = u[i0 + j]
        f_val = u_f[j]
        g_val = u_g[j]
        if not math.isfinite(b_val):
            return 1, np.nan, 0.0
        if not math.isfinite(f_val) or not math.isfinite(g_val):
            return 2, np.nan, 0.0
        abs_b = abs(b_val)
        abs_f = abs(f_val)
        abs_g = abs(g_val)
        if abs_b > scale_b:
            scale_b = abs_b
        if abs_f > scale_f:
            scale_f = abs_f
        if abs_g > scale_g:
            scale_g = abs_g

    if not math.isfinite(scale_b) or scale_b <= 0.0:
        return 4, np.nan, 0.0
    if not math.isfinite(scale_f) or not math.isfinite(scale_g):
        return 2, np.nan, 0.0
    if scale_f <= 0.0:
        scale_f = 1.0
    if scale_g <= 0.0:
        scale_g = 1.0

    # (2) Accumulate the scaled normal equations in one pass.
    inv_scale_b = 1.0 / scale_b
    inv_scale_f = 1.0 / scale_f
    inv_scale_g = 1.0 / scale_g
    s00 = 0.0
    s01 = 0.0
    s11 = 0.0
    t0 = 0.0
    t1 = 0.0
    for j in range(n):
        a0 = u_f[j] * inv_scale_f
        a1 = u_g[j] * inv_scale_g
        b = u[i0 + j] * inv_scale_b
        s00 += a0 * a0
        s01 += a0 * a1
        s11 += a1 * a1
        t0 += a0 * b
        t1 += a1 * b

    # (3) Solve the direct 2x2 system when it is well conditioned.
    det = s00 * s11 - s01 * s01
    det_floor = 1e-14 * max(abs(s00 * s11), 1.0)
    if not math.isfinite(det) or abs(det) <= det_floor:
        return 3, np.nan, 0.0

    coeff0 = ((t0 * s11 - t1 * s01) / det) * inv_scale_f
    coeff1 = ((s00 * t1 - s01 * t0) / det) * inv_scale_g
    amp = math.sqrt(coeff0 * coeff0 + coeff1 * coeff1) * scale_b
    if not math.isfinite(amp) or amp <= 0.0:
        return 1, np.nan, 0.0
    delta = math.atan2(-coeff1, coeff0)
    return 0, amp, delta


@njit(cache=True, fastmath=True)
def _solve_match_amplitude_phase_free_numba(u: np.ndarray,
                                            i0: int,
                                            z: np.ndarray,
                                            j_l: np.ndarray,
                                            y_l: np.ndarray) -> tuple[int, float, float]:
    """
    Match against the free asymptotic basis without building z*j_l and z*y_l.
    """
    n = z.size
    if n < 2 or j_l.size != n or y_l.size != n or i0 < 0 or (i0 + n) > u.size:
        return 2, np.nan, 0.0

    scale_b = 0.0
    scale_f = 0.0
    scale_g = 0.0
    for j in range(n):
        b_val = u[i0 + j]
        f_val = z[j] * j_l[j]
        g_val = z[j] * y_l[j]
        if not math.isfinite(b_val):
            return 1, np.nan, 0.0
        if not math.isfinite(f_val) or not math.isfinite(g_val):
            return 2, np.nan, 0.0
        abs_b = abs(b_val)
        abs_f = abs(f_val)
        abs_g = abs(g_val)
        if abs_b > scale_b:
            scale_b = abs_b
        if abs_f > scale_f:
            scale_f = abs_f
        if abs_g > scale_g:
            scale_g = abs_g

    if not math.isfinite(scale_b) or scale_b <= 0.0:
        return 4, np.nan, 0.0
    if not math.isfinite(scale_f) or not math.isfinite(scale_g):
        return 2, np.nan, 0.0
    if scale_f <= 0.0:
        scale_f = 1.0
    if scale_g <= 0.0:
        scale_g = 1.0

    inv_scale_b = 1.0 / scale_b
    inv_scale_f = 1.0 / scale_f
    inv_scale_g = 1.0 / scale_g
    s00 = 0.0
    s01 = 0.0
    s11 = 0.0
    t0 = 0.0
    t1 = 0.0
    for j in range(n):
        a0 = (z[j] * j_l[j]) * inv_scale_f
        a1 = (z[j] * y_l[j]) * inv_scale_g
        b = u[i0 + j] * inv_scale_b
        s00 += a0 * a0
        s01 += a0 * a1
        s11 += a1 * a1
        t0 += a0 * b
        t1 += a1 * b

    det = s00 * s11 - s01 * s01
    det_floor = 1e-14 * max(abs(s00 * s11), 1.0)
    if not math.isfinite(det) or abs(det) <= det_floor:
        return 3, np.nan, 0.0

    coeff0 = ((t0 * s11 - t1 * s01) / det) * inv_scale_f
    coeff1 = ((s00 * t1 - s01 * t0) / det) * inv_scale_g
    amp = math.sqrt(coeff0 * coeff0 + coeff1 * coeff1) * scale_b
    if not math.isfinite(amp) or amp <= 0.0:
        return 1, np.nan, 0.0
    delta = math.atan2(-coeff1, coeff0)
    return 0, amp, delta


def _solve_match_amplitude_phase(u: np.ndarray,
                                 i0: int,
                                 i1: int,
                                 u_f: np.ndarray,
                                 u_g: np.ndarray) -> tuple[float, float, str]:
    """
    Extract the asymptotic amplitude and phase for one matching window.

    Parameters
    ----------
    u : ndarray
        Raw propagated channel on the full radial grid.
    i0, i1 : int
        Matching-window bounds inside ``u``.
    u_f, u_g : ndarray
        Exact asymptotic basis functions on the matching window.

    Returns
    -------
    amp : float
        Extracted asymptotic amplitude.
    delta : float
        Extracted phase shift (radians).
    status : str
        ``"ok"`` on success, otherwise a diagnostic status compatible with the
        existing matching metadata.

    Notes
    -----
    The common well-conditioned path is handled by
    ``_solve_match_amplitude_phase_numba``. Only the rare singular 2x2 case
    falls back to ``np.linalg.lstsq``.
    """
    status_code, amp, delta = _solve_match_amplitude_phase_numba(
        np.asarray(u, dtype=float),
        int(i0),
        np.asarray(u_f, dtype=float),
        np.asarray(u_g, dtype=float),
    )
    if status_code == 0:
        return float(amp), float(delta), "ok"
    if status_code == 1:
        return np.nan, 0.0, "bad_scale"
    if status_code == 2:
        return np.nan, 0.0, "bad_basis"
    if status_code == 4:
        return np.nan, 0.0, "bad_amp"

    b = np.asarray(u[i0:i1], dtype=float)
    scale_b = np.max(np.abs(b))
    if not np.isfinite(scale_b) or scale_b <= 0.0:
        return np.nan, 0.0, "bad_scale"
    b = b / scale_b

    scale_a = np.array(
        [
            np.max(np.abs(u_f)),
            np.max(np.abs(u_g)),
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(scale_a)):
        return np.nan, 0.0, "bad_basis"
    scale_a = np.where(scale_a > 0.0, scale_a, 1.0)
    a0 = np.asarray(u_f, dtype=float) / scale_a[0]
    a1 = np.asarray(u_g, dtype=float) / scale_a[1]
    a_scaled = np.column_stack((a0, a1))
    try:
        coeff_scaled, _, _, _ = np.linalg.lstsq(a_scaled, b, rcond=None)
    except np.linalg.LinAlgError:
        return np.nan, 0.0, "lstsq_fail"

    coeff = coeff_scaled / scale_a
    amp = float(np.sqrt(coeff[0] ** 2 + coeff[1] ** 2) * scale_b)
    if not np.isfinite(amp) or amp <= 0.0:
        return np.nan, 0.0, "bad_amp"
    delta = float(np.arctan2(-coeff[1], coeff[0]))
    return amp, delta, "ok"


@njit(cache=True, fastmath=True)
def _accumulate_scattering_density_inplace(sum_l: np.ndarray,
                                           u: np.ndarray,
                                           inv_r2: np.ndarray,
                                           coeff: float) -> None:
    """
    In-place channel accumulation without temporary arrays.
    """
    for i in range(sum_l.size):
        ui = u[i]
        sum_l[i] += coeff * ui * ui * inv_r2[i]


def _contiguous_tail_slice(mask: np.ndarray,
                           min_points: int) -> tuple[int, int] | None:
    """
    Return the last contiguous True run with at least min_points entries.
    """
    idx = np.where(mask)[0]
    if idx.size == 0:
        return None
    splits = np.where(np.diff(idx) != 1)[0] + 1
    runs = np.split(idx, splits)
    for run in reversed(runs):
        if run.size >= min_points:
            return int(run[0]), int(run[-1] + 1)
    return None


def _resolve_match_base_slice(r: np.ndarray,
                              match_slice: tuple[int, int] | None,
                              match_fraction: float,
                              match_r_cut: float | None,
                              match_width: float | None,
                              match_fraction_mode: str) -> tuple[int, int]:
    """
    Resolve the outer tail window before energy- and l-dependent constraints.
    """
    N = r.size
    if match_slice is not None:
        i0, i1 = match_slice
    elif match_r_cut is not None:
        idx_cut = int(np.searchsorted(r, float(match_r_cut)))
        if match_width is not None:
            idx_end = int(np.searchsorted(r, float(match_r_cut + match_width)))
            i0, i1 = idx_cut, idx_end
        else:
            i0, i1 = idx_cut, N
    else:
        mode = str(match_fraction_mode).lower()
        if mode in ("r", "radius", "physical"):
            r_start = float((1.0 - match_fraction) * r[-1])
            i0 = int(np.searchsorted(r, r_start))
        else:
            i0 = int(max(1, (1.0 - match_fraction) * N))
        i1 = N

    i0 = max(1, min(int(i0), N - 2))
    i1 = max(i0 + 1, min(int(i1), N))
    return i0, i1


def _contiguous_true_runs(mask: np.ndarray) -> np.ndarray:
    """
    Return contiguous True runs as an array of shape (n_runs, 2).

    Notes
    -----
    Each row stores a half-open interval `[start, end)` in mask-local indices.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not np.any(mask):
        return np.empty((0, 2), dtype=int)

    edge = np.diff(mask.astype(np.int8))
    starts = np.where(edge == 1)[0] + 1
    ends = np.where(edge == -1)[0] + 1
    if mask[0]:
        starts = np.concatenate((np.array([0], dtype=int), starts))
    if mask[-1]:
        ends = np.concatenate((ends, np.array([mask.size], dtype=int)))
    return np.column_stack((starts.astype(int), ends.astype(int)))


def _select_match_window(r: np.ndarray,
                         v_eff: np.ndarray | None,
                         energy: float,
                         l: int,
                         match_slice: tuple[int, int] | None,
                         match_fraction: float,
                         match_r_cut: float | None,
                         match_width: float | None,
                         match_fraction_mode: str,
                         match_kr_min: float | None,
                         match_v_tol: float | None,
                         match_min_points: int) -> tuple[tuple[int, int], dict]:
    """
    Select a tail window for asymptotic matching.

    Returns
    -------
    (i0, i1), meta
        Slice indices and diagnostics for the selected window.

    Notes
    -----
    The window is chosen near the outer grid and can be constrained by:
    - k r >= match_kr_min (oscillatory regime),
    - |V_eff| <= match_v_tol (asymptotic potential).
    match_fraction_mode controls whether match_fraction is interpreted in
    index-space ("index", default) or physical radius ("r").
    match_width sets a finite end point for the window when match_r_cut is used.
    """
    i0, i1 = _resolve_match_base_slice(
        r,
        match_slice,
        match_fraction,
        match_r_cut,
        match_width,
        match_fraction_mode,
    )

    meta = {
        "base_slice": (i0, i1),
        "used_constraints": False,
        "fallback": False,
    }

    if match_kr_min is None and match_v_tol is None:
        return (i0, i1), meta
    if not np.isfinite(energy) or energy <= 0.0:
        return (i0, i1), meta

    k = np.sqrt(2.0 * energy)
    if not np.isfinite(k) or k <= 0.0:
        return (i0, i1), meta

    rm = r[i0:i1]
    mask_kr = np.ones_like(rm, dtype=bool)
    mask_v = np.ones_like(rm, dtype=bool)

    if match_kr_min is not None:
        kr = k * rm
        kr_min = max(float(match_kr_min), float(l + 1))
        mask_kr &= kr >= kr_min

    if match_v_tol is not None and v_eff is not None:
        v_win = v_eff[i0:i1]
        mask_v &= np.abs(v_win) <= float(match_v_tol)

    meta["used_constraints"] = True
    min_points = max(int(match_min_points), 2)
    slice_rel = _contiguous_tail_slice(mask_kr & mask_v, min_points)
    if slice_rel is None and match_kr_min is not None:
        # Exact reference functions remain valid in the non-oscillatory regime.
        # Retain the interacting solution and relax kr, not the potential test.
        slice_rel = _contiguous_tail_slice(mask_v, min_points)
        if slice_rel is not None:
            meta["kr_constraint_relaxed"] = True
            meta["fallback_reason"] = "kr_only"
    if slice_rel is None:
        meta["fallback"] = True
        meta["fallback_reason"] = "no_asymptotic_tail_window"
        return (i0, i1), meta

    j0, j1 = slice_rel
    return (i0 + j0, i0 + j1), meta


def _estimate_coulomb_eta(rm: np.ndarray,
                          v_tail: np.ndarray,
                          k: float,
                          rel_tol: float) -> float | None:
    """
    Estimate Coulomb eta realizeable from a tail region.
    """
    if rm.size < 3 or not np.isfinite(k) or k <= 0.0:
        return None
    rv = rm * v_tail
    med = float(np.median(rv))
    if not np.isfinite(med) or abs(med) <= 0.0:
        return None
    rel_std = float(np.std(rv)) / max(abs(med), 1e-12)
    if rel_std > rel_tol:
        return None
    z_eff = -med
    return float(-z_eff / k)


def _coulomb_asymptotic_basis(rm: np.ndarray,
                              k: float,
                              l: int,
                              eta: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Asymptotic Coulomb basis for large rho = k r.

    The DLMF convention satisfies
    ``u'' + [1 - 2*eta/rho - l(l+1)/rho**2] u = 0`` and has phase
    ``rho - eta*log(2*rho) - l*pi/2 + sigma_l``.
    """
    rho = np.maximum(k * rm, 1e-12)
    sigma_l = float(np.imag(loggamma(l + 1.0 + 1j * eta)))
    phase = rho - 0.5 * l * np.pi + sigma_l - eta * np.log(2.0 * rho)
    return np.sin(phase), np.cos(phase)


def _resolve_asymptotic_basis_meta(rm: np.ndarray,
                                   v_tail: np.ndarray | None,
                                   energy: float,
                                   asymptotic: str,
                                   match_v_tol: float,
                                   coulomb_tol: float,
                                   allow_shift: bool) -> dict:
    """
    Resolve asymptotic-basis kind and parameters without building the basis.
    """
    k = np.sqrt(2.0 * energy)
    v_tail = np.asarray(v_tail) if v_tail is not None else None

    kind = str(asymptotic).lower()
    if kind == "auto":
        v_max = 0.0
        if v_tail is not None and v_tail.size > 0:
            v_max = float(np.max(np.abs(v_tail)))
        if v_max <= match_v_tol:
            kind = "free"
        else:
            eta = _estimate_coulomb_eta(rm, v_tail, k, coulomb_tol) if v_tail is not None else None
            if eta is not None and (_HAVE_COULOMB or _HAVE_COULOMB_ASYM):
                kind = "coulomb"
            elif allow_shift:
                kind = "shifted"
            else:
                kind = "free"

    meta = {
        "kind": kind,
        "k_use": float(k),
        "eta": None,
        "v_shift": None,
        "coulomb_backend": None,
    }

    if kind == "coulomb":
        eta = _estimate_coulomb_eta(rm, v_tail, k, coulomb_tol) if v_tail is not None else None
        if eta is None:
            meta["kind"] = "free"
        elif _HAVE_COULOMB_ASYM:
            meta["eta"] = float(eta)
            meta["coulomb_backend"] = "asymptotic"
        elif _HAVE_COULOMB:
            meta["eta"] = float(eta)
            meta["coulomb_backend"] = _COULOMB_BACKEND
        else:
            meta["kind"] = "free"

    if meta["kind"] == "shifted":
        v_shift = float(np.median(v_tail)) if v_tail is not None and v_tail.size > 0 else 0.0
        e_shift = energy - v_shift
        meta["v_shift"] = v_shift
        if e_shift <= 0.0:
            meta["kind"] = "shifted_forbidden"
        else:
            meta["k_use"] = float(np.sqrt(2.0 * e_shift))

    return meta


def _build_asymptotic_basis_from_meta(rm: np.ndarray,
                                      energy: float,
                                      l: int,
                                      meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Build asymptotic basis functions from a resolved metadata dictionary.
    """
    kind = str(meta.get("kind", "free")).lower()
    k = np.sqrt(2.0 * energy)

    if kind == "coulomb":
        eta = float(meta.get("eta", 0.0))
        backend = str(meta.get("coulomb_backend", "none")).lower()
        if backend == "scipy":
            rho = k * rm
            return coulombf(l, eta, rho), -coulombg(l, eta, rho)
        f, g = _coulomb_asymptotic_basis(rm, k, l, eta)
        # Use an irregular basis tending to -cos(theta), as for rho*y_l.
        # Then atan2(-c_G, c_F) is the physical relative phase in both bases
        # (DLMF 33.2, 33.11); normalization is unchanged by this sign choice.
        return f, -g

    if kind == "shifted":
        k_use = float(meta.get("k_use", k))
        z = k_use * rm
        return z * spherical_jn(l, z), z * spherical_yn(l, z)

    if kind == "shifted_forbidden":
        z = k * rm
        return z * spherical_jn(l, z), z * spherical_yn(l, z)

    z = k * rm
    return z * spherical_jn(l, z), z * spherical_yn(l, z)


def _build_asymptotic_basis(rm: np.ndarray,
                            v_tail: np.ndarray | None,
                            energy: float,
                            l: int,
                            asymptotic: str,
                            match_v_tol: float,
                            coulomb_tol: float,
                            allow_shift: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Construct asymptotic basis functions for matching u(r).
    """
    k = np.sqrt(2.0 * energy)
    meta = _resolve_asymptotic_basis_meta(
        rm,
        v_tail,
        energy,
        asymptotic,
        match_v_tol,
        coulomb_tol,
        allow_shift,
    )
    u_f, u_g = _build_asymptotic_basis_from_meta(
        rm,
        energy,
        l,
        meta,
    )
    return u_f, u_g, meta


def _normalized_free_scattering_state(
    r: np.ndarray,
    energy: float,
    l: int,
) -> tuple[np.ndarray, float]:
    """Return one energy-normalized free radial state and its target amplitude."""
    k = np.sqrt(2.0 * float(energy))
    z = k * np.asarray(r, dtype=float)
    amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(k, 1.0e-12))
    return amp_target * z * spherical_jn(int(l), z), float(amp_target)


def _match_scattering_u(u: np.ndarray,
                        r: np.ndarray,
                        v_eff: np.ndarray | None,
                        energy: float,
                        l: int,
                        match_fraction: float = 0.2,
                        match_slice: tuple[int, int] | None = None,
                        match_r_cut: float | None = None,
                        match_fraction_mode: str = "r",
                        match_width: float | None = None,
                        match_kr_min: float | None = 4.0,
                        match_v_tol: float | None = 1e-4,
                        match_min_points: int = 12,
                        match_asymptotic: str = "auto",
                        match_coulomb_tol: float = 0.1,
                        match_allow_shift: bool = True,
                        match_fallback: str = "free") -> tuple[np.ndarray, float, float, dict]:
    """
    Normalize u(r) to delta(E) and extract the phase shift.

    Parameters
    ----------
    u : ndarray
        Unnormalized u(r) = r R(r) on the grid (Bohr).
    r : ndarray
        Radial grid (Bohr).
    v_eff : ndarray or None
        Effective potential on r (Ha).
    energy : float
        Continuum energy (Ha).
    l : int
        Angular momentum.

    Returns
    -------
    u_norm, delta_l, amp_target, meta
        Normalized radial function, phase shift (radians),
        target amplitude, and match diagnostics.

    Notes
    -----
    For a free exterior, the amplitude sqrt(2/(pi*k)) gives energy
    normalization (Starrett et al. 2019, p. 52, Eq. 23).
    """
    if energy <= 0.0:
        return u, 0.0, np.nan, {"status": "energy<=0"}

    k = np.sqrt(2.0 * energy)
    if not np.isfinite(k) or k <= 0.0:
        return u, 0.0, np.nan, {"status": "invalid_k"}

    match_slice, meta = _select_match_window(
        r,
        v_eff,
        energy,
        l,
        match_slice,
        match_fraction,
        match_r_cut,
        match_width,
        match_fraction_mode,
        match_kr_min,
        match_v_tol,
        match_min_points,
    )

    if meta.get("fallback") and match_fallback.lower() == "free":
        k_use = float(k)
        u_free = k_use * r * spherical_jn(l, k_use * r)
        amp_target = np.sqrt(2.0 / np.pi)/ np.sqrt(max(k_use, 1e-12))
        u_norm = amp_target * u_free
        return u_norm, 0.0, amp_target, {
            **meta,
            "status": "fallback_free",
            "kind": "free",
            "k_use": k_use,
        }

    i0, i1 = match_slice
    rm = r[i0:i1]
    if rm.size < 2:
        if str(match_fallback).lower() == "free":
            u_free, amp_target = _normalized_free_scattering_state(r, energy, l)
            return u_free, 0.0, amp_target, {**meta, "status": "short_window_free"}
        return u, 0.0, np.nan, {**meta, "status": "short_window"}

    v_tail = v_eff[i0:i1] if v_eff is not None else None
    u_f, u_g, meta_basis = _build_asymptotic_basis(
        rm,
        v_tail,
        energy,
        l,
        match_asymptotic,
        float(match_v_tol if match_v_tol is not None else 0.0),
        float(match_coulomb_tol),
        bool(match_allow_shift),
    )

    # For E <= V_infty in shifted asymptotics, do not perform least-squares
    # amplitude extraction against an oscillatory basis (ill-posed). Use the
    # same safe free fallback shape used by window-fallback logic.
    if meta_basis.get("kind") == "shifted_forbidden":
        k_use = float(k)
        u_free = k_use * r * spherical_jn(l, k_use * r)
        amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(k_use, 1e-12))
        u_norm = amp_target * u_free
        return u_norm, 0.0, amp_target, {
            **meta,
            **meta_basis,
            "status": "forbidden_shifted_free",
            "k_use": k_use,
        }

    amp, delta, match_status = _solve_match_amplitude_phase(
        u,
        i0,
        i1,
        u_f,
        u_g,
    )
    if match_status != "ok":
        if str(match_fallback).lower() == "free":
            u_free, amp_target = _normalized_free_scattering_state(r, energy, l)
            return u_free, 0.0, amp_target, {
                **meta,
                **meta_basis,
                "status": f"{match_status}_free",
            }
        return u, 0.0, np.nan, {**meta, **meta_basis, "status": str(match_status)}

    k_use = float(meta_basis.get("k_use", k))
    amp_target = np.sqrt(2.0 / np.pi)/ np.sqrt(max(k_use, 1e-12))
    scale = amp_target / amp
    return u * scale, delta, amp_target, {
        **meta,
        **meta_basis,
        "status": "ok",
        "amp": float(amp),
        "amp_target": float(amp_target),
        "delta": float(delta),
    }


def _matching_energy_breaks(r, v_eff, l_max, match_slice, match_fraction,
                            match_r_cut, match_width, match_fraction_mode,
                            match_kr_min, match_v_tol, match_min_points):
    """Energies where the first sample of a partial-wave fit can change.

    Invert the discrete kr test in _prepare_match_plan_for_energy. The last
    admissible start also marks the switch back to the full potential-valid
    run when too few samples satisfy kr. These are numerical integration
    boundaries, not additional physical resonances.
    """
    if match_kr_min is None:
        return np.empty(0)
    start, stop = _resolve_match_base_slice(
        r, match_slice, match_fraction, match_r_cut, match_width, match_fraction_mode
    )
    minimum = max(int(match_min_points), 2)
    if match_v_tol is not None:
        valid = _contiguous_tail_slice(
            np.abs(v_eff[start:stop]) <= match_v_tol, minimum
        )
        if valid is None:
            return np.empty(0)
        start, stop = start + valid[0], start + valid[1]
    if stop - start <= minimum:
        return np.empty(0)
    radii = r[start:stop - minimum + 1]
    thresholds = np.unique(np.maximum(match_kr_min, np.arange(1, l_max + 2)))
    return (0.5 * (thresholds[:, None] / radii)**2).ravel()


def _prepare_match_plan_for_energy(r: np.ndarray,
                                   v_eff: np.ndarray | None,
                                   energy: float,
                                   l_cap: int,
                                   match_fraction: float,
                                   match_slice: tuple[int, int] | None,
                                   match_r_cut: float | None,
                                   match_fraction_mode: str,
                                   match_width: float | None,
                                   match_kr_min: float | None,
                                   match_v_tol: float | None,
                                   match_min_points: int,
                                   match_asymptotic: str,
                                   match_coulomb_tol: float,
                                   match_allow_shift: bool) -> tuple[list[tuple[int, int]], list[bool], list[dict | None], dict | None]:
    """
    Precompute match-window and asymptotic-basis metadata for one energy.
    """
    match_slices: list[tuple[int, int]] = []
    fallback_flags: list[bool] = []
    basis_meta_list: list[dict | None] = []

    free_i0: list[int] = []
    free_i1: list[int] = []
    free_l_max = -1
    fallback_count = 0
    l_cap = int(l_cap)
    base_i0, base_i1 = _resolve_match_base_slice(
        r,
        match_slice,
        match_fraction,
        match_r_cut,
        match_width,
        match_fraction_mode,
    )
    min_points = max(int(match_min_points), 2)
    asym_mode = str(match_asymptotic).lower()

    # (1) Fast path: no l- or energy-dependent constraints. All channels use
    # the same tail slice, and only asymptotic-basis metadata can vary.
    if (
        (match_kr_min is None and match_v_tol is None)
        or (not np.isfinite(energy))
        or energy <= 0.0
    ):
        match_slice_l = (base_i0, base_i1)
        match_slices = [match_slice_l] * (l_cap + 1)
        fallback_flags = [False] * (l_cap + 1)

        basis_meta_shared = None
        rm = r[base_i0:base_i1]
        if rm.size >= 2:
            v_tail = v_eff[base_i0:base_i1] if v_eff is not None else None
            basis_meta_shared = _resolve_asymptotic_basis_meta(
                rm,
                v_tail,
                energy,
                match_asymptotic,
                float(match_v_tol if match_v_tol is not None else 0.0),
                float(match_coulomb_tol),
                bool(match_allow_shift),
            )
            if str(basis_meta_shared.get("kind", "free")).lower() == "free":
                free_l_max = int(l_cap)
                free_i0.append(int(base_i0))
                free_i1.append(int(base_i1))
        basis_meta_list = [basis_meta_shared] * (l_cap + 1)
    else:
        # (2) Select the potential-valid run once and batch l-dependent kr indices.
        k = np.sqrt(2.0 * energy)
        rm_base = np.asarray(r[base_i0:base_i1], dtype=float)
        v_tail_base = np.asarray(v_eff[base_i0:base_i1], dtype=float) if v_eff is not None else None
        mask_base = np.ones(rm_base.size, dtype=bool)
        if match_v_tol is not None and v_tail_base is not None:
            mask_base &= np.abs(v_tail_base) <= float(match_v_tol)
        true_runs = _contiguous_true_runs(mask_base)
        valid_runs = true_runs[(true_runs[:, 1] - true_runs[:, 0]) >= min_points]
        starts = np.full(l_cap + 1, -1, dtype=int)
        run_end = 0
        if valid_runs.size:
            run_start, run_end = map(int, valid_runs[-1])
            starts.fill(run_start)
            if match_kr_min is not None:
                kr_min = np.maximum(
                    float(match_kr_min), np.arange(l_cap + 1, dtype=float) + 1,
                )
                starts = np.maximum(run_start, np.searchsorted(rm_base, kr_min / k))
                # Retain the potential criterion when kr leaves too few points.
                starts[run_end - starts < min_points] = run_start
        auto_free_from_tol = (
            asym_mode == "auto"
            and match_v_tol is not None
            and v_tail_base is not None
        )
        if not valid_runs.size:
            fallback_count = l_cap + 1
            match_slices = [(base_i0, base_i1)] * (l_cap + 1)
            fallback_flags = [True] * (l_cap + 1)
            basis_meta_list = [None] * (l_cap + 1)
        elif auto_free_from_tol:
            # Every selected window already satisfies the potential criterion.
            # Their free-basis metadata differ neither with l nor with window
            # length. Preserve the original Bessel l_max because Miller
            # normalization depends on that maximum order.
            ends = [int(base_i0 + run_end)] * (l_cap + 1)
            match_slices = list(zip((base_i0 + starts).tolist(), ends))
            fallback_flags = [False] * (l_cap + 1)
            basis_meta_list = [{
                "kind": "free",
                "k_use": float(k),
                "eta": None,
                "v_shift": None,
                "coulomb_backend": None,
            }] * (l_cap + 1)
            free_l_max = l_cap
            free_i0 = [int(base_i0 + starts.min())]
            free_i1 = [ends[0]]
        else:
            basis_meta_cache: dict[tuple[int, int], dict | None] = {}
            for l_val, start_rel in enumerate(starts):
                slice_rel = (int(start_rel), run_end)
                i0 = int(base_i0 + slice_rel[0])
                i1 = int(base_i0 + slice_rel[1])
                match_slices.append((i0, i1))
                fallback_flags.append(False)

                slice_key = (int(slice_rel[0]), int(slice_rel[1]))
                basis_meta = basis_meta_cache.get(slice_key)
                if basis_meta is None:
                    rm = rm_base[slice_rel[0]:slice_rel[1]]
                    if rm.size >= 2:
                        v_tail = v_tail_base[slice_rel[0]:slice_rel[1]] if v_tail_base is not None else None
                        basis_meta = _resolve_asymptotic_basis_meta(
                            rm,
                            v_tail,
                            energy,
                            match_asymptotic,
                            float(match_v_tol if match_v_tol is not None else 0.0),
                            float(match_coulomb_tol),
                            bool(match_allow_shift),
                        )
                    basis_meta_cache[slice_key] = basis_meta
                if basis_meta is not None:
                    if str(basis_meta.get("kind", "free")).lower() == "free":
                        free_l_max = max(free_l_max, int(l_val))
                        free_i0.append(int(i0))
                        free_i1.append(int(i1))
                basis_meta_list.append(basis_meta)

    free_basis_cache = None
    if free_l_max >= 0 and free_i0 and free_i1:
        i0_union = int(min(free_i0))
        i1_union = int(max(free_i1))
        z_union = np.sqrt(2.0 * energy) * r[i0_union:i1_union]
        j_tab, y_tab = _free_bessel_tables(z_union, int(free_l_max))
        free_basis_cache = {
            "i0": i0_union,
            "z": z_union,
            "j_tab": j_tab,
            "y_tab": y_tab,
        }
    elif fallback_count > 0:
        # When every channel falls back to the free solution (common on the
        # first cold-start SCF iterate with the initial -Z/r guess), build the
        # exact free basis once on the full grid and let all fallback channels
        # reuse it instead of calling spherical_jn(l, k r) independently.
        z_full = np.sqrt(2.0 * energy) * r
        j_tab, y_tab = _free_bessel_tables(z_full, int(l_cap))
        free_basis_cache = {
            "i0": 0,
            "z": z_full,
            "j_tab": j_tab,
            "y_tab": y_tab,
        }

    return match_slices, fallback_flags, basis_meta_list, free_basis_cache


def _match_scattering_u_preplanned(u: np.ndarray,
                                   r: np.ndarray,
                                   energy: float,
                                   l: int,
                                   match_slice: tuple[int, int],
                                   match_meta: dict,
                                   basis_meta: dict | None,
                                   match_fallback: str = "free",
                                   free_basis_cache: dict | None = None) -> tuple[np.ndarray, float, float, dict]:
    """
    Normalize u(r) using precomputed match-window and asymptotic metadata.
    """
    if energy <= 0.0:
        return u, 0.0, np.nan, {"status": "energy<=0"}

    k = np.sqrt(2.0 * energy)
    if not np.isfinite(k) or k <= 0.0:
        return u, 0.0, np.nan, {"status": "invalid_k"}

    meta = dict(match_meta)
    if meta.get("fallback") and str(match_fallback).lower() == "free":
        k_use = float(k)
        if (
            free_basis_cache is not None
            and int(free_basis_cache.get("i0", -1)) == 0
            and np.asarray(free_basis_cache.get("z", []), dtype=float).size == r.size
            and int(np.asarray(free_basis_cache.get("j_tab", np.empty((0, 0))), dtype=float).shape[0]) > int(l)
        ):
            z = np.asarray(free_basis_cache["z"], dtype=float)
            j_tab = np.asarray(free_basis_cache["j_tab"], dtype=float)
            u_free = z * j_tab[int(l)]
        else:
            u_free = k_use * r * spherical_jn(l, k_use * r)
        amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(k_use, 1e-12))
        u_norm = amp_target * u_free
        return u_norm, 0.0, amp_target, {
            **meta,
            "status": "fallback_free",
            "kind": "free",
            "k_use": k_use,
        }

    i0, i1 = match_slice
    rm = r[i0:i1]
    if rm.size < 2:
        if str(match_fallback).lower() == "free":
            u_free, amp_target = _normalized_free_scattering_state(r, energy, l)
            return u_free, 0.0, amp_target, {**meta, "status": "short_window_free"}
        return u, 0.0, np.nan, {**meta, "status": "short_window"}
    if basis_meta is None:
        if str(match_fallback).lower() == "free":
            u_free, amp_target = _normalized_free_scattering_state(r, energy, l)
            return u_free, 0.0, amp_target, {**meta, "status": "missing_basis_free"}
        return u, 0.0, np.nan, {**meta, "status": "missing_basis_meta"}

    basis_meta_local = dict(basis_meta)
    kind = str(basis_meta_local.get("kind", "free")).lower()

    if kind == "free" and free_basis_cache is not None:
        base_i0 = int(free_basis_cache["i0"])
        off0 = int(i0 - base_i0)
        off1 = int(i1 - base_i0)
        z = np.asarray(free_basis_cache["z"][off0:off1], dtype=float)
        u_f = z * np.asarray(free_basis_cache["j_tab"][l, off0:off1], dtype=float)
        u_g = z * np.asarray(free_basis_cache["y_tab"][l, off0:off1], dtype=float)
    else:
        u_f, u_g = _build_asymptotic_basis_from_meta(
            rm,
            energy,
            l,
            basis_meta_local,
        )

    if kind == "shifted_forbidden":
        k_use = float(k)
        u_free = k_use * r * spherical_jn(l, k_use * r)
        amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(k_use, 1e-12))
        u_norm = amp_target * u_free
        return u_norm, 0.0, amp_target, {
            **meta,
            **basis_meta_local,
            "status": "forbidden_shifted_free",
            "k_use": k_use,
        }

    amp, delta, match_status = _solve_match_amplitude_phase(
        u,
        i0,
        i1,
        u_f,
        u_g,
    )
    if match_status != "ok":
        if str(match_fallback).lower() == "free":
            u_free, amp_target = _normalized_free_scattering_state(r, energy, l)
            return u_free, 0.0, amp_target, {
                **meta,
                **basis_meta_local,
                "status": f"{match_status}_free",
            }
        return u, 0.0, np.nan, {**meta, **basis_meta_local, "status": str(match_status)}

    k_use = float(basis_meta_local.get("k_use", k))
    amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(k_use, 1e-12))
    scale = amp_target / amp
    return u * scale, delta, amp_target, {
        **meta,
        **basis_meta_local,
        "status": "ok",
        "amp": float(amp),
        "amp_target": float(amp_target),
        "delta": float(delta),
    }


def _match_scattering_scale_preplanned(u: np.ndarray,
                                       r: np.ndarray,
                                       energy: float,
                                       l: int,
                                       match_slice: tuple[int, int],
                                       fallback_free: bool,
                                       basis_meta: dict | None,
                                       match_fallback: str = "free",
                                       free_basis_cache: dict | None = None) -> tuple[np.ndarray | None, float, float]:
    """
    Lightweight production fast path for matching.

    Returns
    -------
    u_override, delta, scale
        When ``u_override is None``, accumulate the raw propagated ``u`` with
        the returned scalar ``scale``. Rare fallback branches may return an
        already-normalized ``u_override`` with ``scale=1``.
    """
    if energy <= 0.0:
        return None, 0.0, 1.0

    k = np.sqrt(2.0 * energy)
    if not np.isfinite(k) or k <= 0.0:
        return None, 0.0, 1.0

    if bool(fallback_free) and str(match_fallback).lower() == "free":
        k_use = float(k)
        if (
            free_basis_cache is not None
            and int(free_basis_cache.get("i0", -1)) == 0
            and np.asarray(free_basis_cache.get("z", []), dtype=float).size == r.size
            and int(np.asarray(free_basis_cache.get("j_tab", np.empty((0, 0))), dtype=float).shape[0]) > int(l)
        ):
            z = np.asarray(free_basis_cache["z"], dtype=float)
            j_tab = np.asarray(free_basis_cache["j_tab"], dtype=float)
            u_free = z * j_tab[int(l)]
        else:
            u_free = k_use * r * spherical_jn(l, k_use * r)
        amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(k_use, 1e-12))
        return amp_target * u_free, 0.0, 1.0

    i0, i1 = match_slice
    rm = r[i0:i1]
    if rm.size < 2 or basis_meta is None:
        if str(match_fallback).lower() == "free":
            u_free, _ = _normalized_free_scattering_state(r, energy, l)
            return u_free, 0.0, 1.0
        return None, 0.0, 1.0

    kind = str(basis_meta.get("kind", "free")).lower()
    if kind == "free" and free_basis_cache is not None:
        base_i0 = int(free_basis_cache["i0"])
        off0 = int(i0 - base_i0)
        off1 = int(i1 - base_i0)
        z = np.asarray(free_basis_cache["z"][off0:off1], dtype=float)
        j_l = np.asarray(free_basis_cache["j_tab"][l, off0:off1], dtype=float)
        y_l = np.asarray(free_basis_cache["y_tab"][l, off0:off1], dtype=float)
        status_code, amp, delta = _solve_match_amplitude_phase_free_numba(
            np.asarray(u, dtype=float),
            int(i0),
            z,
            j_l,
            y_l,
        )
        if status_code == 0:
            k_use = float(basis_meta.get("k_use", k))
            amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(k_use, 1.0e-12))
            return None, float(delta), float(amp_target / amp)
        u_f = z * j_l
        u_g = z * y_l
    else:
        u_f, u_g = _build_asymptotic_basis_from_meta(rm, energy, l, basis_meta)

    if kind == "shifted_forbidden":
        k_use = float(k)
        u_free = k_use * r * spherical_jn(l, k_use * r)
        amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(k_use, 1.0e-12))
        return amp_target * u_free, 0.0, 1.0

    amp, delta, match_status = _solve_match_amplitude_phase(
        u,
        i0,
        i1,
        u_f,
        u_g,
    )
    if match_status != "ok":
        if str(match_fallback).lower() == "free":
            u_free, _ = _normalized_free_scattering_state(r, energy, l)
            return u_free, 0.0, 1.0
        return None, 0.0, 1.0

    k_use = float(basis_meta.get("k_use", k))
    amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(k_use, 1.0e-12))
    return None, float(delta), float(amp_target / amp)


@njit(cache=True)
def _match_free_scales_batch_numba(waves, windows, base_i0, z, j_tab, y_tab, amp_target,
                                  l_offset=0):
    """Batch the existing free-basis fits, without changing their arithmetic."""
    count = waves.shape[0]
    status = np.empty(count, dtype=np.int64)
    phases = np.zeros(count)
    scales = np.ones(count)
    for l in range(count):
        i0, i1 = windows[l]
        start, end = i0-base_i0, i1-base_i0
        code, amp, phase = _solve_match_amplitude_phase_free_numba(
            waves[l], i0, z[start:end],
            j_tab[l + l_offset, start:end], y_tab[l + l_offset, start:end],
        )
        status[l] = code
        if code == 0:
            phases[l] = phase
            scales[l] = amp_target / amp
    return status, phases, scales


def _match_free_scales_batch(waves, windows, fallback_flags, basis_meta, cache, energy,
                            l_offset=0):
    """Remove per-channel Python dispatch for ordinary free-basis matching.

    This is the same Appendix-A normalization (:cite:`StarrettSaumon2014`).
    Non-free bases and free-wave fallbacks keep the scalar path. Retained
    propagation rows reuse their contiguous backing batches without stacking
    full radial arrays, and angular offsets index the enlarged original basis.
    An unsuccessful batched fit must also use the scalar path,
    including its robust least-squares fallback; it is never silently accepted.
    """
    if waves is None or cache is None or any(fallback_flags):
        return None
    k = np.sqrt(2.0 * energy)
    if any(meta is None or str(meta.get("kind", "free")).lower() != "free"
           or float(meta.get("k_use", k)) != k for meta in basis_meta):
        return None
    amp_target = np.sqrt(2.0 / np.pi) / np.sqrt(max(float(k), 1.0e-12))
    windows = np.asarray(windows, dtype=np.int64)
    if not isinstance(waves, np.ndarray):
        # Angular recovery retains a list of views into one or more original
        # propagation batches. Reuse those blocks; independently allocated
        # scalar rows and any non-contiguous views keep scalar matching.
        count = len(waves)
        status = np.full(count, -1, dtype=np.int64)
        phases = np.zeros(count)
        scales = np.ones(count)
        first = 0
        while first < count:
            row = waves[first]
            base = row.base
            if (not isinstance(base, np.ndarray) or base.ndim != 2
                    or not base.flags.c_contiguous or row.shape != base.shape[1:]
                    or row.strides != base.strides[1:]):
                first += 1
                continue
            stride = base.strides[0]
            row_pointer = row.ctypes.data
            offset = row_pointer - base.ctypes.data
            row_start, remainder = divmod(offset, stride)
            if remainder or row_start < 0 or row_start >= base.shape[0]:
                first += 1
                continue
            stop = first + 1
            while stop < count and row_start + stop - first < base.shape[0]:
                next_row = waves[stop]
                if (next_row.base is not base or next_row.shape != row.shape
                        or next_row.strides != row.strides
                        or next_row.ctypes.data != row_pointer + (stop-first)*stride):
                    break
                stop += 1
            result = _match_free_scales_batch_numba(
                base[row_start:row_start + stop-first], windows[first:stop], int(cache["i0"]),
                cache["z"], cache["j_tab"], cache["y_tab"], amp_target, l_offset + first,
            )
            status[first:stop], phases[first:stop], scales[first:stop] = result
            first = stop
        return status, phases, scales
    return _match_free_scales_batch_numba(
        waves, windows, int(cache["i0"]),
        cache["z"], cache["j_tab"], cache["y_tab"], amp_target, l_offset,
    )


def _matching_l_cap_radius(r, match_slice, match_r_cut, match_fraction,
                           match_fraction_mode, match_width, match_min_points,
                           match_v_tol, v_eff):
    """Potential-dependent, energy-independent part of the matching cap.

    Prepare once per adaptive integration. This is not the kr constraint or
    a new truncation: keep the original indexing and local-spacing arithmetic.
    Never retain this radius across potentials/SCF iterations.
    """
    if match_slice is not None:
        i0, i1 = int(match_slice[0]), int(match_slice[1])
    elif match_r_cut is not None:
        i0 = int(np.searchsorted(r, float(match_r_cut)))
        if match_width is not None:
            i1 = int(np.searchsorted(r, float(match_r_cut + match_width)))
        else:
            i1 = int(r.size)
    else:
        mode = str(match_fraction_mode).lower()
        if mode in ("r", "radius", "physical"):
            r_start = float((1.0 - match_fraction) * r[-1])
            i0 = int(np.searchsorted(r, r_start))
        else:
            i0 = int(max(1, (1.0 - match_fraction) * r.size))
        i1 = int(r.size)

    i0 = max(1, min(i0, r.size - 1))
    i1 = max(i0 + 1, min(i1, r.size))
    if match_v_tol is not None and v_eff is not None:
        mask = np.abs(v_eff[i0:i1]) <= float(match_v_tol)
        if np.any(mask):
            i0 = i0 + int(np.argmax(mask))
    r_end = min(float(r[i1 - 1]), float(r[-1]))
    dr_local = np.median(np.diff(r[i0:i1])) if (i1 - i0) >= 2 else np.median(np.diff(r))
    dr_local = float(dr_local) if np.isfinite(dr_local) else float(np.median(np.diff(r)))
    delta_r = max(int(match_min_points), 2) * dr_local
    return max(float(r[i0]), r_end - delta_r)


def _compute_l_cap(energy: float,
                   l_max: int,
                   r: np.ndarray,
                   l_pad: int,
                   match_slice: tuple[int, int] | None,
                   match_r_cut: float | None,
                   match_fraction: float,
                   match_fraction_mode: str,
                   match_width: float | None,
                   match_min_points: int,
                   match_kr_min: float | None,
                   match_v_tol: float | None,
                   v_eff: np.ndarray | None,
                   strategy: str,
                   *, _match_radius: float | None = None,
                   partial_wave_tol: float = 1e-7) -> int:
    """
    Compute an energy-dependent workload, retaining evanescent density channels.

    Strategies
    ----------
    "match" (default):
        Use the end of the matching window r_m_end and a safety margin
        Δr ≈ match_min_points * dr to define
        l_cap(E) = floor(k * (r_m_end - Δr) - 1), with the configured
        ``l_pad`` low-l channels retained at every positive energy.  The
        floor retains threshold resonances but is only a workload hint, NOT
        a density-convergence ceiling. Raise it by the potential-aware
        turning-point margin, including evanescent waves. Exact free/Coulomb
        matching remains valid at small ``kr``.
        If match_r_cut is provided, r_m_end defaults to match_r_cut + match_width.
    "rmax":
        l_cap(E) = ceil(k * Rmax + l_pad) (legacy behavior).
    "none":
        Use the global l_max with no energy-dependent truncation.
    """
    if energy <= 0.0 or r.size == 0:
        return 0

    k = np.sqrt(2.0 * energy)
    if not np.isfinite(k) or k <= 0.0:
        return 0

    strategy = str(strategy).lower()
    if strategy in ("none", "lmax", "full"):
        l_cap = int(l_max)
    elif strategy in ("rmax", "global"):
        l_cap = int(np.ceil(k * r[-1] + l_pad))
    else:
        r_eff = (_matching_l_cap_radius(
            r, match_slice, match_r_cut, match_fraction, match_fraction_mode,
            match_width, match_min_points, match_v_tol, v_eff,
        ) if _match_radius is None else _match_radius)
        if match_kr_min is not None:
            r_eff = max(r_eff, float(match_kr_min) / k)
        r_eff = min(r_eff, float(r[-1]))

        # Require k r_eff >= l + 1 ⇒ l_cap = floor(k r_eff - 1).
        l_cap = int(np.floor(k * r_eff - 1.0))
        # ``l_pad`` is not only a high-energy truncation margin.  It is also
        # the small set of partial waves whose threshold spectral weight must
        # never be removed by the energy-dependent match cap.  Before the
        # low-kr matching path was made robust, dropping these channels hid
        # narrow p/d shape resonances and made pressure-ionized AA densities
        # jump between bound and continuum SCF branches.
        l_cap = max(l_cap, min(int(l_pad), int(l_max)))
        # Oscillation starting outside the matching window does not make a
        # density contribution zero. For V=0, the complete sum is exactly
        # sum_l (2*l+1)*j_l(k*r)**2 = 1 (:cite:`NISTDLMF`, 10.60.12,
        # https://dlmf.nist.gov/10.60.E12). The old floor(k*r_eff-1) violated
        # this identity at low E even after radial/energy mesh refinement.
        l_cap = max(l_cap, _turning_point_l_cap(
            energy, r, v_eff, r[-1], partial_wave_tol,
        ))

    l_cap = max(0, min(int(l_cap), int(l_max)))
    return l_cap


def _validate_l_max_soft(value: int | None) -> int | None:
    """A soft limit must leave room for the eight-channel remainder check."""
    if value is None:
        return None
    if not isinstance(value, (int, np.integer)) or value < 8:
        raise ValueError("l_max_soft must be an integer >= 8, or None.")
    return int(value)


def _turning_point_l_cap(energy, r, v_eff, density_rmax, tol):
    """Conservative turning-point estimate, checked against actual waves below.

    B3 needs accurate A3 density only through its fit window (Starrett2014,
    Appendix B, doi:10.1016/j.hedp.2013.12.001). Keep propagation/matching at
    the original radius. The extra cube-root margin covers the evanescent
    transition of large-order spherical Bessel functions (:cite:`NISTDLMF`,
    https://dlmf.nist.gov/10.57);
    this estimate alone is NOT an acceptance test for an interacting wave.
    """
    end = min(len(r), int(np.searchsorted(r, density_rmax, side="right")) + 1)
    potential = 0.0 if v_eff is None else v_eff[:end]
    x = np.sqrt(max(0.0, float(np.max(2 * r[:end]**2 * (energy-potential)))))
    margin = np.cbrt(max(x, 1.0)) * (-np.log(tol))**(2.0/3.0) + 8
    return max(2, int(np.ceil(x + margin)))


def _density_domain_l_cap(energy, r, v_eff, density_rmax, ceiling, tol):
    return min(ceiling, _turning_point_l_cap(energy, r, v_eff, density_rmax, tol))


def _free_channel_remainder(r: np.ndarray, energy: float, l_cap: int) -> np.ndarray:
    """Reuse only the analytic, potential-independent angular remainder."""
    cache = _FREE_BASIS_CACHE.get()
    return (_free_channel_remainder_uncached(r, energy, l_cap) if cache is None
            else cache.remainder(r, energy, l_cap))


@njit(cache=True)
def _free_channel_remainder_miller(r, energy, cap):
    """Evaluate the free remainder by Miller recurrence (DLMF 10.51.1).

    The qualified domain is cap >= ceil(max(k*r)) + 2. Normalize with j0
    or j1 and evaluate the same two-order identity as the SciPy path.
    This changes special-function evaluation, not angular selection.
    """
    k = math.sqrt(2 * energy)
    last = cap + 1
    longest = last + int(max(50., k * r[-1] + 25.))
    scratch = np.empty(longest + 2)
    result = np.empty(len(r))
    for i in range(len(r)):
        z = k * r[i]
        if z == 0.:
            result[i] = 0.
            continue
        top = last + int(max(50., z + 25.))
        scratch[top + 1] = 0.
        scratch[top] = 1.
        for n in range(top, 0, -1):
            previous = ((2. * n + 1.) / z) * scratch[n] - scratch[n + 1]
            factor = 1.
            if abs(previous) > 1e200:
                factor = 1e-200
            elif 0. < abs(previous) < 1e-200:
                factor = 1e200
            if factor != 1.:
                for j in range(n, top + 2):
                    scratch[j] *= factor
                previous *= factor
            scratch[n - 1] = previous
        j0 = _spherical_j0_exact(z)
        j1 = _spherical_j1_exact(z)
        scale = j0 / scratch[0] if abs(j0) >= abs(j1) else j1 / scratch[1]
        a, b = scratch[cap] * scale, scratch[cap + 1] * scale
        value = z**2 * (a**2 + b**2) - 2. * (cap + 1) * z * a * b
        result[i] = k / math.pi**2 * value
    return result


def _free_channel_remainder_uncached(r: np.ndarray, energy: float,
                                     l_cap: int) -> np.ndarray:
    """Return the omitted free spectral density [a0^-3 Ha^-1], before FD.

    With z=kr, DLMF 10.60.12 and the recurrence 10.51.1 give
    1-sum_{l=0}^L (2l+1)j_l(z)^2 =
    z^2(j_L^2+j_{L+1}^2)-2(L+1)z*j_L*j_{L+1}.
    Multiplication by k/pi^2 uses the energy normalization of
    Starrett and Saumon (2014), Eq. A3, including spin. No omitted
    interacting channels or energy intervals are supplied by this identity.
    Signed roundoff is retained without clipping or charge normalization.
    """
    if energy <= 0.0:
        return np.zeros_like(r, dtype=float)
    k = np.sqrt(2.0 * energy)
    radius = np.asarray(r)
    if (
        radius.ndim == 1 and radius.size and radius.dtype == np.float64
        and np.isfinite(energy) and np.all(np.isfinite(radius))
        and np.all(radius >= 0) and np.all(np.diff(radius) >= 0)
        and isinstance(l_cap, (int, np.integer))
        and np.isfinite(k * radius[-1])
        # Larger orders retain SciPy: measured Miller work grows too costly.
        and l_cap <= 256
        and l_cap >= math.ceil(k * radius[-1]) + 2
    ):
        return _free_channel_remainder_miller(radius, float(energy), int(l_cap))
    z = k * radius
    j = spherical_jn(l_cap, z)
    jp = spherical_jn(l_cap + 1, z)
    remainder = z**2 * (j**2 + jp**2) - 2.0 * (l_cap + 1) * z * j * jp
    return k / np.pi**2 * remainder


def _validate_free_completion(value: bool) -> bool:
    """Reject ambiguous switches such as the string 'false'."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("free_completion must be a boolean.")
    return bool(value)


def _scattering_density_and_phase(v_eff: np.ndarray,
                                  r: np.ndarray,
                                  mu: float,
                                  temperature: float,
                                  energy: float,
                                  l_max: int,
                                  grid_kind: str,
                                  grid_step: float,
                                  l_pad: int,
                                  match_fraction: float,
                                  match_slice: tuple[int, int] | None,
                                  match_r_cut: float | None,
                                  match_fraction_mode: str,
                                  match_width: float | None,
                                  match_kr_min: float | None,
                                  match_v_tol: float | None,
                                  match_min_points: int,
                                  match_asymptotic: str,
                                  match_coulomb_tol: float,
                                  match_allow_shift: bool,
                                  match_fallback: str,
                                  prop_rescale_limit: float | None,
                                  apply_occ: bool = True,
                                  l_cap_strategy: str = "match",
                                  numerov_geom: dict[str, np.ndarray] | None = None,
                                  perf_accum: dict[str, float] | None = None,
                                  density_rmax: float | None = None,
                                  partial_wave_tol: float = 1e-7,
                                  l_max_soft: int | None = None,
                                  _propagated: list[np.ndarray] | None = None,
                                  _matching_l_cap: int | None = None,
                                  _phase_channel: int | None = None,
                                  free_completion: bool = False,
                                  origin_points: int = 0,
                                  nuclear_charge: float | None = None,
                                  *, _channel_dos=None
) -> tuple[np.ndarray | None, np.ndarray]:
    """
    Continuum density and phase shifts at a single energy.

    Returns
    -------
    n_r : ndarray
        Energy-resolved density contribution at this energy.
    delta_vec : ndarray
        Phase shifts δ_l for l=0..l_max.

    Notes
    -----
    - Numerov propagation per l-channel.
    - Asymptotic matching to extract phase shifts and normalization.
    - If apply_occ=True, includes Fermi-Dirac occupancy.
    - l is truncated at an energy-dependent l_cap, controlled by
      l_cap_strategy ("match" default). The matching-window estimate is
      raised when the density domain requires evanescent partial waves.
    - l_max_soft is a trial limit, never an acceptance override. If the
      density/transport remainder is significant, retry without the soft
      limit, then without the density-domain reduction if necessary.
      Private _propagated storage belongs only to this energy/potential call
      and its angular retries; it must never be reused across SCF states.
    - Private _phase_channel still performs any density/transport checks that
      select the angular range. Only once no remainder decision is left may
      it evaluate one requested phase, using the same full matching plan.
      In that case n_r is None and only that delta_vec entry is meaningful;
      this partial result must never enter a density or transport cache.
    - free_completion adds the analytic omitted free density only after all
      native angular checks. It changes neither their acceptance nor phases.
    """
    free_completion = _validate_free_completion(free_completion)
    numerov_geom = (numerov_geom if numerov_geom is not None
                    else _prepare_numerov_geometry(
                        r, v_eff, origin_points, nuclear_charge))
    r_eval = np.asarray(numerov_geom["r"], dtype=float)
    v_eval = np.asarray(numerov_geom["v_eff"], dtype=float)
    t_eval = time.perf_counter() if perf_accum is not None else 0.0
    if energy <= 0.0:
        return np.zeros_like(r_eval, dtype=float), np.zeros(l_max + 1, dtype=float)
    if grid_kind != "sqrt":
        raise ValueError("Continuum scattering Numerov supports only grid_kind='sqrt'.")

    # FD occupation for this energy (optional).
    occ = 1.0
    if apply_occ:
        occ = fermi_dirac(np.array([energy], dtype=float), mu, temperature)[0]

    # (1) Determine the actual l workload and precompute the tail-matching
    # plan for this energy before entering the per-l propagation loop.
    t_stage = time.perf_counter() if perf_accum is not None else 0.0
    l_cap = _matching_l_cap if _matching_l_cap is not None else _compute_l_cap(
        energy,
        l_max,
        r_eval,
        l_pad,
        match_slice,
        match_r_cut,
        match_fraction,
        match_fraction_mode,
        match_width,
        match_min_points,
        match_kr_min,
        match_v_tol,
        v_eval,
        l_cap_strategy,
        partial_wave_tol=partial_wave_tol,
    )
    original_l_cap = l_cap
    l_max_soft = _validate_l_max_soft(l_max_soft)
    density_end = r_eval.size
    if density_rmax is not None and str(l_cap_strategy).lower() == "match":
        density_end = min(r_eval.size, int(np.searchsorted(r_eval, density_rmax, side="right")) + 1)
        l_cap = _density_domain_l_cap(
            energy, r_eval, v_eval, density_rmax, l_cap, partial_wave_tol,
        )
    soft_limited = (str(l_cap_strategy).lower() == "match"
                    and l_max_soft is not None and l_cap > l_max_soft)
    if soft_limited:
        l_cap = l_max_soft
    match_slices, fallback_flags, basis_meta_list, free_basis_cache = _prepare_match_plan_for_energy(
        r_eval,
        v_eval,
        energy,
        l_cap,
        match_fraction,
        match_slice,
        match_r_cut,
        match_fraction_mode,
        match_width,
        match_kr_min,
        match_v_tol,
        match_min_points,
        match_asymptotic,
        match_coulomb_tol,
        match_allow_shift,
    )
    if perf_accum is not None:
        perf_accum["plan_s"] = float(perf_accum.get("plan_s", 0.0) + (time.perf_counter() - t_stage))
    r_quarter = np.asarray(numerov_geom["r_quarter"], dtype=float)
    inv_r = np.asarray(numerov_geom["inv_r"], dtype=float)
    inv_r2 = np.asarray(numerov_geom["inv_r2"], dtype=float)
    w_base = np.asarray(numerov_geom["r8"], dtype=float) * float(energy) + np.asarray(numerov_geom["v_term"], dtype=float)
    origin_charge = float(np.asarray(numerov_geom.get("origin_charge", 0.0)))
    seeds = origin_seeds(r_eval, energy, l_cap, numerov_geom.get("origin"))

    if _phase_channel is not None and l_cap == original_l_cap:
        # Central-potential channels are independent (StarrettSaumon2014,
        # Appendix A). Keep the original cap/window/Bessel table: its Miller
        # normalization can depend on the OTHER requested angular channels.
        # All decisions to reach this unreduced cap have already been made.
        l = int(_phase_channel)
        delta_vec = np.zeros(l_max + 1, dtype=float)
        if not 0 <= l <= l_max:
            raise ValueError("_phase_channel must lie in 0..l_max")
        if l <= l_cap:
            t_stage = time.perf_counter() if perf_accum is not None else 0.0
            retained = [] if _propagated is None else _propagated
            rescale = float(prop_rescale_limit) if prop_rescale_limit is not None else 1e6
            if l < len(retained):
                u = retained[l]
            elif l_cap >= 2:
                propagate = (_numerov_propagate_sqrt_wbase_suffix_numba if retained
                             else _numerov_propagate_sqrt_wbase_batch_numba)
                u = propagate(r_eval, r_quarter, inv_r, w_base,
                              np.array([l], dtype=np.int64), grid_step,
                              rescale_limit=rescale, origin_charge=origin_charge,
                              origin_values=None if seeds is None else seeds[l:l+1])[0]
            else:
                u = _numerov_propagate_sqrt_wbase_numba(
                    r_eval, r_quarter, inv_r, w_base, l, grid_step,
                    rescale_limit=rescale, origin_charge=origin_charge,
                    origin_values=None if seeds is None else seeds[l])
            if perf_accum is not None:
                perf_accum["propagate_s"] += time.perf_counter() - t_stage
            t_stage = time.perf_counter() if perf_accum is not None else 0.0
            _, delta_vec[l], _ = _match_scattering_scale_preplanned(
                u, r_eval, energy, l, match_slices[l], fallback_flags[l], basis_meta_list[l],
                match_fallback=match_fallback, free_basis_cache=free_basis_cache)
            if perf_accum is not None:
                perf_accum["match_s"] += time.perf_counter() - t_stage
        if perf_accum is not None:
            perf_accum["eval_total_s"] += time.perf_counter() - t_eval
        return None, delta_vec

    # (2) Propagate the partial waves for this energy, then match and
    # accumulate them one channel at a time.
    sum_l = np.zeros_like(r_eval, dtype=float)
    delta_vec = np.zeros(l_max + 1, dtype=float)
    rescale_limit = float(prop_rescale_limit) if prop_rescale_limit is not None else 1e6
    propagated = [] if _propagated is None else _propagated
    l_start = len(propagated)
    u_batch = None
    if l_cap >= 2 and l_start <= l_cap:
        l_vals = np.arange(l_start, l_cap + 1, dtype=np.int64)
        t_stage = time.perf_counter() if perf_accum is not None else 0.0
        propagate = (_numerov_propagate_sqrt_wbase_suffix_numba if l_start > 0
                     else _numerov_propagate_sqrt_wbase_batch_numba)
        u_batch = propagate(
            r_eval,
            r_quarter,
            inv_r,
            w_base,
            l_vals,
            grid_step,
            rescale_limit=rescale_limit,
            origin_charge=origin_charge,
            origin_values=None if seeds is None else seeds[l_start:],
        )
        if perf_accum is not None:
            perf_accum["propagate_s"] = float(perf_accum.get("propagate_s", 0.0) + (time.perf_counter() - t_stage))
    tail_start = max(0, l_cap - 7)
    density_before_tail = None
    t_stage = time.perf_counter() if perf_accum is not None else 0.0
    prefix_match = (_match_free_scales_batch(
        propagated, match_slices[:l_start], fallback_flags[:l_start],
        basis_meta_list[:l_start], free_basis_cache, energy,
    ) if l_start else None)
    batch_match = _match_free_scales_batch(
        u_batch, match_slices[l_start:], fallback_flags[l_start:],
        basis_meta_list[l_start:], free_basis_cache, energy, l_start,
    )
    if perf_accum is not None:
        perf_accum["match_s"] = float(perf_accum.get("match_s", 0.0) + time.perf_counter() - t_stage)
    for l in range(l_cap + 1):
        if l == tail_start and l_cap < original_l_cap:
            density_before_tail = sum_l[:density_end].copy()
        if l < l_start:
            u = propagated[l]
        elif u_batch is None:
            t_stage = time.perf_counter() if perf_accum is not None else 0.0
            u = _numerov_propagate_sqrt_wbase_numba(
                r_eval,
                r_quarter,
                inv_r,
                w_base,
                l,
                grid_step,
                rescale_limit=rescale_limit,
                origin_charge=origin_charge,
                origin_values=None if seeds is None else seeds[l],
            )
            if perf_accum is not None:
                perf_accum["propagate_s"] = float(perf_accum.get("propagate_s", 0.0) + (time.perf_counter() - t_stage))
            if l_cap < original_l_cap:
                propagated.append(u)
        else:
            u = u_batch[l - l_start]

        # Asymptotic matching → normalized u and phase shift.
        t_stage = time.perf_counter() if perf_accum is not None else 0.0
        matched = prefix_match if l < l_start else batch_match
        match_index = l if l < l_start else l - l_start
        if matched is not None and matched[0][match_index] == 0:
            u_override, delta, scale = None, float(matched[1][match_index]), float(matched[2][match_index])
        else:
            u_override, delta, scale = _match_scattering_scale_preplanned(
                u, r_eval, energy, l, match_slices[l], fallback_flags[l], basis_meta_list[l],
                match_fallback=match_fallback, free_basis_cache=free_basis_cache,
            )
        if perf_accum is not None:
            perf_accum["match_s"] = float(perf_accum.get("match_s", 0.0) + (time.perf_counter() - t_stage))
        delta_vec[l] = delta
        if _channel_dos is not None and l in _channel_dos[1]:
            # Final-window diagnostics use the same matched waves and spherical
            # integration weights as the accepted WS basis, before occupation.
            weights, spectra = _channel_dos
            wave = u_override if u_override is not None else u
            amplitude = 1.0 if u_override is not None else scale
            degeneracy = 2 * (2*l + 1) / (4*np.pi)
            spectra[l][energy] = float(
                degeneracy * amplitude**2 * (weights @ (wave * wave))
            )
        # Add l-channel contribution.
        t_stage = time.perf_counter() if perf_accum is not None else 0.0
        factor = (2.0 * (2 * l + 1)) / (4.0 * np.pi)
        if u_override is None:
            _accumulate_scattering_density_inplace(
                sum_l,
                u,
                inv_r2,
                factor * scale * scale,
            )
        else:
            _accumulate_scattering_density_inplace(
                sum_l,
                u_override,
                inv_r2,
                factor,
            )
        if perf_accum is not None:
            perf_accum["accumulate_s"] = float(perf_accum.get("accumulate_s", 0.0) + (time.perf_counter() - t_stage))

    if density_before_tail is not None:
        # Both the density and transport phase tail matter: gamma uses the
        # latter in Starrett2013 Appendix C. Remove a failed soft limit first,
        # then restore the matching-box cap if the domain check also fails.
        tail = sum_l[:density_end] - density_before_tail
        density_scale = np.maximum(sum_l[:density_end], np.sqrt(2*energy)/np.pi**2)
        density_error = float(np.max(np.abs(tail)/density_scale))
        phases = delta_vec[:l_cap+1]
        transport = (np.arange(l_cap)+1) * np.sin(np.diff(phases))**2
        transport_error = float(transport[-7:].sum()/max(transport.sum(), 1e-30))
        phase_tail = float(np.max(np.abs(np.sin(phases[-8:]))))
        if (density_error > partial_wave_tol
                or (transport_error > partial_wave_tol and phase_tail > partial_wave_tol)):
            # Retain raw rows only on an actual retry. Repeat matching with
            # the enlarged Bessel tables (same normalization/summation),
            # but propagate only the missing suffix at this energy/potential.
            if u_batch is not None:
                propagated.extend(u_batch)
            if perf_accum is not None:
                # Count the rejected trial as well as the accepted retry;
                # otherwise propagation time can exceed total evaluation time.
                perf_accum["eval_total_s"] = float(
                    perf_accum.get("eval_total_s", 0.0) + time.perf_counter() - t_eval
                )
            return _scattering_density_and_phase(
                v_eff, r, mu, temperature, energy, l_max, grid_kind, grid_step,
                l_pad, match_fraction, match_slice, match_r_cut, match_fraction_mode,
                match_width, match_kr_min, match_v_tol, match_min_points,
                match_asymptotic, match_coulomb_tol, match_allow_shift,
                match_fallback, prop_rescale_limit, apply_occ=apply_occ,
                l_cap_strategy=l_cap_strategy, numerov_geom=numerov_geom,
                perf_accum=perf_accum,
                density_rmax=density_rmax if soft_limited else None,
                partial_wave_tol=partial_wave_tol,
                l_max_soft=None,
                _propagated=propagated,
                _matching_l_cap=original_l_cap,
                _phase_channel=_phase_channel,
                _channel_dos=_channel_dos,
                free_completion=free_completion,
                origin_points=origin_points, nuclear_charge=nuclear_charge,
            )

    if free_completion:
        sum_l += _free_channel_remainder(r_eval, energy, l_cap)

    if perf_accum is not None:
        perf_accum["eval_total_s"] = float(perf_accum.get("eval_total_s", 0.0) + (time.perf_counter() - t_eval))

    return occ * sum_l, delta_vec


def transport_cross_section_from_deltas(k: float, delta_vec: np.ndarray) -> float:
    """
    Compute the transport cross section (:cite:t:`StarrettSaumon2013`, Eq. C4).

    Parameters
    ----------
    k : float
        Wave number (Bohr^-1).
    delta_vec : ndarray
        Phase shifts for l=0..l_max (radians).

    Returns
    -------
    float
        Transport cross section sigma_tr (Bohr^2).
    """
    k = float(k)
    if k <= 0.0:
        return 0.0
    delta_vec = np.asarray(delta_vec, dtype=float)
    if delta_vec.size < 2:
        return 0.0
    diffs = delta_vec[1:] - delta_vec[:-1]
    l_vals = np.arange(0, diffs.size, dtype=float)
    sigma_tr = (4.0 * np.pi / (k ** 2)) * np.sum((l_vals + 1.0) * np.sin(diffs) ** 2)
    return float(sigma_tr)


def _prepare_phase_shift_transport_spectrum(
    energy_cache: dict[float, tuple[np.ndarray, np.ndarray]],
    n_i: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Snapshot the mu-independent Appendix C spectrum for one fixed potential.

    The caller must only reuse this after phase discovery is complete. Include
    every cached phase, not just the density quadrature nodes: resonance scouts
    also contributed to the original transport integral. The returned arrays
    have no aliases into the mutable phase cache and are read-only.
    """
    if n_i <= 0.0 or not energy_cache:
        return None
    energies = []
    deltas = []
    for energy, entry in energy_cache.items():
        if energy <= 0.0:
            continue
        _, delta_vec = entry
        energies.append(float(energy))
        deltas.append(np.asarray(delta_vec, dtype=float))

    if len(energies) < 2:
        return None

    order = np.argsort(energies)
    e_arr = np.asarray(energies, dtype=float)[order]
    delta_arr = [deltas[i] for i in order]
    k_arr = np.sqrt(2.0 * e_arr)

    tau_k = np.zeros_like(k_arr)
    for i, k_val in enumerate(k_arr):
        sigma_tr = transport_cross_section_from_deltas(k_val, delta_arr[i])
        if sigma_tr <= 0.0 or k_val <= 0.0:
            tau_k[i] = 0.0
        else:
            # The collision rate is n_i*v*sigma_tr (v=k in atomic units).
            # Starrett and Saumon (2013), Eq. (C3), misprints sigma_tr in
            # the numerator of the time rather than the rate.
            tau_k[i] = 1.0 / (n_i * k_val * sigma_tr)

    for arr in (e_arr, k_arr, tau_k):
        arr.flags.writeable = False
    return e_arr, k_arr, tau_k


def _gamma_from_transport_spectrum(
    spectrum: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    mu: float,
    temperature: float,
    n0: float,
    n0_floor: float = 0.0,
) -> float:
    """Recompute occupations and broadening without rebuilding fixed phases."""
    n0_floor = max(float(n0_floor), 0.0)
    n0_eff = max(float(n0), n0_floor)
    if spectrum is None or n0_eff <= 0.0:
        return 0.0
    e_arr, k_arr, tau_k = spectrum
    g = fermi_dirac(e_arr, mu, temperature)
    dgde = g * (1.0 - g) / max(float(temperature), 1e-12)

    integrand = (k_arr ** 4) * dgde * tau_k
    sigma_dc = (1.0 / (3.0 * np.pi ** 2)) * _trapz(integrand, k_arr)

    if sigma_dc <= 0.0:
        return 0.0
    tau = sigma_dc / n0_eff
    if tau <= 0.0:
        return 0.0
    return float(1.0 / tau)


def gamma_from_phase_shift_cache(energy_cache: dict[float, tuple[np.ndarray, np.ndarray]],
                                 mu: float,
                                 temperature: float,
                                 n_i: float,
                                 n0: float,
                                 n0_floor: float = 0.0) -> float:
    """
    Estimate the bound-state broadening gamma from scattering phase shifts.

    Notes
    -----
    Uses the Starrett2013 Appendix C approach:
      tau(k) = 1 / (n_i * v * sigma_tr(k)), v = k
      sigma_dc = (1 / (3 pi^2)) * integral dk k^4 (-dg/dE) tau(k)
      gamma = 1 / tau, with tau = sigma_dc / n0

    This public entry point always rereads the cache, which may still be growing
    during adaptive discovery. Only the SCF-owned frozen-basis path reuses a
    prepared spectrum across chemical potentials.
    """
    n0_floor = max(float(n0_floor), 0.0)
    n0_eff = max(float(n0), n0_floor)
    if n_i <= 0.0 or n0_eff <= 0.0:
        return 0.0
    spectrum = _prepare_phase_shift_transport_spectrum(energy_cache, n_i)
    return _gamma_from_transport_spectrum(spectrum, mu, temperature, n0_eff)


def _scattering_density_at_energy(v_eff: np.ndarray,
                                  r: np.ndarray,
                                  mu: float,
                                  temperature: float,
                                  energy: float,
                                  l_max: int,
                                  grid_kind: str,
                                  grid_step: float,
                                  l_pad: int,
                                  match_fraction: float,
                                  match_slice: tuple[int, int] | None,
                                  match_r_cut: float | None,
                                  match_fraction_mode: str,
                                  match_width: float | None,
                                  match_kr_min: float | None,
                                  match_v_tol: float | None,
                                  match_min_points: int,
                                  match_asymptotic: str,
                                  match_coulomb_tol: float,
                                  match_allow_shift: bool,
                                  match_fallback: str,
                                  prop_rescale_limit: float | None,
                                  apply_occ: bool = True,
                                  l_cap_strategy: str = "match",
                                  numerov_geom: dict[str, np.ndarray] | None = None,
                                  free_completion: bool = False,
                                  origin_points: int = 0,
                                  nuclear_charge: float | None = None) -> np.ndarray:
    """
    Continuum density contribution at a single energy.

    Thin wrapper around _scattering_density_and_phase; returns only n_e(r).
    """
    n_e, _ = _scattering_density_and_phase(
        v_eff,
        r,
        mu,
        temperature,
        energy,
        l_max,
        grid_kind,
        grid_step,
        l_pad,
        match_fraction,
        match_slice,
        match_r_cut,
        match_fraction_mode,
        match_width,
        match_kr_min,
        match_v_tol,
        match_min_points,
        match_asymptotic,
        match_coulomb_tol,
        match_allow_shift,
        match_fallback,
        prop_rescale_limit,
        apply_occ=apply_occ,
        l_cap_strategy=l_cap_strategy,
        numerov_geom=numerov_geom,
        free_completion=free_completion,
        origin_points=origin_points, nuclear_charge=nuclear_charge,
    )
    return n_e


# Globals for multiprocessing continuum evaluation.
_SCATTER_MP = {}


def _init_scatter_worker(v_eff: np.ndarray,
                         r: np.ndarray,
                         mu: float,
                         temperature: float,
                         l_max: int,
                         grid_kind: str,
                         grid_step: float,
                         l_pad: int,
                         match_fraction: float,
                         match_slice: tuple[int, int] | None,
                         match_r_cut: float | None,
                         match_fraction_mode: str,
                         match_width: float | None,
                         match_kr_min: float | None,
                         match_v_tol: float | None,
                         match_min_points: int,
                         match_asymptotic: str,
                         match_coulomb_tol: float,
                         match_allow_shift: bool,
                         match_fallback: str,
                         prop_rescale_limit: float | None,
                         apply_occ: bool = True,
                         l_cap_strategy: str = "match",
                         density_rmax: float | None = None,
                         partial_wave_tol: float = 1e-7,
                         l_max_soft: int | None = None,
                         free_completion: bool = False,
                         origin_points: int = 0,
                         nuclear_charge: float | None = None) -> None:
    numerov_geom = _prepare_numerov_geometry(r, v_eff, origin_points, nuclear_charge)
    _SCATTER_MP["v_eff"] = np.asarray(numerov_geom["v_eff"], dtype=float)
    _SCATTER_MP["r"] = np.asarray(numerov_geom["r"], dtype=float)
    _SCATTER_MP["numerov_geom"] = numerov_geom
    _SCATTER_MP["mu"] = mu
    _SCATTER_MP["temperature"] = temperature
    _SCATTER_MP["l_max"] = l_max
    _SCATTER_MP["grid_kind"] = grid_kind
    _SCATTER_MP["grid_step"] = grid_step
    _SCATTER_MP["l_pad"] = l_pad
    _SCATTER_MP["match_fraction"] = match_fraction
    _SCATTER_MP["match_slice"] = match_slice
    _SCATTER_MP["match_r_cut"] = match_r_cut
    _SCATTER_MP["match_fraction_mode"] = match_fraction_mode
    _SCATTER_MP["match_width"] = match_width
    _SCATTER_MP["match_kr_min"] = match_kr_min
    _SCATTER_MP["match_v_tol"] = match_v_tol
    _SCATTER_MP["match_min_points"] = match_min_points
    _SCATTER_MP["match_asymptotic"] = match_asymptotic
    _SCATTER_MP["match_coulomb_tol"] = match_coulomb_tol
    _SCATTER_MP["match_allow_shift"] = match_allow_shift
    _SCATTER_MP["match_fallback"] = match_fallback
    _SCATTER_MP["prop_rescale_limit"] = prop_rescale_limit
    _SCATTER_MP["apply_occ"] = apply_occ
    _SCATTER_MP["l_cap_strategy"] = l_cap_strategy
    _SCATTER_MP["density_rmax"] = density_rmax
    _SCATTER_MP["partial_wave_tol"] = partial_wave_tol
    _SCATTER_MP["l_max_soft"] = l_max_soft
    _SCATTER_MP["free_completion"] = free_completion


def _scatter_worker(e_val: float) -> tuple[float, np.ndarray, np.ndarray]:
    n_e, delta_vec = _scattering_density_and_phase(
        _SCATTER_MP["v_eff"],
        _SCATTER_MP["r"],
        _SCATTER_MP["mu"],
        _SCATTER_MP["temperature"],
        float(e_val),
        _SCATTER_MP["l_max"],
        _SCATTER_MP["grid_kind"],
        _SCATTER_MP["grid_step"],
        _SCATTER_MP["l_pad"],
        _SCATTER_MP["match_fraction"],
        _SCATTER_MP["match_slice"],
        _SCATTER_MP["match_r_cut"],
        _SCATTER_MP.get("match_fraction_mode", "r"),
        _SCATTER_MP.get("match_width", None),
        _SCATTER_MP["match_kr_min"],
        _SCATTER_MP["match_v_tol"],
        _SCATTER_MP["match_min_points"],
        _SCATTER_MP["match_asymptotic"],
        _SCATTER_MP["match_coulomb_tol"],
        _SCATTER_MP["match_allow_shift"],
        _SCATTER_MP["match_fallback"],
        _SCATTER_MP["prop_rescale_limit"],
        apply_occ=_SCATTER_MP.get("apply_occ", True),
        l_cap_strategy=_SCATTER_MP.get("l_cap_strategy", "match"),
        numerov_geom=_SCATTER_MP.get("numerov_geom", None),
        density_rmax=_SCATTER_MP.get("density_rmax"),
        partial_wave_tol=_SCATTER_MP.get("partial_wave_tol", 1e-7),
        l_max_soft=_SCATTER_MP.get("l_max_soft"),
        free_completion=_SCATTER_MP.get("free_completion", False),
    )
    return float(e_val), n_e, delta_vec


def _scatter_energy_chunk(energies: list[float]) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Evaluate already selected global nodes; never choose a local mesh."""
    return [_scatter_worker(energy) for energy in energies]


def continuum_density_scattering(v_eff: np.ndarray,
                                 r: np.ndarray,
                                 mu: float,
                                 temperature: float,
                                 e_grid: np.ndarray,
                                 l_max: int,
                                 grid_kind: str = "sqrt",
                                 grid_step: float | None = None,
                                 l_pad: int = 2,
                                 match_fraction: float = 0.2,
                                 match_slice: tuple[int, int] | None = None,
                                 match_r_cut: float | None = None,
                                 match_fraction_mode: str = "r",
                                 match_width: float | None = None,
                                 match_kr_min: float | None = 4.0,
                                 match_v_tol: float | None = 1e-4,
                                 match_min_points: int = 12,
                                 match_asymptotic: str = "auto",
                                 match_coulomb_tol: float = 0.1,
                                 match_allow_shift: bool = True,
                                 match_fallback: str = "free",
                                 prop_rescale_limit: float | None = 1e6,
                                 l_cap_strategy: str = "match",
                                 energy_cache: dict[float, tuple[np.ndarray, np.ndarray]] | None = None,
                                 n_jobs: int | None = None,
                                 apply_occ: bool = True,
                                 l_max_soft: int | None = None,
                                 partial_wave_tol: float = 1e-7,
                                 free_completion: bool = False,
                                 origin_points: int = 0,
                                 nuclear_charge: float | None = None) -> np.ndarray:
    """
    Continuum density using Numerov scattering solutions in V_eff(r).

    Inputs
    ------
    v_eff, r : ndarray
        Effective potential and radial grid.
    mu, temperature : float
        Chemical potential and temperature (Ha).
    e_grid : ndarray
        Energy grid for the A3 integral.
    l_max : int
        Partial-wave cutoff (l=0..l_max).
    free_completion : bool, optional
        Add the omitted free angular density at the accepted cutoff. The
        default is False. No interacting high-l or high-energy tail is added.

    Notes
    -----
    energy_cache can be supplied to reuse (n_e, delta) evaluations across
    repeated calls with the same V_eff, energy grid, occupation and completion
    setting. A different completion setting requires a new cache.
    l_cap_strategy controls the energy-dependent partial-wave cutoff
    ("match" default, see _compute_l_cap).
    l_max_soft is an optional trial limit for automatic angular selection;
    failed density/transport remainder checks restore the original range.
    """
    free_completion = _validate_free_completion(free_completion)
    origin_points = validate_origin_points(origin_points)
    _validate_completion_cache(
        energy_cache, free_completion, origin_points, nuclear_charge
    )
    r = np.asarray(r)
    v_eff = np.asarray(v_eff)
    e_grid = np.asarray(e_grid)
    if grid_kind != "sqrt":
        raise ValueError("continuum_density_scattering supports only grid_kind='sqrt'.")
    if grid_step is None:
        grid_step = float(np.sqrt(r[1]) - np.sqrt(r[0]))

    # Allocate per-energy density contributions.
    n_e_r = np.zeros((e_grid.size, r.size), dtype=float)
    cache = energy_cache if energy_cache is not None else {}
    numerov_geom = _prepare_numerov_geometry(r, v_eff, origin_points, nuclear_charge)
    # Parallel branch: distribute energies across processes.
    if n_jobs is not None and int(n_jobs) > 1:
        if cache:
            warnings.warn("energy_cache ignored when n_jobs>1 for continuum scattering.")
        ctx = mp.get_context("fork")
        with ctx.Pool(
            processes=int(n_jobs),
            initializer=_init_scatter_worker,
            initargs=(
                v_eff,
                r,
                mu,
                temperature,
                l_max,
                grid_kind,
                grid_step,
                l_pad,
                match_fraction,
                match_slice,
                match_r_cut,
                match_fraction_mode,
                match_width,
                match_kr_min,
                match_v_tol,
                match_min_points,
                match_asymptotic,
                match_coulomb_tol,
                match_allow_shift,
                match_fallback,
                prop_rescale_limit,
                apply_occ,
                l_cap_strategy,
                None,
                partial_wave_tol,
                l_max_soft,
                free_completion,
                origin_points,
                nuclear_charge,
            ),
        ) as pool:
            results = pool.map(_scatter_worker, [float(e) for e in e_grid])
        # Collect per-energy densities.
        for i, (e_val, n_e, delta_vec) in enumerate(results):
            n_e_r[i] = n_e
            cache[e_val] = _energy_result(
                n_e, delta_vec, free_completion, origin_points, nuclear_charge)
    else:
        # Serial branch with optional cache reuse.
        for i, e in enumerate(e_grid):
            e_val = float(e)
            if e_val in cache:
                cached = cache[e_val]
                n_e_r[i] = cached[0] if isinstance(cached, tuple) else cached
                continue
            n_e, delta_vec = _scattering_density_and_phase(
                v_eff,
                r,
                mu,
                temperature,
                e_val,
                l_max,
                grid_kind,
                grid_step,
                l_pad,
                match_fraction,
                match_slice,
                match_r_cut,
                match_fraction_mode,
                match_width,
                match_kr_min,
                match_v_tol,
                match_min_points,
                match_asymptotic,
                match_coulomb_tol,
                match_allow_shift,
                match_fallback,
                prop_rescale_limit,
                apply_occ=apply_occ,
                l_cap_strategy=l_cap_strategy,
                numerov_geom=numerov_geom,
                l_max_soft=l_max_soft,
                partial_wave_tol=partial_wave_tol,
                free_completion=free_completion,
                origin_points=origin_points, nuclear_charge=nuclear_charge,
            )
            cache[e_val] = _energy_result(
                n_e, delta_vec, free_completion, origin_points, nuclear_charge)
            n_e_r[i] = n_e

    # Energy integration (A3) to get n_cont(r).
    n_r = _trapz(n_e_r, e_grid, axis=0)
    return n_r


def continuum_density_scattering_adaptive(v_eff: np.ndarray,
                                          r: np.ndarray,
                                          mu: float,
                                          temperature: float,
                                          e_min: float,
                                          e_max: float,
                                          l_max: int,
                                          grid_kind: str = "sqrt",
                                          grid_step: float | None = None,
                                          l_pad: int = 2,
                                          match_fraction: float = 0.2,
                                          match_slice: tuple[int, int] | None = None,
                                          match_r_cut: float | None = None,
                                          match_fraction_mode: str = "r",
                                          match_width: float | None = None,
                                          match_kr_min: float | None = 4.0,
                                          match_v_tol: float | None = 1e-4,
                                          match_min_points: int = 12,
                                          match_asymptotic: str = "auto",
                                          match_coulomb_tol: float = 0.1,
                                          match_allow_shift: bool = True,
                                          match_fallback: str = "free",
                                          prop_rescale_limit: float | None = 1e6,
                                          l_cap_strategy: str = "match",
                                          e_tol: float = 1e-3,
                                          e_max_depth: int = 10,
                                          e_min_width: float = 1e-4,
                                          n_e_base: int = 8,
                                          e_base_grid: str = "linear",
                                          near_zero_log_grid: bool = True,
                                          near_zero_log_points_per_decade: int = 4,
                                          near_zero_log_max_nodes: int = 24,
                                          near_zero_log_max_energy: float | None = 1.0e-2,
                                          resonance_tol: float | None = None,
                                          resonance_r_fractions: tuple[float, ...] | None = (0.25, 0.5, 0.75),
                                          resonance_floor: float = 1e-8,
                                          delta_tol: float | None = np.pi / 2.0,
                                          delta_mode: str = "max",
                                          adaptive_mode: str = "simpson",
                                          bisection_max_depth: int | None = None,
                                          resonance_window_factor: float = 12.0,
                                          resonance_window_min: float | None = None,
                                          resonance_window_max: float | None = None,
                                          resonance_max_windows: int | None = None,
                                          energy_cache: dict[float, tuple[np.ndarray, np.ndarray]] | None = None,
                                          n_jobs: int | None = None,
                                          adaptive_parallel_mode: str = "batch",
                                          adaptive_shards: int | None = None,
                                          adaptive_shard_policy: str = "egrid",
                                          apply_occ: bool = True,
                                          collect_perf: bool = False,
                                          resonance_theta_l_min: int = 1,
                                          resonance_theta_probe_count: int = 1,
                                          resonance_theta_scan_depth: int = 3,
                                          resonance_theta_scout_max_extra_nodes: int | None = 128,
                                          resonance_theta_root_tol: float | None = None,
                                          resonance_theta_sharpness_min: float = 2.0,
                                          resonance_theta_max_roots: int | None = None,
                                          resonance_theta_refine_depth: int | None = None,
                                          density_rmax: float | None = None,
                                          partial_wave_tol: float = 1e-7,
                                          l_max_soft: int | None = None,
                                          _density_only: bool = False,
                                          free_completion: bool = False,
                                          origin_points: int = 0,
                                          nuclear_charge: float | None = None,
                                          *,
                                          resonance_search: bool = False,
                                          resonance_radius: float | None = None,
                                          _resonance_ws_weights=None
) -> tuple[np.ndarray, dict]:
    """
    Adaptive energy integration for scattering continuum using Simpson refinement.

    Notes
    -----
    free_completion=False retains the native partial-wave sum. True adds the
    analytic free remainder after all angular checks, at the same energy
    nodes and accepted angular range. It preserves phases, matching and B3
    policy. It supplies neither omitted interacting channels nor an energy
    tail (Starrett and Saumon 2014, Eq. A3; DLMF 10.60.12 and 10.51.1).
    Caller caches must retain the same potential, grid, occupation and
    completion setting; mixed completion settings are rejected.

    adaptive_mode selects the refinement strategy:
    - "simpson": recursive Simpson refinement using error + resonance/delta flags.
    - "bisection": use phase-shift bisection to locate resonance windows, then
      apply local Simpson refinement only inside those windows.
    - "phase-root" (alias "theta-scout"): explicitly scout the
      sign-invariant S-matrix function
      ``T_l=sin(2 delta_l)`` for ``l>=resonance_theta_l_min``.  Bracketed
      zeros are located with Brent's method and eight-point Gauss panels
      resolve their windows and smooth gaps. Sampled density maxima supplement
      phase brackets hidden by a background phase. This is a non-relativistic guard
      inspired by, but not mathematically identical to, the relativistic
      supplementary resonance detector of Wilson et al., JQSRT 99, 658-679
      (2006), Sec. 6.  The default "simpson" path is unchanged.
      The base/probe nodes are supplemented by a bounded dyadic scan.  Its
      reported maximum spacing is a resolution diagnostic, not a guarantee
      for features narrower than that spacing.
    e_base_grid controls how the initial base nodes are distributed:
    - "linear": uniform in energy E.
    - "sqrt": uniform in sqrt(E), producing denser low-energy sampling.
    near_zero_log_grid adds a few logarithmic anchors between e_min and the
    first ordinary base node.  It protects l=0 threshold quadrature without
    classifying an s-wave threshold crossing as a shape resonance.

    resonance_search selects the pocket-screened method. It retains
    ordinary Simpson background quadrature, verifies phase-based peak hints
    only in l>=1 trapping pockets, and replaces confirmed windows with checked
    Gauss4/8 quadrature of actual spectra. The caller enables it only for full.
    resonance_radius (bohr) limits the density projection used to recognize a
    broad near-threshold peak; it does not truncate propagation or integration.
    An unresolved confirmed window raises RuntimeError at its refinement limit.

    energy_cache can be supplied to reuse (n_e, delta) evaluations across
    repeated calls with the same V_eff and energy bounds.
    The private density-only path may omit phase-root searches for a literal
    zero potential: the regular free solution has delta_l=0 and no shape
    resonance (:cite:`StarrettSaumon2014`, Appendix A). Numerical zero-phase
    crossings are not physical poles. This does not approximate a weak V,
    change density quadrature, or apply to callers needing transport phases.
    Without a caller cache, serial phase-root probes may compute only the
    requested channel after the original angular-acceptance checks. Partial
    phases live in a separate call-local cache; density nodes are always full
    evaluations. Root brackets, callbacks, tolerances and classifiers remain
    unchanged. The parallel/transport-cache paths keep full evaluations.
    density_rmax optionally limits required density accuracy, not propagation
    or matching. The caller must replace the outer raw density with B3.
    l_max_soft is a trial limit: failed density/transport remainder checks
    increase it automatically. These checks are not a global error bound.
    l_cap_strategy controls the energy-dependent partial-wave cutoff
    ("match" default, see _compute_l_cap).
    match_fraction_mode controls whether match_fraction is interpreted in
    index-space ("index", default) or physical radius ("r").
    n_jobs enables parallel evaluation of energy points in the adaptive
    refinement loops (batching interval midpoints per iteration).
    adaptive_parallel_mode controls adaptive parallel policy when n_jobs>1:
    - "batch": current midpoint-batch parallel refinement (default).
    - "shard": dispatch chunks of the same globally selected energy nodes.
      The parent owns the adaptive mesh and resonance windows in both modes;
      workers never restart quadrature on private energy sub-intervals.
    adaptive_shards limits the number of chunks per evaluation batch, not the
    base-node budget. adaptive_shard_policy="egrid" balances node counts;
    "cost" balances approximate continuum work using l_cap(E). Neither policy
    inserts, moves, or removes energy nodes.
    """
    free_completion = _validate_free_completion(free_completion)
    origin_points = validate_origin_points(origin_points)
    _validate_completion_cache(
        energy_cache, free_completion, origin_points, nuclear_charge
    )
    r = np.asarray(r)
    v_eff = np.asarray(v_eff)
    if not 0 < partial_wave_tol < 1:
        raise ValueError("partial_wave_tol must be between zero and one.")
    density_end = r.size
    if density_rmax is not None:
        if not np.isfinite(density_rmax) or density_rmax < r[0]:
            raise ValueError("density_rmax must be finite and within the radial domain.")
        density_end = min(r.size, int(np.searchsorted(r, density_rmax, side="right")) + 1)
    if grid_kind != "sqrt":
        raise ValueError("continuum_density_scattering_adaptive supports only grid_kind='sqrt'.")
    if grid_step is None:
        grid_step = float(np.sqrt(r[1]) - np.sqrt(r[0]))

    adaptive_mode = str(adaptive_mode).lower().strip()
    resonance_search = resonance_search and adaptive_mode == "simpson"
    if resonance_search:
        delta_tol = None
        resonance_tol = None
    use_bisection = adaptive_mode in ("bisection", "bisection_simpson", "bisection-local")
    use_theta_detector = adaptive_mode in ("phase-root", "theta-scout", "theta-local")
    delta_tol_local = None if (use_bisection or use_theta_detector) else delta_tol

    theta_l_min = max(int(resonance_theta_l_min), 0)
    theta_probe_count = max(int(resonance_theta_probe_count), 0)
    theta_scan_depth = max(int(resonance_theta_scan_depth), 0)
    theta_scout_max_extra_nodes = (
        None
        if resonance_theta_scout_max_extra_nodes is None
        else max(int(resonance_theta_scout_max_extra_nodes), 0)
    )
    theta_sharpness_min = max(float(resonance_theta_sharpness_min), 0.0)
    theta_root_tol = resonance_theta_root_tol
    theta_refine_depth = resonance_theta_refine_depth
    near_zero_enabled = bool(near_zero_log_grid)
    near_zero_points_per_decade = max(int(near_zero_log_points_per_decade), 0)
    near_zero_max_nodes = max(int(near_zero_log_max_nodes), 0)
    near_zero_max_energy = (
        None
        if near_zero_log_max_energy is None
        else max(float(near_zero_log_max_energy), 0.0)
    )

    cache = energy_cache if energy_cache is not None else {}
    phase_cache: dict[tuple[float, int], np.ndarray] = {}
    n_phase_eval = 0
    phase_cache_hits = 0
    cache_init = len(cache)
    max_depth = 0
    resonance_hits = 0
    delta_hits = 0
    theta_candidates = 0
    theta_rejected = 0
    theta_root_evals = 0
    theta_roots: list[dict[str, float | int]] = []
    theta_root_clusters: list[dict] = []
    theta_scout_base_node_count = 0
    theta_scout_node_count = 0
    theta_scout_extra_node_count = 0
    theta_scout_completed_depth = 0
    theta_scout_budget_exhausted = False
    theta_scout_min_spacing: float | None = None
    theta_scout_max_spacing: float | None = None
    theta_density_peak_candidates = 0
    theta_density_peak_evals = 0
    theta_density_peak_unresolved = 0
    theta_density_peak_energies: list[float] = []
    near_zero_anchors: set[float] = set()
    cache_hits = 0
    n_eval_new = 0
    use_parallel = n_jobs is not None and int(n_jobs) > 1
    use_phase_channel = bool(_density_only and energy_cache is None and not use_parallel)
    if use_parallel:
        n_jobs = int(n_jobs)
    # Potential-dependent factors belong to this integration, not individual
    # energies or a later SCF iterate. Workers already prepare their own once.
    numerov_geom = _prepare_numerov_geometry(r, v_eff, origin_points, nuclear_charge)
    # Every energy and phase-error panel sees this same frozen potential.
    # Only the kr constraint depends on energy; do not repeat tail statistics.
    match_radius = None
    if r.size and str(l_cap_strategy).lower() not in ("none", "lmax", "full", "rmax", "global"):
        match_radius = _matching_l_cap_radius(
            r, match_slice, match_r_cut, match_fraction, match_fraction_mode,
            match_width, match_min_points, match_v_tol, v_eff,
        )
    # Numerov may sanitize the origin or convert non-float64 inputs. In that
    # case retain its original cap calculation on the converted wave grid;
    # the phase scout below historically uses the caller's unconverted grid.
    reuse_wave_cap = (numerov_geom is not None and r.dtype == np.dtype(float)
                      and v_eff.dtype == np.dtype(float) and r.size > 0 and r[0] > 0.0)
    t_wall = time.perf_counter() if bool(collect_perf) else 0.0
    perf_accum = _init_scatter_perf_accum() if bool(collect_perf) and not use_parallel else None
    pool = None
    # The Wilson-inspired phase-root mode resolves explicit resonance windows
    # while retaining adaptive integration in the smooth gaps,
    # so it can safely use a smaller local minimum width/deeper recursion than
    # the ordinary global Simpson path.
    refine_min_width = float(e_min_width)
    refine_depth_limit = int(e_max_depth)
    parallel_mode_requested = str(adaptive_parallel_mode).lower().strip()
    parallel_mode = parallel_mode_requested
    if parallel_mode not in ("batch", "shard"):
        raise ValueError(
            f"adaptive_parallel_mode must be 'batch' or 'shard', got '{adaptive_parallel_mode}'."
        )
    # Retain this diagnostic key for old consumers. Shards now share the same
    # global root scout, so a mode override is no longer needed.
    theta_shard_mode_forced_batch = False
    shard_policy = str(adaptive_shard_policy).lower().strip()
    if shard_policy not in ("egrid", "cost"):
        raise ValueError(
            f"adaptive_shard_policy must be 'egrid' or 'cost', got '{adaptive_shard_policy}'."
        )

    def _build_base_nodes(e_lo: float, e_hi: float, n_base: int, mode: str) -> np.ndarray:
        """
        Build initial adaptive nodes on [e_lo, e_hi].

        This only affects the starting mesh; subsequent refinement still follows
        the same error/resonance/delta criteria.
        """
        n_use = max(int(n_base), 2)
        mode_l = str(mode).lower().strip()
        if mode_l in ("linear", "lin"):
            return np.linspace(e_lo, e_hi, n_use)
        if mode_l in ("sqrt", "root", "sqrt_e"):
            s_lo = np.sqrt(max(float(e_lo), 0.0))
            s_hi = np.sqrt(max(float(e_hi), 0.0))
            s_nodes = np.linspace(s_lo, s_hi, n_use)
            e_nodes = s_nodes * s_nodes
            e_nodes[0] = float(e_lo)
            e_nodes[-1] = float(e_hi)
            return e_nodes
        raise ValueError(
            f"Unsupported e_base_grid='{mode}'. Expected 'linear' or 'sqrt'."
        )

    def _build_integration_nodes(e_lo: float, e_hi: float, n_base: int, mode: str) -> np.ndarray:
        """Build base nodes and resolve the otherwise-wide threshold panel.

        The centrifugal-barrier resonance scout intentionally starts at l=1.
        Near-threshold s-wave structure is instead exposed to the ordinary
        error-controlled quadrature by inserting a small logarithmic mesh in
        the first energy panel.  See Starrett and Saumon, *High Energy Density
        Physics* (2014), Appendix B, and their cited Wilson et al. algorithm
        for the need for adaptive continuum energy meshes.  This logarithmic
        guard is a numerical implementation detail of that requirement, not
        an additional physical resonance model.
        """
        base = _build_base_nodes(e_lo, e_hi, n_base, mode)
        if (
            not near_zero_enabled
            or near_zero_points_per_decade <= 0
            or near_zero_max_nodes <= 0
            or base.size < 2
            or e_lo <= 0.0
        ):
            return base

        first = float(base[1])
        upper = first
        if near_zero_max_energy is not None:
            if float(e_lo) >= near_zero_max_energy:
                return base
            upper = min(upper, near_zero_max_energy)
        ratio = upper / float(e_lo)
        if (not np.isfinite(ratio)) or ratio <= 1.0 + 16.0 * np.finfo(float).eps:
            return base

        decades = max(float(np.log10(ratio)), 0.0)
        n_log_segments = min(
            near_zero_max_nodes,
            max(1, int(np.ceil(near_zero_points_per_decade * decades))),
        )
        log_nodes = np.geomspace(float(e_lo), upper, n_log_segments + 1)[1:]
        merged = np.unique(np.concatenate((base, log_nodes))).astype(float)
        base_set = set(float(val) for val in base)
        for val in merged:
            val_f = float(val)
            if val_f not in base_set:
                near_zero_anchors.add(val_f)
        return merged

    def _estimate_energy_cost(e_val: float) -> float:
        """
        Estimate the cost per energy when distributing work across processes.

        The dominant cost is the partial-wave loop, so use the current
        energy-dependent l_cap(E) estimate as the primary proxy.
        """
        l_cap_est = _compute_l_cap(
            float(e_val),
            l_max,
            r,
            l_pad,
            match_slice,
            match_r_cut,
            match_fraction,
            match_fraction_mode,
            match_width,
            match_min_points,
            match_kr_min,
            match_v_tol,
            v_eff,
            l_cap_strategy,
            _match_radius=match_radius,
            partial_wave_tol=partial_wave_tol,
        )
        return float(max(int(l_cap_est) + 1, 1))


    probe_idx = None
    if resonance_tol is not None and resonance_tol > 0.0:
        if resonance_r_fractions is None:
            resonance_r_fractions = (0.25, 0.5, 0.75)
        idxs = []
        for frac in resonance_r_fractions:
            idx = int(round(frac * (density_end - 1)))
            idxs.append(min(max(idx, 0), density_end - 1))
        probe_idx = np.unique(np.array(idxs, dtype=int))

    def eval_energy(e: float, phase_channel: int | None = None) -> tuple[np.ndarray | None, np.ndarray]:
        """
        Evaluate scattering density and phase shifts at energy e with caching.
        """
        nonlocal cache_hits
        nonlocal n_eval_new
        nonlocal n_phase_eval
        if e in cache:
            cache_hits += 1
            return cache[e]
        n_e, delta_vec = _scattering_density_and_phase(
            v_eff,
            r,
            mu,
            temperature,
            e,
            l_max,
            grid_kind,
            grid_step,
            l_pad,
            match_fraction,
            match_slice,
            match_r_cut,
            match_fraction_mode,
            match_width,
            match_kr_min,
            match_v_tol,
            match_min_points,
            match_asymptotic,
            match_coulomb_tol,
            match_allow_shift,
            match_fallback,
            prop_rescale_limit,
            apply_occ=apply_occ,
            l_cap_strategy=l_cap_strategy,
            perf_accum=perf_accum,
            numerov_geom=numerov_geom,
            density_rmax=density_rmax,
            partial_wave_tol=partial_wave_tol,
            l_max_soft=l_max_soft,
            _matching_l_cap=active_l_cap(e) if reuse_wave_cap else None,
            **({"_phase_channel": phase_channel} if phase_channel is not None else {}),
            free_completion=free_completion,
            origin_points=origin_points, nuclear_charge=nuclear_charge,
        )
        if n_e is None:
            # Only the requested phase is valid. Never make this appear to be
            # a complete basis to quadrature, angular checks, or gamma.
            phase_cache[(e, phase_channel)] = delta_vec
            n_phase_eval += 1
        else:
            cache[e] = _energy_result(
                n_e, delta_vec, free_completion, origin_points, nuclear_charge)
            n_eval_new += 1
        return n_e, delta_vec

    channel_dos = None

    def eval_energy_batch(energies: list[float] | np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Evaluate a batch of energies, optionally in parallel, with caching.
        """
        nonlocal cache_hits
        nonlocal n_eval_new
        e_list = [float(e) for e in energies]
        if not e_list:
            return []

        # Count cache hits by unique new evaluations.
        cache_before = set(cache.keys())
        missing = [e for e in e_list if e not in cache_before]
        missing_unique = sorted(set(missing))

        if missing_unique:
            if pool is None:
                # Serial fallback.
                for e_val in missing_unique:
                    n_e, delta_vec = _scattering_density_and_phase(
                        v_eff,
                        r,
                        mu,
                        temperature,
                        e_val,
                        l_max,
                        grid_kind,
                        grid_step,
                        l_pad,
                        match_fraction,
                        match_slice,
                        match_r_cut,
                        match_fraction_mode,
                        match_width,
                        match_kr_min,
                        match_v_tol,
                        match_min_points,
                        match_asymptotic,
                        match_coulomb_tol,
                        match_allow_shift,
                        match_fallback,
                        prop_rescale_limit,
                        **(
                            {"_channel_dos": channel_dos}
                            if channel_dos is not None
                            else {}
                        ),
                        apply_occ=apply_occ,
                        l_cap_strategy=l_cap_strategy,
                        perf_accum=perf_accum,
                        numerov_geom=numerov_geom,
                        density_rmax=density_rmax,
                        partial_wave_tol=partial_wave_tol,
                        l_max_soft=l_max_soft,
                        _matching_l_cap=active_l_cap(e_val) if reuse_wave_cap else None,
                        free_completion=free_completion,
                        origin_points=origin_points, nuclear_charge=nuclear_charge,
                    )
                    cache[e_val] = _energy_result(
                        n_e, delta_vec, free_completion, origin_points, nuclear_charge)
                n_eval_new += len(missing_unique)
            else:
                if parallel_mode == "shard":
                    count = min(
                        len(missing_unique),
                        max(1, int(adaptive_shards or n_jobs)),
                    )
                    if shard_policy == "cost":
                        costs = np.array([_estimate_energy_cost(e) for e in missing_unique])
                        cumulative = np.cumsum(costs)
                        cuts = np.unique(np.searchsorted(
                            cumulative, np.linspace(0.0, cumulative[-1], count + 1)[1:-1]
                        ) + 1)
                        chunks = np.split(np.asarray(missing_unique), cuts)
                    else:
                        chunks = np.array_split(np.asarray(missing_unique), count)
                    tasks = [chunk.tolist() for chunk in chunks if chunk.size]
                    results = [
                        item for chunk in pool.map(_scatter_energy_chunk, tasks)
                        for item in chunk
                    ]
                else:
                    results = pool.map(_scatter_worker, missing_unique)
                for e_val, n_e, delta_vec in results:
                    cache[e_val] = _energy_result(
                        n_e, delta_vec, free_completion, origin_points, nuclear_charge)
                n_eval_new += len(missing_unique)

        cache_hits += max(len(e_list) - len(missing_unique), 0)
        return [cache[e] for e in e_list]

    def eval_energy_single(e: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Helper to evaluate a single energy using the batch path if parallel.
        """
        if use_parallel:
            return eval_energy_batch([e])[0]
        return eval_energy(e)

    def delta_metric(d0: np.ndarray, d1: np.ndarray) -> float:
        """
        Compute a phase-shift change metric for resonance detection.
        """
        # The regular wave has an arbitrary sign: delta and delta+pi are
        # identical scattering states. Do not refine a mesh on that sign.
        change = 0.5 * np.angle(np.exp(2j * (d1 - d0)))
        if delta_mode == "sum":
            return float(abs(np.sum(change)))
        if delta_mode == "weighted":
            weights = 2.0 * np.arange(d0.size) + 1.0
            return float(abs(np.sum(weights * change)))
        return float(np.max(np.abs(change)))

    def active_l_cap(e_val: float) -> int:
        """Return the channels that are genuinely evaluated at one energy."""
        return _compute_l_cap(
            float(e_val),
            l_max,
            r,
            l_pad,
            match_slice,
            match_r_cut,
            match_fraction,
            match_fraction_mode,
            match_width,
            match_min_points,
            match_kr_min,
            match_v_tol,
            v_eff,
            l_cap_strategy,
            _match_radius=match_radius,
            partial_wave_tol=partial_wave_tol,
        )

    def phase_at(e_val: float, l_val: int) -> np.ndarray:
        """Return phases with at least channel l_val valid, scoped to this V."""
        nonlocal phase_cache_hits
        if not use_phase_channel or e_val in cache:
            return eval_energy_single(float(e_val))[1]
        key = (float(e_val), int(l_val))
        if key in phase_cache:
            phase_cache_hits += 1
            return phase_cache[key]
        return eval_energy(float(e_val), phase_channel=int(l_val))[1]

    def theta_value(e_val: float, l_val: int) -> float:
        """Evaluate one normalised regular matching coefficient."""
        nonlocal theta_root_evals
        d_val = phase_at(float(e_val), int(l_val))
        theta_root_evals += 1
        return float(phase_root_resonance_scout(d_val)[int(l_val)])

    def locate_theta_roots(
        scout_nodes: np.ndarray,
        scout_deltas: list[np.ndarray],
        scale_nodes: np.ndarray | None = None,
    ) -> list[dict[str, float | int]]:
        """Locate bracketed sign-invariant resonance roots.

        The regular/irregular fit coefficients are smooth even when the
        energy-normalised interior density is too narrow for a quadrature
        estimator to notice.  Looking for the ``sin(2 delta_l)=0`` crossing
        with ``cos(2 delta_l)<0`` is therefore an independent guard against
        false quadrature convergence,
        following Wilson et al. (2006), Sec. 6.
        """
        nonlocal theta_candidates
        nonlocal theta_rejected

        nodes = np.asarray(scout_nodes, dtype=float)
        scales = (nodes if scale_nodes is None
                  else np.asarray(scale_nodes, dtype=float))
        if nodes.size < 2:
            return []
        theta_rows = [phase_root_resonance_scout(d) for d in scout_deltas]
        roots_local: list[dict[str, float | int]] = []
        root_tol_local = float(theta_root_tol)

        for idx in range(nodes.size - 1):
            ea = float(nodes[idx])
            eb = float(nodes[idx + 1])
            if eb <= ea:
                continue
            # Do not interpret the artificial delta=0 entries above an
            # energy-dependent l cap as matching coefficients.  Requiring the
            # channel at both ends also avoids roots created by a moving cap.
            cap = min(active_l_cap(ea), active_l_cap(eb))
            if cap < theta_l_min:
                continue
            for l_val in range(theta_l_min, cap + 1):
                ta = float(theta_rows[idx][l_val])
                tb = float(theta_rows[idx + 1][l_val])
                if not (np.isfinite(ta) and np.isfinite(tb)):
                    continue
                if ta == 0.0:
                    e_root = ea
                elif tb == 0.0:
                    e_root = eb
                elif ta * tb < 0.0:
                    theta_candidates += 1
                    try:
                        e_root = float(
                            brentq(
                                lambda e_trial: theta_value(e_trial, l_val),
                                ea,
                                eb,
                                xtol=root_tol_local,
                                rtol=4.0 * np.finfo(float).eps,
                                maxiter=100,
                            )
                        )
                    except (ValueError, RuntimeError):
                        theta_rejected += 1
                        continue
                else:
                    continue

                # ``sin(2 delta)`` also vanishes at delta=0 (mod pi).  Only
                # the negative real part of the S matrix identifies the
                # irregular, resonance-centred crossing.  This check also
                # rejects a numerical pi branch change of the arbitrary-sign
                # regular solution, which used to look like a false root to
                # the non-invariant cos(delta) scout.
                delta_root = phase_at(float(e_root), l_val)
                if np.cos(2.0 * float(delta_root[l_val])) >= 0.0:
                    theta_rejected += 1
                    continue

                # Estimate the local energy scale from Theta'(E_r).  For a
                # Breit-Wigner phase (Texier 2002, Eq. 17), |Theta'|=2/HWHM
                # at the centre when the background phase is constant. The
                # existing 1/|Theta'| window scale is therefore half its HWHM.
                # A finite probe that overestimates an
                # ultra-narrow width is safe: it merely carves a wider panel.
                # Supplementary peak samples narrow a root bracket, not the
                # original scale against which a crossing is judged sharp.
                panel_width = eb - ea
                if scale_nodes is not None:
                    scale_index = int(np.clip(
                        np.searchsorted(scales, e_root, side="right") - 1,
                        0, scales.size - 2,
                    ))
                    panel_width = float(scales[scale_index + 1] - scales[scale_index])
                h_probe = max(8.0 * root_tol_local, 0.05 * panel_width)
                slope = np.nan
                previous_slope = np.nan
                # A single panel-scale secant can overestimate an ultra-narrow
                # resonance width by orders of magnitude.  Halve the probe
                # until the local derivative stabilizes. Resolving a narrow crossing
                # here limits the energy range for the density quadrature.
                for _ in range(18):
                    e_left = max(ea, e_root - h_probe)
                    e_right = min(eb, e_root + h_probe)
                    if e_right <= e_left:
                        break
                    t_left = theta_value(e_left, l_val)
                    t_right = theta_value(e_right, l_val)
                    slope = abs((t_right - t_left) / (e_right - e_left))
                    if np.isfinite(previous_slope) and np.isfinite(slope):
                        rel_change = abs(slope - previous_slope) / max(
                            slope,
                            np.finfo(float).tiny,
                        )
                        if rel_change <= 0.03:
                            break
                    if h_probe <= 16.0 * root_tol_local:
                        break
                    previous_slope = slope
                    h_probe = max(0.5 * h_probe, 8.0 * root_tol_local)
                sharpness = slope * panel_width
                if (not np.isfinite(slope)) or sharpness <= theta_sharpness_min:
                    theta_rejected += 1
                    continue
                width_est = 1.0 / max(slope, np.finfo(float).tiny)
                roots_local.append(
                    {
                        "energy": float(e_root),
                        "l": int(l_val),
                        "theta_slope": float(slope),
                        "theta_sharpness": float(sharpness),
                        "width_est": float(width_est),
                        "bracket_lo": float(ea),
                        "bracket_hi": float(eb),
                    }
                )

        # A root on a scout-node boundary is seen from both adjacent panels.
        # Keep the sharper duplicate deterministically.
        roots_local.sort(key=lambda item: (int(item["l"]), float(item["energy"])))
        deduped: list[dict[str, float | int]] = []
        for item in roots_local:
            if (
                deduped
                and int(item["l"]) == int(deduped[-1]["l"])
                and abs(float(item["energy"]) - float(deduped[-1]["energy"]))
                <= 4.0 * root_tol_local
            ):
                if float(item["theta_slope"]) > float(deduped[-1]["theta_slope"]):
                    deduped[-1] = item
                continue
            deduped.append(item)

        if resonance_theta_max_roots is not None and len(deduped) > int(resonance_theta_max_roots):
            selected = sorted(
                deduped,
                key=lambda item: float(item["theta_slope"]),
                reverse=True,
            )[: max(int(resonance_theta_max_roots), 0)]
            theta_rejected += len(deduped) - len(selected)
            deduped = sorted(selected, key=lambda item: float(item["energy"]))
        return deduped

    def supplement_density_peaks(nodes, values, roots):
        """Expose paired phase roots hidden by a nonzero background phase.

        A sampled maximum of interior spectral weight supplies a bounded
        search interval. Its refined maximum only adds phase samples: the
        existing invariant crossing and sharpness checks still decide which
        intervals receive resonance quadrature. No line shape is fitted.
        This numerical guard cannot find a peak absent from all scouts.
        """
        nonlocal theta_density_peak_candidates
        nonlocal theta_density_peak_evals
        nonlocal theta_density_peak_unresolved

        radius = r[:density_end]
        if radius.size < 2:
            return nodes, values
        # This positive trapezoidal measure ranks peaks; it does not replace
        # the accepted radial charge integral or enter the density result.
        weights = np.zeros_like(radius)
        weights[:-1] += np.diff(radius) / 2
        weights[1:] += np.diff(radius) / 2
        weights *= radius**2

        def weight_at(energy):
            nonlocal theta_density_peak_evals
            theta_density_peak_evals += 1
            density, _ = eval_energy_single(float(energy))
            return -float(weights @ density[:density_end])

        measures = np.array([weights @ n[:density_end] for n, _ in values])
        peaks = np.flatnonzero(
            (measures[1:-1] > (1 + e_tol) * measures[:-2])
            & (measures[1:-1] > (1 + e_tol) * measures[2:])
        ) + 1
        added = []
        for index in peaks:
            if any(nodes[index-1] <= root["energy"] <= nodes[index+1]
                   for root in roots):
                continue
            theta_density_peak_candidates += 1
            result = minimize_scalar(
                weight_at, bounds=(float(nodes[index - 1]), float(nodes[index + 1])),
                method="bounded",
                options={"xatol": float(theta_root_tol), "maxiter": 32},
            )
            if not result.success:
                theta_density_peak_unresolved += 1
            added.append(float(result.x))
            theta_density_peak_energies.append(float(result.x))
        if not added:
            return nodes, values
        # Keep the original bracket scale for the sharpness test. Optimizer
        # probes are cached evaluations, not independent scout boundaries.
        merged = np.array(sorted(set(nodes) | set(added)))
        return merged, [cache[float(energy)] for energy in merged]

    quadrature_weights: dict[float, float] = {}
    quadrature_panels: list[tuple[float, float]] = []
    quadrature_gauss_panels: list[tuple[float, float]] = []

    def accept_panel(ea: float, eb: float) -> None:
        """Retain the accepted Simpson rule, not the mesh of scout evaluations.

        The SCF chemical-potential iteration reuses the A3 scattering basis
        before occupation weighting (Starrett and Saumon 2014, Eq. A3). Replacing this rule by trapezoids on all cached nodes loses
        the accuracy tested here, and gives resonance scouts unintended weight.
        """
        step = (eb - ea) / 6.0
        quadrature_panels.append((ea, eb))
        for energy, weight in ((ea, step), (0.5 * (ea + eb), 4 * step), (eb, step)):
            quadrature_weights[energy] = quadrature_weights.get(energy, 0.0) + weight

    def panel_phase_change(ea, em, eb, da, dm, db):
        # Check the path through the midpoint to retain a physical pi-wide
        # resonance. Exclude channels not evaluated at all three energies.
        end = min(active_l_cap(ea), active_l_cap(em), active_l_cap(eb)) + 1
        return delta_metric(da[:end], dm[:end]) + delta_metric(dm[:end], db[:end])

    def integrate_gauss_panel(ea, eb, depth=0):
        """Integrate a phase-root energy panel with the eight-point rule.

        Four/eight-point comparisons subdivide only this panel. Retain
        panel boundaries so an inner-mu solve can re-integrate occupation
        against exactly the same polynomial basis.
        """
        half, mid = (eb-ea)/2, (eb+ea)/2
        rules = []
        for x, w in _LOCAL_GAUSS_RULES:
            energies, weights = mid + half*x, half*w
            rows = np.stack([n for n, _ in eval_energy_batch(energies.tolist())])
            rules.append(weights @ rows)
        error = np.linalg.norm((rules[1]-rules[0])[:density_end]) / (
            np.linalg.norm(rules[1][:density_end]) + 1e-12
        )
        if (error > e_tol and depth < refine_depth_limit
                and eb-ea > refine_min_width):
            return (integrate_gauss_panel(ea, mid, depth+1)
                    + integrate_gauss_panel(mid, eb, depth+1))
        quadrature_gauss_panels.append((ea, eb))
        for energy, weight in zip(energies, weights):
            quadrature_weights[float(energy)] = float(weight)
        return rules[1]

    def integrate_resonance_panel(ea, eb, depth=0):
        """Integrate a confirmed peak panel, rejecting unresolved spectra."""
        half, mid = (eb - ea) / 2, (eb + ea) / 2
        rules = []
        for x, w in _LOCAL_GAUSS_RULES:
            energies, weights = mid + half * x, half * w
            if eb - ea < 1e8 * np.spacing(eb):
                energies, weights = narrow_panel_weights(ea, eb, energies)
            rows = np.stack([n for n, _ in eval_energy_batch(energies.tolist())])
            rules.append(weights @ rows)
        error = np.linalg.norm((rules[1] - rules[0])[:density_end]) / (
            np.linalg.norm(rules[1][:density_end]) + 1e-12
        )
        tolerance = min(e_tol, 2e-6)
        min_width = max(resonance_min_width, 16 * abs(np.spacing(mid)))
        if error > tolerance and depth < resonance_depth_limit and eb - ea > min_width:
            return integrate_resonance_panel(
                ea, mid, depth + 1
            ) + integrate_resonance_panel(mid, eb, depth + 1)
        if not np.isfinite(error) or error > tolerance:
            # Preserve the original midpoint mesh whenever it converges.
            # At the depth limit a discrete kr cutoff can still straddle a
            # panel. Try one interior cut and require both sides to pass
            # the same Gauss 4/8 test, without restarting the depth budget.
            if (
                depth == resonance_depth_limit and np.isfinite(error)
                and eb - ea > 2 * min_width
            ):
                breaks = _matching_energy_breaks(
                    numerov_geom["r"], numerov_geom["v_eff"], l_max, match_slice,
                    match_fraction, match_r_cut, match_width, match_fraction_mode,
                    match_kr_min, match_v_tol, match_min_points,
                )
                inside = breaks[(breaks > ea + min_width) & (breaks < eb - min_width)]
                if inside.size:
                    cut = float(inside[np.argmin(np.abs(inside - mid))])
                    return integrate_resonance_panel(
                        ea, cut, depth + 1
                    ) + integrate_resonance_panel(cut, eb, depth + 1)
            raise ResonanceQuadratureError(
                "Resonance quadrature did not converge on "
                f"[{ea:.17g}, {eb:.17g}] Ha: Gauss4/8 error={error:.3e}."
            )
        quadrature_gauss_panels.append((ea, eb))
        for energy, weight in zip(energies, weights):
            quadrature_weights[float(energy)] = quadrature_weights.get(
                float(energy), 0.0
            ) + float(weight)
        return rules[1]

    def integrate_interval(e0: float,
                           e1: float,
                           n0: np.ndarray,
                           n1: np.ndarray,
                           d0: np.ndarray,
                           d1: np.ndarray,
                           depth: int) -> np.ndarray:
        """
        Recursively integrate n_e(r, e) over [e0, e1] using Simpson refinement.
        """
        nonlocal max_depth
        nonlocal resonance_hits
        nonlocal delta_hits
        max_depth = max(max_depth, depth)
        em = 0.5 * (e0 + e1)
        nm, dm = eval_energy_single(em)

        trap = 0.5 * (n0 + n1) * (e1 - e0)
        simp = (e1 - e0) * (n0 + 4.0 * nm + n1) / 6.0

        diff = simp - trap
        err = np.linalg.norm(diff[:density_end]) / (np.linalg.norm(simp[:density_end]) + 1e-12)

        resonance_flag = False
        if probe_idx is not None:
            n0p = n0[probe_idx]
            n1p = n1[probe_idx]
            nmp = nm[probe_idx]
            curvature = np.max(np.abs(n0p - 2.0 * nmp + n1p) / (np.abs(nmp) + resonance_floor))
            if curvature > resonance_tol:
                resonance_flag = True
                resonance_hits += 1

        delta_flag = False
        if delta_tol_local is not None and np.isfinite(delta_tol_local):
            delta_diff = panel_phase_change(e0, em, e1, d0, dm, d1)
            if delta_diff > float(delta_tol_local):
                delta_flag = True
                delta_hits += 1

        if (
            (err > e_tol or resonance_flag or delta_flag)
            and depth < refine_depth_limit
            and (e1 - e0) > refine_min_width
        ):
            left = integrate_interval(e0, em, n0, nm, d0, dm, depth + 1)
            right = integrate_interval(em, e1, nm, n1, dm, d1, depth + 1)
            return left + right
        accept_panel(e0, e1)
        return simp

    def integrate_intervals_parallel(intervals: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]
                                     ) -> np.ndarray:
        """
        Parallel-friendly adaptive refinement over a list of intervals.

        The algorithm processes intervals in batches, evaluates all midpoints
        at once (optionally in parallel), and refines/accepts each interval.
        """
        nonlocal max_depth
        nonlocal resonance_hits
        nonlocal delta_hits

        n_r_local = np.zeros_like(r, dtype=float)
        stack = list(intervals)
        batch_size = max(int(n_jobs or 1) * 4, 8)

        while stack:
            batch = stack[:batch_size]
            stack = stack[batch_size:]
            mids = [0.5 * (e0 + e1) for e0, e1, *_ in batch]
            mid_vals = eval_energy_batch(mids)

            for (e0, e1, n0, n1, d0, d1, depth), (nm, dm) in zip(batch, mid_vals):
                max_depth = max(max_depth, depth)
                em = 0.5 * (e0 + e1)
                trap = 0.5 * (n0 + n1) * (e1 - e0)
                simp = (e1 - e0) * (n0 + 4.0 * nm + n1) / 6.0

                diff = simp - trap
                err = np.linalg.norm(diff[:density_end]) / (np.linalg.norm(simp[:density_end]) + 1e-12)

                resonance_flag = False
                if probe_idx is not None:
                    n0p = n0[probe_idx]
                    n1p = n1[probe_idx]
                    nmp = nm[probe_idx]
                    curvature = np.max(np.abs(n0p - 2.0 * nmp + n1p) / (np.abs(nmp) + resonance_floor))
                    if curvature > resonance_tol:
                        resonance_flag = True
                        resonance_hits += 1

                delta_flag = False
                if delta_tol_local is not None and np.isfinite(delta_tol_local):
                    delta_diff = panel_phase_change(e0, em, e1, d0, dm, d1)
                    if delta_diff > float(delta_tol_local):
                        delta_flag = True
                        delta_hits += 1

                if (
                    (err > e_tol or resonance_flag or delta_flag)
                    and depth < refine_depth_limit
                    and (e1 - e0) > refine_min_width
                ):
                    stack.append((e0, em, n0, nm, d0, dm, depth + 1))
                    stack.append((em, e1, nm, n1, dm, d1, depth + 1))
                else:
                    accept_panel(e0, e1)
                    n_r_local += simp
        return n_r_local

    def simpson_segment(e0: float,
                        e1: float,
                        n0: np.ndarray,
                        n1: np.ndarray) -> np.ndarray:
        """
        Compute a single Simpson estimate on [e0, e1] without refinement.
        """
        em = 0.5 * (e0 + e1)
        nm, _ = eval_energy_single(em)
        accept_panel(e0, e1)
        return (e1 - e0) * (n0 + 4.0 * nm + n1) / 6.0

    def split_interval_by_windows(e0: float,
                                  e1: float,
                                  windows: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """
        Split [e0, e1] at resonance window boundaries.
        """
        cuts = [float(e0), float(e1)]
        for w0, w1 in windows:
            if e0 < w0 < e1:
                cuts.append(float(w0))
            if e0 < w1 < e1:
                cuts.append(float(w1))
        cuts = sorted(set(cuts))
        return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]

    def segment_in_window(e0: float, e1: float, windows: list[tuple[float, float]]) -> bool:
        """
        Return True if the segment midpoint lies inside any resonance window.
        """
        if not windows:
            return False
        mid = 0.5 * (e0 + e1)
        for w0, w1 in windows:
            if w0 <= mid <= w1:
                return True
        return False

    def bisect_resonance_interval(e0: float,
                                  e1: float,
                                  d0: np.ndarray,
                                  d1: np.ndarray,
                                  max_depth_local: int) -> tuple[float, float, list[float]]:
        """
        Single-sided bisection that follows the larger phase-shift jump.
        """
        a = float(e0)
        b = float(e1)
        da = np.array(d0, copy=False)
        db = np.array(d1, copy=False)
        samples = [a, b]
        for _ in range(int(max_depth_local)):
            if (b - a) <= e_min_width:
                break
            m = 0.5 * (a + b)
            _, dm = eval_energy_single(m)
            samples.append(float(m))
            if delta_metric(da, dm) >= delta_metric(dm, db):
                b = m
                db = dm
            else:
                a = m
                da = dm
        return a, b, samples

    e0 = max(float(e_min), 1e-12)
    e1 = float(e_max)
    if theta_root_tol is None:
        # Root location, unlike the density quadrature, is a smooth scalar
        # problem.  Resolve it more tightly than the ordinary panel width so a
        # symmetric panel can be centred on a sub-grid resonance.
        theta_root_tol = max(
            1.0e-12,
            min(1.0e-8, 1.0e-2 * float(e_min_width)),
        )
    else:
        theta_root_tol = max(float(theta_root_tol), 4.0 * np.finfo(float).eps)
    if use_theta_detector:
        refine_min_width = min(
            float(e_min_width),
            max(4.0 * float(theta_root_tol), 16.0 * np.finfo(float).eps),
        )
        refine_depth_limit = max(
            int(e_max_depth),
            int(theta_refine_depth) if theta_refine_depth is not None else int(e_max_depth) + 8,
        )


    windows: list[tuple[float, float]] = []
    bisection_samples = 0
    bisection_intervals = 0
    bisection_depth_max = 0
    max_metric = 0.0

    def build_theta_scout_nodes(base_nodes: np.ndarray) -> tuple[np.ndarray, dict]:
        """Return a bounded multiresolution phase-root scout mesh.

        ``probe_count`` is retained for backward compatibility.  Dyadic
        levels then fill each interval in a nested order, so increasing the
        requested depth never moves an existing scout point.  The extra-node
        budget excludes mandatory base/log anchors and is consumed uniformly
        across the full energy range at each level.

        This is a deterministic resolution guard, not a proof that a panel is
        root-free.  In particular, an even number of roots can remain hidden
        inside any final gap.  Wilson et al. (JQSRT 99, 658-679, 2006, Sec. 6)
        instead interpolate their smoother boundary ``a(E), b(E)`` functions
        and analytic relativistic ``Theta(E)``; the present code does not yet
        implement that exact construction.
        """
        base = np.asarray(sorted(set(float(val) for val in base_nodes)), dtype=float)
        nodes = set(float(val) for val in base)
        max_extra = theta_scout_max_extra_nodes
        extra_used = 0
        budget_exhausted = False

        def add_candidates(candidates: list[float]) -> bool:
            """Add one nested level; return whether the whole level fit."""
            nonlocal extra_used
            nonlocal budget_exhausted

            pending = np.asarray(
                sorted(set(float(val) for val in candidates if float(val) not in nodes)),
                dtype=float,
            )
            if pending.size == 0:
                return True
            if max_extra is None:
                selected = pending
            else:
                remaining = max(int(max_extra) - int(extra_used), 0)
                if remaining <= 0:
                    budget_exhausted = True
                    return False
                if pending.size <= remaining:
                    selected = pending
                else:
                    # Spread a partial level over the whole domain instead of
                    # preferentially resolving only the lowest-energy panels.
                    idx = np.floor(
                        (np.arange(remaining, dtype=float) + 0.5)
                        * float(pending.size)
                        / float(remaining)
                    ).astype(int)
                    idx = np.clip(idx, 0, pending.size - 1)
                    selected = pending[idx]
                    budget_exhausted = True
            for val in selected:
                nodes.add(float(val))
            extra_used += int(selected.size)
            return bool(selected.size == pending.size)

        # Preserve the old equally-spaced probe semantics.  Common values
        # (one midpoint, or quarter points) are automatically reused by the
        # nested dyadic scan below and therefore consume the budget only once.
        probe_candidates: list[float] = []
        if theta_probe_count > 0:
            for idx in range(base.size - 1):
                ea = float(base[idx])
                eb = float(base[idx + 1])
                for i_probe in range(1, theta_probe_count + 1):
                    frac = i_probe / float(theta_probe_count + 1)
                    probe_candidates.append(ea + frac * (eb - ea))
        add_candidates(probe_candidates)

        completed_depth = 0
        for depth in range(1, theta_scan_depth + 1):
            denominator = 1 << depth
            level_candidates: list[float] = []
            for idx in range(base.size - 1):
                ea = float(base[idx])
                eb = float(base[idx + 1])
                width = eb - ea
                for numerator in range(1, denominator, 2):
                    level_candidates.append(ea + (numerator / denominator) * width)
            if add_candidates(level_candidates):
                completed_depth = depth

        scout = np.asarray(sorted(nodes), dtype=float)
        spacing = np.diff(scout)
        return scout, {
            "base_node_count": int(base.size),
            "node_count": int(scout.size),
            "extra_node_count": int(extra_used),
            "requested_depth": int(theta_scan_depth),
            "completed_depth": int(completed_depth),
            "max_extra_nodes": (
                None if theta_scout_max_extra_nodes is None else int(theta_scout_max_extra_nodes)
            ),
            "budget_exhausted": bool(budget_exhausted),
            "min_spacing": float(np.min(spacing)) if spacing.size else None,
            "max_spacing": float(np.max(spacing)) if spacing.size else None,
        }

    def _do_integration() -> np.ndarray:
        nonlocal use_bisection
        nonlocal use_theta_detector
        nonlocal windows
        nonlocal theta_roots
        nonlocal theta_root_clusters
        nonlocal bisection_samples
        nonlocal bisection_intervals
        nonlocal bisection_depth_max
        nonlocal max_metric
        nonlocal resonance_window_min
        nonlocal resonance_window_max
        nonlocal n_e_base
        nonlocal theta_scout_base_node_count
        nonlocal theta_scout_node_count
        nonlocal theta_scout_extra_node_count
        nonlocal theta_scout_completed_depth
        nonlocal theta_scout_budget_exhausted
        nonlocal theta_scout_min_spacing
        nonlocal theta_scout_max_spacing

        if use_theta_detector:
            # Scout the matching-coefficient root function on base/log nodes,
            # legacy probes, and a bounded nested dyadic mesh.  These nodes are
            # independent of density curvature, so isolated sign-changing
            # roots cannot hide merely by missing Simpson midpoints.
            e_base = _build_integration_nodes(e0, e1, int(n_e_base), e_base_grid)
            scout_nodes, scout_meta = build_theta_scout_nodes(e_base)
            theta_scout_base_node_count = int(scout_meta["base_node_count"])
            theta_scout_node_count = int(scout_meta["node_count"])
            theta_scout_extra_node_count = int(scout_meta["extra_node_count"])
            theta_scout_completed_depth = int(scout_meta["completed_depth"])
            theta_scout_budget_exhausted = bool(scout_meta["budget_exhausted"])
            theta_scout_min_spacing = scout_meta["min_spacing"]
            theta_scout_max_spacing = scout_meta["max_spacing"]
            scout_vals = eval_energy_batch(scout_nodes.tolist())
            scout_deltas = [d_val for _, d_val in scout_vals]
            # QuantumContinuumScattering.density can discard scout-only phase
            # samples when no caller cache is requested. Do not extend this
            # identity to small/nonzero potentials or the full-SCF gamma path.
            theta_roots = ([] if _density_only and not np.any(v_eff)
                           else locate_theta_roots(scout_nodes, scout_deltas))
            if not (_density_only and not np.any(v_eff)):
                supplemented, values = supplement_density_peaks(
                    scout_nodes, scout_vals, theta_roots,
                )
                if supplemented.size > scout_nodes.size:
                    theta_roots = locate_theta_roots(
                        supplemented, [phase for _, phase in values],
                        scale_nodes=scout_nodes,
                    )

            if resonance_window_min is None:
                resonance_window_min = max(6.0 * refine_min_width, 32.0 * float(theta_root_tol))
            if resonance_window_max is None:
                resonance_window_max = 0.2 * (e1 - e0)

            if theta_roots:
                roots_by_energy = sorted(theta_roots, key=lambda item: float(item["energy"]))
                # Roots in different l channels may be exactly coincident.
                # Treating each as a separate neighbour would shrink both
                # symmetric windows to zero.  Cluster only within the Brent
                # location tolerance; genuinely distinct nearby roots retain
                # separate centred panels.
                cluster_tol = max(
                    8.0 * float(theta_root_tol),
                    32.0 * np.finfo(float).eps * max(abs(e0), abs(e1), 1.0),
                )
                member_clusters: list[list[dict]] = []
                for item in roots_by_energy:
                    if (
                        member_clusters
                        and abs(
                            float(item["energy"])
                            - float(member_clusters[-1][-1]["energy"])
                        )
                        <= cluster_tol
                    ):
                        member_clusters[-1].append(item)
                    else:
                        member_clusters.append([item])

                theta_root_clusters = []
                for cluster_id, members in enumerate(member_clusters):
                    energies = np.asarray(
                        [float(item["energy"]) for item in members],
                        dtype=float,
                    )
                    center = float(np.mean(energies))
                    channels = sorted(set(int(item["l"]) for item in members))
                    width_est = max(
                        max(float(item["width_est"]) for item in members),
                        float(theta_root_tol),
                    )
                    cluster = {
                        "cluster_id": int(cluster_id),
                        "energy": center,
                        "energy_min": float(np.min(energies)),
                        "energy_max": float(np.max(energies)),
                        "channels": channels,
                        "root_count": int(len(members)),
                        "width_est": float(width_est),
                    }
                    theta_root_clusters.append(cluster)
                    for item in members:
                        item["cluster_id"] = int(cluster_id)
                        item["cluster_energy"] = center
                        item["cluster_channels"] = channels

                # Construct disjoint windows centred on each root cluster.
                # Root and width anchors keep a narrow peak from falling
                # between every local quadrature evaluation.
                theta_windows: list[tuple[float, float]] = []
                for i_root, cluster in enumerate(theta_root_clusters):
                    center = float(cluster["energy"])
                    width_est = float(cluster["width_est"])
                    half = min(
                        max(float(resonance_window_factor) * width_est, float(resonance_window_min)),
                        float(resonance_window_max),
                    )
                    left_limit = e0
                    right_limit = e1
                    if i_root > 0:
                        left_limit = 0.5 * (
                            float(theta_root_clusters[i_root - 1]["energy"]) + center
                        )
                    if i_root + 1 < len(theta_root_clusters):
                        right_limit = 0.5 * (
                            center + float(theta_root_clusters[i_root + 1]["energy"])
                        )
                    # Symmetry is kept even next to an energy boundary or a
                    # neighbouring root by shrinking, never shifting, a panel.
                    half = min(half, center - left_limit, right_limit - center)
                    if half <= 4.0 * np.finfo(float).eps * max(abs(center), 1.0):
                        continue
                    low = float(center - half)
                    high = float(center + half)
                    theta_windows.append((low, high))
                    cluster["window_lo"] = low
                    cluster["window_hi"] = high
                    for item in roots_by_energy:
                        if int(item.get("cluster_id", -1)) == int(cluster["cluster_id"]):
                            item["window_lo"] = low
                            item["window_hi"] = high

                windows = theta_windows
                if windows:
                    # Keep base resolution in the gaps, but deliberately drop
                    # base nodes inside a resonance panel so that the panel is
                    # not split away from its known centre.
                    cuts = [float(e0), float(e1)]
                    for val in e_base:
                        e_val = float(val)
                        if not any(w0 < e_val < w1 for w0, w1 in windows):
                            cuts.append(e_val)
                    for w0, w1 in windows:
                        cuts.extend([float(w0), float(w1)])
                    cuts = sorted(set(cuts))
                    coarse_segments: list[tuple[float, float]] = []
                    for i_cut in range(len(cuts) - 1):
                        sa = float(cuts[i_cut])
                        sb = float(cuts[i_cut + 1])
                        if sb <= sa or segment_in_window(sa, sb, windows):
                            continue
                        coarse_segments.append((sa, sb))

                    endpoints: list[float] = []
                    for sa, sb in coarse_segments + windows:
                        endpoints.extend([sa, sb])
                    # Retain complete density/phase cache entries at the roots.
                    endpoints.extend(
                        float(cluster["energy"]) for cluster in theta_root_clusters
                    )
                    endpoints.extend(float(item["energy"]) for item in roots_by_energy)
                    eval_energy_batch(endpoints)

                    # Once a resonance partition is established, use the same
                    # high-order rule in its smooth gaps. A low-order gap can
                    # otherwise dominate the error of a resolved resonance.
                    n_r_local = np.zeros_like(r, dtype=float)
                    for sa, sb in coarse_segments:
                        n_r_local += integrate_gauss_panel(sa, sb)
                    for cluster in theta_root_clusters:
                        if "window_lo" not in cluster:
                            continue
                        center, width = cluster["energy"], cluster["width_est"]
                        low, high = cluster["window_lo"], cluster["window_hi"]
                        anchors = center + width*np.array(
                            [-4., -1., -.25, 0., .25, 1., 4.],
                        )
                        # A background phase shifts the pi/2 crossing away
                        # from the density maximum. Keep both known features.
                        anchors = np.r_[anchors, theta_density_peak_energies]
                        cuts = np.unique(np.r_[
                            low, anchors[(anchors > low) & (anchors < high)], high,
                        ])
                        for sa, sb in zip(cuts[:-1], cuts[1:]):
                            n_r_local += integrate_gauss_panel(float(sa), float(sb))
                    return n_r_local

            # Smooth spectra require the same integration accuracy even when
            # no usable resonance window is found. The embedded rule retains
            # local error refinement without adding phase-search work.
            use_theta_detector = False
            n_r_local = np.zeros_like(r, dtype=float)
            for sa, sb in zip(e_base[:-1], e_base[1:]):
                n_r_local += integrate_gauss_panel(float(sa), float(sb))
            return n_r_local

        if use_bisection:
            e_nodes = _build_integration_nodes(e0, e1, int(n_e_base), e_base_grid)
            # Precompute delta on base nodes (batch for parallel).
            if use_parallel:
                node_vals = eval_energy_batch(e_nodes.tolist())
                d_nodes = [d for _, d in node_vals]
            else:
                d_nodes = []
                for e in e_nodes:
                    _, d = eval_energy(float(e))
                    d_nodes.append(d)

            delta_threshold = float(delta_tol) if delta_tol is not None else np.inf
            max_depth_local = int(bisection_max_depth) if bisection_max_depth is not None else int(e_max_depth)
            if resonance_window_min is None:
                resonance_window_min = 6.0 * e_min_width
            if resonance_window_max is None:
                resonance_window_max = 0.2 * (e1 - e0)

            candidates = []
            max_metric = 0.0
            mids = 0.5*(e_nodes[:-1] + e_nodes[1:])
            midpoint_values = eval_energy_batch(mids.tolist())
            for i in range(len(e_nodes) - 1):
                metric = panel_phase_change(
                    e_nodes[i], mids[i], e_nodes[i+1],
                    d_nodes[i], midpoint_values[i][1], d_nodes[i+1],
                )
                max_metric = max(max_metric, metric)
                if metric > delta_threshold:
                    candidates.append((float(e_nodes[i]), float(e_nodes[i + 1]), d_nodes[i], d_nodes[i + 1], metric))

            # Weak-resonance fallback: no interval exceeded the delta threshold.
            fallback_to_simpson = len(candidates) == 0

            raw_windows = []
            if not fallback_to_simpson:
                for ea, eb, da, db, metric in candidates:
                    bisection_intervals += 1
                    a, b, samples = bisect_resonance_interval(ea, eb, da, db, max_depth_local)
                    bisection_samples += len(samples)
                    bisection_depth_max = max(bisection_depth_max, len(samples) - 2)
                    center = 0.5 * (a + b)
                    width = max(b - a, e_min_width)
                    half = min(max(resonance_window_factor * width, resonance_window_min), resonance_window_max)
                    low = max(e0, center - half)
                    high = min(e1, center + half)
                    raw_windows.append((float(low), float(high), float(metric)))

            if not fallback_to_simpson:
                raw_windows.sort(key=lambda w: w[0])
                merged = []
                for w0, w1, strength in raw_windows:
                    if merged and w0 <= merged[-1][1]:
                        prev = merged[-1]
                        merged[-1] = (prev[0], max(prev[1], w1), max(prev[2], strength))
                    else:
                        merged.append((w0, w1, strength))

                if resonance_max_windows is not None and len(merged) > int(resonance_max_windows):
                    merged = sorted(merged, key=lambda w: w[2], reverse=True)[: int(resonance_max_windows)]
                    merged.sort(key=lambda w: w[0])

                windows = [(w0, w1) for w0, w1, _ in merged]

                segments_refine: list[tuple[float, float]] = []
                segments_coarse: list[tuple[float, float]] = []
                for i in range(len(e_nodes) - 1):
                    ea = float(e_nodes[i])
                    eb = float(e_nodes[i + 1])
                    segments = split_interval_by_windows(ea, eb, windows)
                    for sa, sb in segments:
                        if segment_in_window(sa, sb, windows):
                            segments_refine.append((sa, sb))
                        else:
                            segments_coarse.append((sa, sb))

                # Prime cache with all segment endpoints.
                endpoints = []
                for sa, sb in segments_refine + segments_coarse:
                    endpoints.extend([sa, sb])
                if endpoints:
                    eval_energy_batch(endpoints)

                n_r_local = np.zeros_like(r, dtype=float)

                # Coarse segments: single Simpson step with batched midpoints.
                if segments_coarse:
                    mids = [0.5 * (sa + sb) for sa, sb in segments_coarse]
                    mid_vals = eval_energy_batch(mids)
                    for (sa, sb), (nm, _) in zip(segments_coarse, mid_vals):
                        na, _ = cache[sa]
                        nb, _ = cache[sb]
                        accept_panel(sa, sb)
                        n_r_local += (sb - sa) * (na + 4.0 * nm + nb) / 6.0

                # Refinement segments: adaptive refinement with batched midpoints.
                if segments_refine:
                    intervals = []
                    for sa, sb in segments_refine:
                        na, da = cache[sa]
                        nb, db = cache[sb]
                        intervals.append((sa, sb, na, nb, da, db, 0))
                    n_r_local += integrate_intervals_parallel(intervals)

                return n_r_local

            if fallback_to_simpson:
                # Fall back to global Simpson refinement when no resonance window is detected.
                use_bisection = False

        if not use_bisection:
            e_nodes = _build_integration_nodes(e0, e1, int(n_e_base), e_base_grid)
            node_vals = eval_energy_batch(e_nodes.tolist()) if use_parallel else [eval_energy(float(e)) for e in e_nodes]
            n_nodes = [n for n, _ in node_vals]
            d_nodes = [d for _, d in node_vals]

            intervals = []
            for i in range(len(e_nodes) - 1):
                intervals.append((float(e_nodes[i]), float(e_nodes[i + 1]), n_nodes[i], n_nodes[i + 1],
                                  d_nodes[i], d_nodes[i + 1], 0))

            if use_parallel:
                return integrate_intervals_parallel(intervals)

            n_r_local = np.zeros_like(r, dtype=float)
            for e0_i, e1_i, n0_i, n1_i, d0_i, d1_i, depth in intervals:
                n_r_local += integrate_interval(e0_i, e1_i, n0_i, n1_i, d0_i, d1_i, depth)
            return n_r_local

        return np.zeros_like(r, dtype=float)

    try:
        if use_parallel:
            ctx = mp.get_context("fork")
            with ctx.Pool(
                processes=int(n_jobs),
                initializer=_init_scatter_worker,
                initargs=(
                    v_eff,
                    r,
                    mu,
                    temperature,
                    l_max,
                    grid_kind,
                    grid_step,
                    l_pad,
                    match_fraction,
                    match_slice,
                    match_r_cut,
                    match_fraction_mode,
                    match_width,
                    match_kr_min,
                    match_v_tol,
                    match_min_points,
                    match_asymptotic,
                    match_coulomb_tol,
                    match_allow_shift,
                    match_fallback,
                    prop_rescale_limit,
                    apply_occ,
                    l_cap_strategy,
                    density_rmax,
                    partial_wave_tol,
                    l_max_soft,
                    free_completion,
                    origin_points,
                    nuclear_charge,
                ),
            ) as pool:
                n_r = _do_integration()
        else:
            n_r = _do_integration()
        # The ordinary parallel pool is closed before local confirmation.
        pool = None

        local_resonance = dict(
            roots=[],
            channels=[],
            probes=0,
            scout_s=0.0,
            local_s=0.0,
            added_probe_solves=0,
            local_solves=0,
            changed=[],
        )
        if resonance_search:
            from ._resonance_scout import locate
            from ._resonance_quadrature import narrow_panel_weights, replace_windows

            start = time.perf_counter()
            base = _build_integration_nodes(e0, e1, int(n_e_base), e_base_grid)
            available = np.unique(np.r_[base, (base[:-1] + base[1:]) / 2])
            nodes = np.array([e for e in available if e in cache])
            before = n_eval_new + n_phase_eval

            def probe(energy, ell):
                key = (energy, ell)
                if key in phase_cache:
                    return phase_cache[key]
                if energy in cache:
                    return cache[energy][1]
                value = eval_energy(energy, phase_channel=ell)[1]
                cache.pop(energy, None)
                phase_cache[key] = value
                return value

            search_min = max(1e-6, e_min)
            roots, work = locate(
                r,
                v_eff,
                nodes,
                active_l_cap,
                eval_energy_batch,
                probe,
                lambda: (n_eval_new, n_phase_eval),
                theta_l_min,
                search_min,
                resonance_radius,
                tuple(e for e in cache if search_min <= e <= e1),
            )
            for root in roots:
                c, w = root["energy"], 2 * root["width_est"]
                j = base.searchsorted(c)
                left = min(max(0, j - 6), max(0, base.searchsorted(c - 64 * w) - 1))
                right = max(
                    min(len(base) - 1, j + 5),
                    min(len(base) - 1, base.searchsorted(c + 64 * w)),
                )
                root["window_lo"], root["window_hi"] = (
                    float(base[left]),
                    float(base[right]),
                )
            after = n_eval_new + n_phase_eval
            local_resonance.update(
                roots=roots,
                channels=work["channels"],
                probes=work["additional_phase_requests"],
                added_probe_solves=after - before,
                scout_s=time.perf_counter() - start,
            )

            def rule(a, b, gauss):
                mid, half = (a + b) / 2, (b - a) / 2
                if gauss:
                    x, w = _LOCAL_GAUSS_RULES[1]
                    return mid + half * x, half * w
                return np.array([a, mid, b]), half * (np.array([1.0, 4.0, 1.0]) / 3)

            resonance_depth_limit = max(int(e_max_depth), 18)
            resonance_min_width = 16 * np.finfo(float).eps
            start = time.perf_counter()
            before = n_eval_new
            if _resonance_ws_weights is not None:
                spectra = {root["l"]: {} for root in roots}
                if roots:
                    safe_r = np.asarray(numerov_geom["r"])
                    channel_dos = (_resonance_ws_weights / safe_r**2, spectra)
            if roots:
                changed = replace_windows(
                    n_r,
                    quadrature_panels,
                    quadrature_gauss_panels,
                    quadrature_weights,
                    cache,
                    roots,
                    integrate_resonance_panel,
                    rule,
                    search_min=search_min,
                )
                local_resonance["changed"] = changed
            if _resonance_ws_weights is not None:
                from ._peak_summary import measure_peaks

                local_resonance["peak_summary"] = measure_peaks(roots, spectra)
            local_resonance.update(
                local_solves=n_eval_new - before, local_s=time.perf_counter() - start
            )

    finally:
        # Recursive local functions own their own closure cell. Break that
        # cycle on success and failure so the per-energy density arrays need
        # not wait for cyclic GC after this call. Never clear a caller's cache.
        del integrate_interval
        del integrate_gauss_panel
        del integrate_resonance_panel

    quad_energies = sorted(quadrature_weights)
    meta = {
        "quadrature_energies": quad_energies,
        "local_resonance": local_resonance,
        "free_completion": free_completion,
        "origin_points": origin_points,
        "nuclear_charge": nuclear_charge,
        "quadrature_weights": [quadrature_weights[e] for e in quad_energies],
        "quadrature_panels": sorted(quadrature_panels),
        "quadrature_rule": (
            "simpson_with_local_gauss8" if quadrature_gauss_panels and quadrature_panels
            else "accepted_gauss8_panels" if quadrature_gauss_panels
            else "accepted_simpson_panels"
        ),
        "density_rmax": None if density_rmax is None else float(r[density_end-1]),
        "partial_wave_tol": float(partial_wave_tol),
        "l_max_soft": l_max_soft,
        "n_eval": n_eval_new,
        "n_phase_eval": n_phase_eval,
        "n_phase_cache_hits": phase_cache_hits,
        "n_phase_cache_total": len(phase_cache),
        "theta_single_channel_probes": bool(use_phase_channel and use_theta_detector),
        "n_cache_init": cache_init,
        "n_cache_hits": cache_hits,
        "n_cache_total": len(cache),
        "max_depth": max_depth,
        "e_min": e0,
        "e_max": e1,
        "n_jobs": int(n_jobs) if use_parallel else 1,
        "n_base": n_e_base,
        "e_base_grid": str(e_base_grid),
        "resonance_hits": resonance_hits,
        "delta_hits": delta_hits,
        "delta_tol": float(delta_tol) if delta_tol is not None else None,
        "delta_mode": str(delta_mode),
        "adaptive_mode": adaptive_mode,
        "adaptive_parallel_mode": str(parallel_mode),
        "adaptive_mesh_policy": "global_shared",
        "adaptive_parallel_mode_requested": str(parallel_mode_requested),
        "theta_shard_mode_forced_batch": bool(theta_shard_mode_forced_batch),
        "adaptive_shards": int(adaptive_shards) if adaptive_shards is not None else (int(n_jobs) if use_parallel else 1),
        "adaptive_shard_policy": str(shard_policy),
        "n_windows": len(windows),
        "resonance_windows": [(float(w0), float(w1)) for w0, w1 in windows],
        "bisection_fallback": bool(not use_bisection and adaptive_mode in ("bisection", "bisection_simpson", "bisection-local")),
        "max_delta_metric": float(max_metric) if use_bisection else None,
        "bisection_intervals": bisection_intervals,
        "bisection_samples": bisection_samples,
        "bisection_max_depth": bisection_depth_max,
        "theta_detector_enabled": adaptive_mode in ("phase-root", "theta-scout", "theta-local"),
        "theta_free_reference_skipped": bool(
            _density_only and not np.any(v_eff)
            and adaptive_mode in ("phase-root", "theta-scout", "theta-local")
        ),
        "theta_fallback": bool(
            not windows
            and adaptive_mode in ("phase-root", "theta-scout", "theta-local")
        ),
        "theta_candidates": int(theta_candidates),
        "theta_rejected": int(theta_rejected),
        "theta_root_evals": int(theta_root_evals),
        "theta_root_tol": float(theta_root_tol),
        "theta_refine_min_width": float(refine_min_width),
        "theta_refine_depth": int(refine_depth_limit),
        "theta_roots": [dict(item) for item in theta_roots],
        "theta_root_clusters": [dict(item) for item in theta_root_clusters],
        "theta_scout_requested_depth": int(theta_scan_depth),
        "theta_scout_completed_depth": int(theta_scout_completed_depth),
        "theta_scout_base_node_count": int(theta_scout_base_node_count),
        "theta_scout_node_count": int(theta_scout_node_count),
        "theta_scout_extra_node_count": int(theta_scout_extra_node_count),
        "theta_scout_max_extra_nodes": (
            None
            if theta_scout_max_extra_nodes is None
            else int(theta_scout_max_extra_nodes)
        ),
        "theta_scout_budget_exhausted": bool(theta_scout_budget_exhausted),
        "theta_scout_min_spacing": (
            None if theta_scout_min_spacing is None else float(theta_scout_min_spacing)
        ),
        "theta_scout_max_spacing": (
            None if theta_scout_max_spacing is None else float(theta_scout_max_spacing)
        ),
        "theta_scout_limitation": "finite_mesh_no_arbitrary_subgrid_guarantee",
        "theta_density_peak_candidates": theta_density_peak_candidates,
        "theta_density_peak_evals": theta_density_peak_evals,
        "theta_density_peak_unresolved": theta_density_peak_unresolved,
        "theta_density_peak_energies": theta_density_peak_energies,
        "near_zero_log_grid": bool(near_zero_enabled),
        "near_zero_log_anchor_count": int(len(near_zero_anchors)),
        "near_zero_log_anchors": sorted(near_zero_anchors),
        "apply_occ": bool(apply_occ),
    }
    if quadrature_gauss_panels:
        meta["quadrature_gauss_panels"] = sorted(quadrature_gauss_panels)
    if bool(collect_perf):
        wall_s = time.perf_counter() - t_wall
        meta.update(_scatter_perf_meta(perf_accum, wall_s))
    return n_r, meta


class QuantumContinuumFree(ContinuumModel):
    """
    Quantum continuum prototype using free-electron wavefunctions.

    Notes
    -----
    This is a baseline model; for realistic AA/PAMD, replace the free-electron
    wavefunctions with scattering solutions in V_eff(r).
    """

    def density(self,
                r: np.ndarray,
                mu: float,
                temperature: float,
                params: Dict[str, float] | None = None) -> np.ndarray:
        params = params or {}
        l_max = int(params.get("l_max", 6))
        e_max = float(params.get("e_max", max(mu + 10.0 * temperature, 5.0 * temperature)))
        n_e = int(params.get("n_e", 200))
        e_grid = np.linspace(0.0, e_max, n_e)
        return continuum_density_free(r, mu, temperature, e_grid, l_max)


class QuantumContinuumScattering(ContinuumModel):
    """
    Quantum continuum model using Numerov scattering solutions in V_eff(r).

    Implements Starrett2014 Eq. (A3) by integrating scattering-state
    densities over energy and summing partial waves.
    ``params['free_completion']=True`` adds the omitted free angular density
    after native angular acceptance. The default is False; this diagnostic
    does not change the angular workload, matching domain or tail policy.
    """

    def density(self,
                r: np.ndarray,
                mu: float,
                temperature: float,
                params: Dict[str, float] | None = None) -> np.ndarray:
        """
        Compute n_cont(r) using Numerov scattering solutions.

        Numbered workflow
        -----------------
        1) Parse grid / matching / integration parameters.
        2) Compute A3 continuum density with either:
           - adaptive energy integration, or
           - fixed linear energy grid.
        3) If `tail_match=True` and target includes `"cont"`, apply B3 splice:
           - choose `R_cut` (direct / auto / scan),
           - fit `(A, B, delta)` near `R_cut`,
           - replace `n_cont(r >= R_cut)` by analytic B3 tail.
        4) Return the final continuum profile.

        Required params
        ---------------
        v_eff : ndarray
            Effective potential on the same grid as r.

        Key options
        -----------
        energy_mode       : "adaptive" (default) or "linear".
        e_min, e_max, n_e : energy bounds / samples for A3 integral.
        l_max, l_pad      : partial-wave sum parameters.
        l_cap_strategy    : "match" (default), "rmax", or "none".
        l_max_soft        : optional trial limit; failed remainder checks recover larger l.
        match_*           : asymptotic matching controls.
        n_jobs            : parallelize across energies on the shared integration mesh.
        """
        params = params or {}
        v_eff = params.get("v_eff", None)
        if v_eff is None:
            raise ValueError("params['v_eff'] is required for scattering continuum.")

        # (1) Grid step for Numerov propagation.
        # Sqrt-grid is fixed in the production path, so derive dxi directly
        # from r instead of exposing grid-kind controls in user params.
        grid_kind = "sqrt"
        grid_step = float(np.sqrt(r[1]) - np.sqrt(r[0]))

        # (2) Continuum integration settings.
        l_max = int(params.get("l_max", 6))
        l_pad = int(params.get("l_pad", 2))
        e_max = float(params.get("e_max", max(mu + 10.0 * temperature, 5.0 * temperature)))
        e_min = float(params.get("e_min", 1e-6))
        e_min = max(e_min, 1e-12)
        n_e = int(params.get("n_e", 200)) # energy grid points number
        match_fraction = float(params.get("match_fraction", 0.2))
        match_slice = params.get("match_slice", None)
        match_r_cut = params.get("match_r_cut", None)
        match_fraction_mode = str(params.get("match_fraction_mode", "r"))
        match_width = params.get("match_width", None)
        if match_width is not None:
            match_width = float(match_width)
        match_kr_min = params.get("match_kr_min", 4.0)
        match_v_tol = params.get("match_v_tol", 1e-4)
        match_min_points = int(params.get("match_min_points", 12))
        match_asymptotic = str(params.get("match_asymptotic", "auto"))
        match_coulomb_tol = float(params.get("match_coulomb_tol", 0.1))
        match_allow_shift = bool(params.get("match_allow_shift", True))
        match_fallback = str(params.get("match_fallback", "free"))
        prop_rescale_limit = params.get("prop_rescale_limit", 1e6)
        l_cap_strategy = str(params.get("l_cap_strategy", "match"))
        energy_cache = params.get("energy_cache", None)
        n_jobs = params.get("n_jobs", None)
        if n_jobs is not None:
            n_jobs = int(n_jobs)

        # Warn if l_max is too small for k_max * R_max.
        if r.size > 0 and l_cap_strategy in ("rmax", "global"):
            k_max = np.sqrt(max(2.0 * e_max, 0.0))
            l_rec = int(np.ceil(k_max * r[-1]))
            if l_max < l_rec:
                warnings.warn(
                    f"l_max={l_max} < ceil(k_max*R_max)={l_rec}; "
                    "continuum density may be underestimated. "
                    "Consider increasing l_max or reducing e_max.",
                    RuntimeWarning,
                )

        # Build matching window for asymptotic normalization.
        if match_slice is None and match_r_cut is not None:
            idx_cut = int(np.searchsorted(r, float(match_r_cut)))
            if 0 < idx_cut < r.size - 1:
                if match_width is not None:
                    idx_end = int(np.searchsorted(r, float(match_r_cut + match_width)))
                else:
                    idx_end = r.size
                match_slice = (idx_cut, min(max(idx_end, idx_cut + 1), r.size))

        # (3) B3 tail settings (optional splice for the continuum tail only).
        tail_match = bool(params.get("tail_match", False))
        tail_match_target = str(params.get("tail_match_target", "cont")).lower()
        tail_auto = bool(params.get("tail_auto", False))
        tail_strategy = params.get("tail_strategy", None)
        tail_scan = False
        if tail_strategy is not None:
            tail_strategy = str(tail_strategy).lower()
            if tail_strategy in ("auto", "scan"):
                tail_auto = True
            tail_scan = tail_strategy == "scan"
        tail_auto_r_fraction = float(params.get("tail_auto_r_fraction", 0.7))
        tail_auto_min_points = int(params.get("tail_auto_min_points", 12))
        tail_auto_rel_tol = params.get("tail_auto_rel_tol", None)
        if tail_auto_rel_tol is not None:
            tail_auto_rel_tol = float(tail_auto_rel_tol)
        tail_auto_abs_tol = params.get("tail_auto_abs_tol", None)
        if tail_auto_abs_tol is not None:
            tail_auto_abs_tol = float(tail_auto_abs_tol)
        tail_auto_v_tol = params.get("tail_auto_v_tol", match_v_tol)
        if tail_auto_v_tol is not None:
            tail_auto_v_tol = float(tail_auto_v_tol)
        tail_auto_fallback = str(params.get("tail_auto_fallback", "fraction"))
        tail_scan_r_cuts = params.get("tail_scan_r_cuts", None)
        if tail_scan_r_cuts is not None and not isinstance(tail_scan_r_cuts, (list, tuple, np.ndarray)):
            tail_scan_r_cuts = [tail_scan_r_cuts]
        if tail_scan_r_cuts is not None:
            tail_scan_r_cuts = [float(val) for val in tail_scan_r_cuts]
        tail_scan_r_fractions = params.get("tail_scan_r_fractions", (0.6, 0.7, 0.8))
        if tail_scan_r_fractions is not None and not isinstance(tail_scan_r_fractions, (list, tuple, np.ndarray)):
            tail_scan_r_fractions = [tail_scan_r_fractions]
        if tail_scan_r_fractions is not None:
            tail_scan_r_fractions = [float(val) for val in tail_scan_r_fractions]
        tail_scan_charge_tol_rel = float(params.get("tail_scan_charge_tol_rel", 1e-3))
        tail_scan_charge_tol_abs = float(params.get("tail_scan_charge_tol_abs", 1e-6))
        tail_scan_delta_tol = params.get("tail_scan_delta_tol", None)
        if tail_scan_delta_tol is not None:
            tail_scan_delta_tol = float(tail_scan_delta_tol)
        tail_scan_param_tol_rel = params.get("tail_scan_param_tol_rel", None)
        if tail_scan_param_tol_rel is not None:
            tail_scan_param_tol_rel = float(tail_scan_param_tol_rel)
        tail_r_cut = params.get("tail_r_cut", None)
        if tail_r_cut is not None:
            tail_r_cut = float(tail_r_cut)
        tail_cut_anchor = None
        if tail_match:
            if tail_r_cut is None:
                tail_cut_anchor = float(tail_auto_r_fraction * r[-1])
            else:
                tail_cut_anchor = float(tail_r_cut)
            idx_cut = int(np.searchsorted(r, tail_cut_anchor))
            if match_slice is None and 0 < idx_cut < r.size - 1:
                match_slice = (idx_cut, r.size)

        # Energy integration strategy (adaptive vs linear grid).
        energy_mode = str(params.get("energy_mode", "adaptive"))
        if energy_mode == "adaptive":
            e_tol = float(params.get("e_tol", 1e-3))
            e_max_depth = int(params.get("e_max_depth", 10))
            e_min_width = float(params.get("e_min_width", 1e-4))
            n_e_base = int(params.get("n_e_base", 8))
            e_base_grid = str(params.get("e_base_grid", "linear"))
            adaptive_parallel_mode = str(params.get("adaptive_parallel_mode", "batch"))
            adaptive_shards = params.get("adaptive_shards", None)
            if adaptive_shards is not None:
                adaptive_shards = int(adaptive_shards)
            resonance_tol = params.get("resonance_tol", None)
            resonance_r_fractions = params.get("resonance_r_fractions", (0.25, 0.5, 0.75))
            resonance_floor = float(params.get("resonance_floor", 1e-8))
            adaptive_mode = str(params.get("adaptive_mode", "bisection"))
            sample_unoccupied = (
                bool(params.get("sample_unoccupied_spectrum", False))
                and adaptive_mode.strip().lower() == "simpson"
                and energy_cache is None
            )
            density_only = energy_cache is None and not sample_unoccupied
            if sample_unoccupied:
                energy_cache = {}
            # Bisection defaults: favor total phase shifts and tighter windows.
            if adaptive_mode == "bisection":
                delta_mode_default = "sum"
                delta_tol_default = np.pi
                bisection_depth_default = 10
                window_factor_default = 6.0
            else:
                delta_mode_default = "max"
                delta_tol_default = np.pi / 2.0
                bisection_depth_default = None
                window_factor_default = 12.0

            bisection_max_depth = params.get("bisection_max_depth", bisection_depth_default)
            if bisection_max_depth is not None:
                bisection_max_depth = int(bisection_max_depth)

            resonance_window_factor = float(params.get("resonance_window_factor", window_factor_default))
            resonance_window_min = params.get("resonance_window_min", None)
            if resonance_window_min is not None:
                resonance_window_min = float(resonance_window_min)
            resonance_window_max = params.get("resonance_window_max", None)
            if resonance_window_max is not None:
                resonance_window_max = float(resonance_window_max)
            resonance_max_windows = params.get("resonance_max_windows", None)
            if resonance_max_windows is not None:
                resonance_max_windows = int(resonance_max_windows)
            resonance_theta_root_tol = params.get("resonance_theta_root_tol", None)
            if resonance_theta_root_tol is not None:
                resonance_theta_root_tol = float(resonance_theta_root_tol)
            resonance_theta_max_roots = params.get("resonance_theta_max_roots", None)
            if resonance_theta_max_roots is not None:
                resonance_theta_max_roots = int(resonance_theta_max_roots)
            resonance_theta_refine_depth = params.get("resonance_theta_refine_depth", None)
            if resonance_theta_refine_depth is not None:
                resonance_theta_refine_depth = int(resonance_theta_refine_depth)
            # Adaptive integration (refine around resonances/phase jumps).
            n_r, quadrature = continuum_density_scattering_adaptive(
                v_eff,
                r,
                mu,
                temperature,
                e_min,
                e_max,
                l_max,
                grid_kind,
                grid_step,
                l_pad=l_pad,
                match_fraction=match_fraction,
                match_slice=match_slice,
                match_r_cut=match_r_cut,
                match_fraction_mode=match_fraction_mode,
                match_width=match_width,
                match_kr_min=match_kr_min,
                match_v_tol=match_v_tol,
                match_min_points=match_min_points,
                match_asymptotic=match_asymptotic,
                match_coulomb_tol=match_coulomb_tol,
                match_allow_shift=match_allow_shift,
                match_fallback=match_fallback,
                prop_rescale_limit=prop_rescale_limit,
                l_cap_strategy=l_cap_strategy,
                e_tol=e_tol,
                density_rmax=params.get("density_rmax"),
                partial_wave_tol=float(params.get("partial_wave_tol", 1e-7)),
                free_completion=params.get("free_completion", False),
                origin_points=params.get("origin_points", 0),
                nuclear_charge=params.get("nuclear_charge"),
                l_max_soft=params.get("l_max_soft"),
                e_max_depth=e_max_depth,
                e_min_width=e_min_width,
                n_e_base=n_e_base,
                e_base_grid=e_base_grid,
                near_zero_log_grid=bool(params.get("near_zero_log_grid", True)),
                near_zero_log_points_per_decade=int(
                    params.get("near_zero_log_points_per_decade", 4)
                ),
                near_zero_log_max_nodes=int(params.get("near_zero_log_max_nodes", 24)),
                near_zero_log_max_energy=params.get("near_zero_log_max_energy", 1.0e-2),
                resonance_tol=resonance_tol,
                resonance_r_fractions=resonance_r_fractions,
                resonance_floor=resonance_floor,
                delta_tol=float(params.get("delta_tol", delta_tol_default)),
                delta_mode=str(params.get("delta_mode", delta_mode_default)),
                adaptive_mode=adaptive_mode,
                bisection_max_depth=bisection_max_depth,
                resonance_window_factor=resonance_window_factor,
                resonance_window_min=resonance_window_min,
                resonance_window_max=resonance_window_max,
                resonance_max_windows=resonance_max_windows,
                resonance_theta_l_min=int(params.get("resonance_theta_l_min", 1)),
                resonance_theta_probe_count=int(params.get("resonance_theta_probe_count", 1)),
                resonance_theta_scan_depth=int(params.get("resonance_theta_scan_depth", 3)),
                resonance_theta_scout_max_extra_nodes=params.get(
                    "resonance_theta_scout_max_extra_nodes",
                    128,
                ),
                resonance_theta_root_tol=resonance_theta_root_tol,
                resonance_theta_sharpness_min=float(params.get("resonance_theta_sharpness_min", 2.0)),
                resonance_theta_max_roots=resonance_theta_max_roots,
                resonance_theta_refine_depth=resonance_theta_refine_depth,
                energy_cache=energy_cache,
                apply_occ=not sample_unoccupied,
                n_jobs=n_jobs,
                adaptive_parallel_mode=adaptive_parallel_mode,
                adaptive_shards=adaptive_shards,
                adaptive_shard_policy=str(params.get("adaptive_shard_policy", "egrid")),
                # This method returns density only. A supplied cache instead
                # promises all sampled phases to its owner (e.g. gamma), so
                # retain the ordinary scout searches in that case.
                _density_only=density_only,
                resonance_search=bool(params.get("resonance_search", False)),
                resonance_radius=params.get("resonance_radius"),
            )
            if sample_unoccupied:
                from ..ks_dft import _occupied_simpson_weights

                # Integrate the Fermi factor against the spectral interpolant
                # in each accepted panel, without solving more wave functions.
                energies = np.asarray(quadrature["quadrature_energies"])
                weights = _occupied_simpson_weights(
                    energies, quadrature["quadrature_panels"], mu, temperature,
                    gauss_panels=quadrature.get("quadrature_gauss_panels"),
                )
                spectra = np.stack([energy_cache[float(e)][0] for e in energies])
                n_r = weights @ spectra
        else:
            # Fixed energy grid integration.
            e_grid = np.linspace(e_min, e_max, n_e)
            n_r = continuum_density_scattering(
                v_eff,
                r,
                mu,
                temperature,
                e_grid,
                l_max,
                grid_kind,
                grid_step,
                l_pad=l_pad,
                match_fraction=match_fraction,
                match_slice=match_slice,
                match_r_cut=match_r_cut,
                match_fraction_mode=match_fraction_mode,
                match_width=match_width,
                match_kr_min=match_kr_min,
                match_v_tol=match_v_tol,
                match_min_points=match_min_points,
                match_asymptotic=match_asymptotic,
                match_coulomb_tol=match_coulomb_tol,
                match_allow_shift=match_allow_shift,
                match_fallback=match_fallback,
                prop_rescale_limit=prop_rescale_limit,
                l_cap_strategy=l_cap_strategy,
                energy_cache=energy_cache,
                n_jobs=n_jobs,
                l_max_soft=params.get("l_max_soft"),
                partial_wave_tol=float(params.get("partial_wave_tol", 1e-7)),
                free_completion=params.get("free_completion", False),
                origin_points=params.get("origin_points", 0),
                nuclear_charge=params.get("nuclear_charge"),
            )

        if tail_match and tail_match_target in ("cont", "both"):
            from .ideal import ideal_unbound_density
            from .tail import (
                apply_tail_match,
                select_tail_cut,
                scan_tail_match,
                select_tail_cut_converged,
            )

            # (3.1) Tail reference state:
            # n0, mu_id are the asymptotic reference quantities in B3.
            n0 = float(params.get("tail_n0", ideal_unbound_density(mu, temperature)))
            mu_id = float(params.get("tail_mu_id", mu))
            fit_points = int(params.get("tail_fit_points", 16))
            tail_fit_window_mode = str(
                params.get("tail_fit_window_mode", "local")
            ).strip().lower()
            if tail_fit_window_mode == "auto" and tail_match_target == "cont":
                tail_fit_window_mode = "local"
            if tail_fit_window_mode not in ("auto", "physical", "local"):
                raise ValueError(
                    "tail_fit_window_mode must be 'auto', 'physical', or 'local'."
                )
            tail_r_fit_max = (
                params.get("tail_r_fit_max", None)
                if tail_fit_window_mode in ("auto", "physical")
                else None
            )
            blend_points = int(params.get("tail_blend_points", 0))
            tail_fallback_on_error = bool(params.get("tail_fallback_on_error", True))
            r_cut = float(tail_cut_anchor if tail_cut_anchor is not None else 0.7 * r[-1])
            idx_cut = int(np.searchsorted(r, r_cut))
            if tail_scan:
                # (3.2) Multi-cut scan: fit candidate R_cut values and select first converged one.
                if tail_scan_r_cuts is None:
                    if tail_scan_r_fractions is None:
                        r_cuts = [r_cut]
                    else:
                        r_cuts = [float(frac * r[-1]) for frac in tail_scan_r_fractions]
                else:
                    r_cuts = list(tail_scan_r_cuts)
                r_cuts = [rc for rc in r_cuts if rc >= r_cut and rc < float(r[-1])]
                if not r_cuts:
                    r_cuts = [r_cut]
                results, _ = scan_tail_match(
                    r,
                    n_r,
                    n0,
                    mu_id,
                    temperature,
                    r_cuts=r_cuts,
                    fit_points=fit_points,
                    r_fit_max=tail_r_fit_max,
                    fit_window_mode=tail_fit_window_mode,
                    blend_points=blend_points,
                )
                idx_scan, _ = select_tail_cut_converged(
                    results,
                    charge_tol_rel=tail_scan_charge_tol_rel,
                    charge_tol_abs=tail_scan_charge_tol_abs,
                    delta_tol=tail_scan_delta_tol,
                    param_tol_rel=tail_scan_param_tol_rel,
                )
                if idx_scan is not None:
                    idx_cut = idx_scan
                else:
                    # Fallback policy if scan does not converge.
                    fallback = tail_auto_fallback.lower()
                    if fallback == "skip":
                        warnings.warn(
                            "Tail scan did not converge; skipping tail match.",
                            RuntimeWarning,
                        )
                        return n_r
                    if fallback == "last" and results:
                        idx_cut = int(results[-1]["idx_cut"])
            elif tail_auto:
                # (3.3) Auto-cut mode: pick first tail-like window meeting n/V criteria.
                idx_auto, _ = select_tail_cut(
                    r,
                    n_r,
                    n0,
                    v_eff=v_eff,
                    r_min=r_cut,
                    r_fraction=tail_auto_r_fraction,
                    rel_tol=tail_auto_rel_tol,
                    abs_tol=tail_auto_abs_tol,
                    v_tol=tail_auto_v_tol,
                    min_points=tail_auto_min_points,
                )
                if idx_auto is not None:
                    idx_cut = idx_auto
                elif tail_auto_fallback.lower() == "skip":
                    return n_r
            if 0 < idx_cut < r.size - 1:
                # (3.4) Final B3 splice: keep A3 inside, replace tail outside.
                # When requested, failure falls back to the unmodified A3 density
                # so production workflows can compare A3 vs B3 without losing the
                # previously validated pure-KS path.
                try:
                    n_r, _ = apply_tail_match(
                        r,
                        n_r,
                        n0,
                        mu_id,
                        temperature,
                        idx_cut,
                        fit_points=fit_points,
                        r_fit_max=tail_r_fit_max,
                        local_fit_width=params.get("tail_local_fit_width", None),
                        fit_window_mode=tail_fit_window_mode,
                        blend_points=blend_points,
                    )
                except Exception as exc:
                    if not tail_fallback_on_error:
                        raise
                    warnings.warn(
                        f"B3 tail match failed at r_cut={float(r[idx_cut]):.6f}; "
                        f"keeping original A3 density. reason={exc}",
                        RuntimeWarning,
                    )

        return n_r
