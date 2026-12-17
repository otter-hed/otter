"""Verify localized finite-box orbitals by collocation in r, in atomic units.

Run with the Libxc extra from a source checkout. Each reference uses the
same final potential and outer wall as the AA calculation. A supplied
orbital and energy seed the iteration, and the radial nodes identify the
converged branch. This check does not search for missing levels.
"""
from dataclasses import replace

import numpy as np
from scipy.integrate import simpson, solve_bvp
from scipy.interpolate import CubicSpline

from otter.electronic import (
    FullExternalConfig,
    solve_full_only,
    solve_full_then_external,
)


# =============================================================================
# User input
# =============================================================================
TE_EV = 10.0
STATES = (("Be", 10.0), ("Al", 2.7))  # Element and mass density in g/cm^3
over_write = {"xc_model": "lda_pw"}  # Match the Be and Al reference states.
# =============================================================================


def _moments(r, potential, ell, energy, p, dp):
    """Evaluate the two kinetic energies and their surface term in Ha."""
    norm = simpson(p**2, x=r)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid radial norm.")
    # Integrate Starrett & Saumon (2014), p. 40, Eq. (A4), by parts on
    # [a, b]. For P = r R, K_s - K_g = -[P r R']_a^b / (2 integral P^2 dr).
    slope = dp - p / r
    spectral = simpson((energy - potential) * p**2, x=r) / norm
    gradient = simpson(slope**2 + ell * (ell + 1) * (p / r)**2, x=r) / (2 * norm)
    surface = (p[0] * slope[0] - p[-1] * slope[-1]) / (2 * norm)
    # Exclude numerical noise in the evanescent tail of these localized states.
    signs = np.signbit(p[np.abs(p) > 1e-8 * np.max(np.abs(p))])
    return dict(
        energy=energy, norm=norm, nodes=int(np.count_nonzero(np.diff(signs))),
        spectral=spectral, gradient=gradient, surface=surface,
        residual=spectral - gradient - surface,
    )


def _collocation(r, potential, charge, ell, energy, radial, tol):
    """Solve Eq. (A4) directly with P(b) = 0 and a regular Coulomb core."""
    regular = CubicSpline(r, potential + charge / r)

    def equation(x, y, eigenvalue):
        v = regular(x) - charge / x
        factor = ell * (ell + 1) / x**2 + 2 * (v - eigenvalue[0])
        return np.vstack((y[1], factor * y[0]))

    a = r[0]
    s = -charge / (ell + 1)

    def boundary(left, right, eigenvalue):
        # Match powers in (A4) for P = r^(l+1) (1 + s r + c r^2 + ...).
        # Replacing the regular potential at zero by its value at a costs O(a^3)
        # in the parenthesis for a smooth core.
        c = (regular(a) - eigenvalue[0] - charge * s) / (2 * ell + 3)
        p = a**(ell + 1) * (1 + s * a + c * a**2)
        dp = a**ell * (ell + 1 + (ell + 2) * s * a + (ell + 3) * c * a**2)
        return np.array([left[0] - p, left[1] - dp, right[0]])

    seed = r * radial * (a**ell / radial[0])
    guess = np.vstack((seed, CubicSpline(r, seed)(r, 1)))
    sol = solve_bvp(equation, boundary, r, guess, p=[energy], tol=tol, max_nodes=50000)
    if not sol.success:
        raise RuntimeError(sol.message)
    x = np.linspace(np.sqrt(a), np.sqrt(r[-1]), 32001)**2
    result = _moments(x, regular(x) - charge / x, ell, sol.p[0], *sol.sol(x))
    result["max_rms_residual"] = float(max(sol.rms_residuals))
    return result


def check_orbital(r, potential, charge, ell, index, energy, radial):
    """Check one R(r) against two collocation tolerances on the same interval.

    Radii are in Bohr, energies in Ha and index counts radial nodes from zero.
    The energy and kinetic limits apply to the localized Be and Al shells.
    Reserve one tenth of each limit for changes in the reference solution.
    """
    dp = radial + r * CubicSpline(r, radial)(r, 1)
    trial = _moments(r, potential, ell, energy, r * radial, dp)
    coarse, fine = (
        _collocation(r, potential, charge, ell, energy, radial, tol)
        for tol in (2e-8, 2e-9)
    )
    for state in (trial, coarse, fine):
        if state["nodes"] != index:
            raise ValueError(f"Expected {index} radial nodes, found {state['nodes']}.")
        if not abs(state["residual"]) < 5e-5:
            raise ValueError(f"Kinetic identity failed in Ha: {state}")
    if not abs(trial["norm"] - 1) < 2e-6:
        raise ValueError(f"Invalid orbital norm: {trial['norm']}")
    for key, limit in (("energy", 2e-5), ("spectral", 5e-5), ("gradient", 5e-5)):
        if not abs(fine[key] - coarse[key]) < limit / 10:
            raise ValueError(f"Unresolved reference {key} in Ha: {coarse}, {fine}")
        if not abs(trial[key] - fine[key]) < limit:
            raise ValueError(f"Excessive {key} error in Ha: {trial}, {fine}")
    return trial, coarse, fine


def main():
    for element, rho_g_cc in STATES:
        cfg = FullExternalConfig(element, TE_EV, rho_g_cc, **over_write)
        full = solve_full_only(cfg)
        if not full["converged"] or full["threshold_state_status"] != "resolved":
            raise RuntimeError(f"Unresolved full state for {element}.")
        if full["zero_tail_bound_meta"]["applied"]:
            raise ValueError("The reference assumes a finite Dirichlet wall.")
        np.testing.assert_array_equal(full["r_bound"], full["r"])
        reused = solve_full_then_external(replace(cfg, full_result_init=full))
        if not reused["full_result_reused"] or not reused["ext_status"]["converged"]:
            raise RuntimeError(f"External continuation failed for {element}.")
        for key in (
            "bound_energy_ha", "bound_wavefunction_r", "bound_fd", "bound_occ_deg_fd",
            "bound_orbital_density_r", "ion_orbital_density_r", "n_bound", "n_ion",
            "dos_energy_ha", "dos_bound", "dos_bound_fd", "dos_bound_ws",
        ):
            np.testing.assert_array_equal(reused[key], full[key], err_msg=key)
        energies = full["bound_energy_ha"]
        shells = [(int(full["bound_l_list"][i]), j)
                  for i, j in zip(*np.nonzero(np.isfinite(energies)))]
        expected = {"Be": [(0, 0)], "Al": [(0, 0), (0, 1), (1, 0)]}
        if shells != expected[element]:
            raise ValueError(f"Unexpected {element} spectrum in Ha: {energies}")
        for i, j in zip(*np.nonzero(np.isfinite(energies))):
            ell = int(full["bound_l_list"][i])
            trial, coarse, fine = check_orbital(
                full["r"], full["v_full"], full["meta"]["Z"], ell, j,
                energies[i, j], full["bound_wavefunction_r"][i, j],
            )
            print(
                f"{element} {ell + j + 1}{'spdf'[ell]}  "
                f"dE={trial['energy'] - fine['energy']:.3e} Ha  "
                f"dK={trial['spectral'] - fine['spectral']:.3e} Ha/electron  "
                f"surface={trial['surface']:.3e} Ha  "
                f"residual={trial['residual']:.3e} Ha  "
                f"reference dE={fine['energy'] - coarse['energy']:.3e} Ha"
            )


if __name__ == "__main__":
    main()
