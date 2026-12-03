"""Starrett et al. CH1.36 mixture pair distributions"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from otter import PlasmaWorkflowConfig, solve_plasma_workflow
from otter.data import REFERENCE_DATA
from otter.io import save_npz_atomic
from otter.io.files import sha256_file
from otter.ionic.validation import validated_mixture
from otter.numerics.constants import KELVIN_TO_EV
from otter.plotting import PAIR_COLORS, grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
RHO_VALUES_G_CC = (2.94, 5.0, 15.0)
TE_VALUES_KK = (20, 50, 100)
TI_VALUES_KK = TE_VALUES_KK
STOICHIOMETRIC_COUNTS = (1.0, 1.36)
over_write = {}
# =============================================================================


def main(**overrides) -> None:
    states = solve_all_states(**overrides)
    plot_results(states)


PAIR_COLUMNS = {"CC": (0, 1), "CH": (4, 5), "HH": (2, 3)}
REFERENCE_DIR = REFERENCE_DATA / "starrett_et_al_2014_mixtures_fig3"


PAIR_ORDER = ("CC", "CH", "HH")


OUTPUT_DIR = (
    Path.cwd()
    / "benchmarks"
    / "outputs"
    / "starrett_et_al_2014_mixtures_fig3"
    / "gallery_recomputed"
)
FIGURE_DIR = (
    Path.cwd()
    / "benchmarks"
    / "outputs"
    / "starrett_et_al_2014_mixtures_fig3"
    / "figures"
)


def solve_state(
    rho_g_cc: float,
    temperature_kk: float,
    ion_temperature_kk=None,
    **overrides,
) -> tuple[tuple[float, float, float], dict[str, np.ndarray]]:
    """Run one complete AA -> pseudoatom -> mixture QOZ/HNC state."""
    started = time.perf_counter()
    ti_kk = temperature_kk if ion_temperature_kk is None else ion_temperature_kk
    temperature_ev = 1000.0 * temperature_kk * KELVIN_TO_EV
    config = PlasmaWorkflowConfig(
        elements=["C", "H"], counts=STOICHIOMETRIC_COUNTS, rho_g_cc=rho_g_cc,
        temperature_ev=temperature_ev, ion_temperature_ev=1000.0 * ti_kk * KELVIN_TO_EV,
        **(over_write | overrides),
    )
    workflow = solve_plasma_workflow(config)
    elapsed_s = time.perf_counter() - started
    electronic, ion = validated_mixture(
        workflow,
        species_symbols=("C", "H"),
        hnc_closure_tol=1e-4,
        hnc_tol=config.hnc_tol,
        mu_e_tol_ha=config.mu_e_tol,
    )
    r = np.asarray(ion["r"], dtype=float)
    gij = np.asarray(ion["gij_r"], dtype=float)
    if gij.ndim != 3 or gij.shape[:2] != (2, 2):
        raise ValueError(f"Unexpected gij array shape: {gij.shape}.")
    mask = r <= config.state_r_max_bohr
    species = [dict(entry) for entry in electronic["species"]]
    payload = {
        "schema_version": np.asarray("otter_gallery_starrett_fig3_v1"),
        "storage_profile": np.asarray("benchmark_analysis"),
        "rho_g_cc": np.asarray(float(rho_g_cc)),
        "temperature_kk": np.asarray(temperature_kk),
        "ion_temperature_kk": np.asarray(ti_kk),
        "temperature_ev": np.asarray(temperature_ev),
        "species_symbols": np.asarray(("C", "H")),
        "species_counts": np.asarray(STOICHIOMETRIC_COUNTS),
        "pair_labels": np.asarray(PAIR_ORDER),
        "r_bohr": r[mask],
        "g_ab": np.asarray(
            (gij[0, 0, mask], gij[0, 1, mask], gij[1, 1, mask])
        ),
        "zbar_partition": np.asarray(ion["zbar_partition"], dtype=float),
        "mu_ha": np.asarray(
            [float(dict(entry["result"])["mu"]) for entry in species]
        ),
        "root_residual_ha": np.asarray(
            float(dict(electronic["meta"])["final_mu_residual_max_ha"])
        ),
        "hnc_output_residual": np.asarray(
            float(ion["hnc_output_residual"])
        ),
        "hnc_closure_mismatch": np.asarray(
            float(ion["closure_transform_max_abs"])
        ),
        "producer_elapsed_s": np.asarray(elapsed_s),
    }
    return (float(rho_g_cc), temperature_kk, ti_kk), payload


def solve_all_states(**overrides) -> dict[tuple[float, float, float], dict[str, np.ndarray]]:
    """Calculate each density and temperature for Fig. 3."""
    loaded = {}
    for rho in RHO_VALUES_G_CC:
        for te, ti in zip(TE_VALUES_KK, TI_VALUES_KK, strict=True):
            key, payload = solve_state(rho, te, ti, **overrides)
            loaded[key] = payload
    for (rho, te, ti), payload in loaded.items():
        rho_token = f"{rho:.2f}".replace(".", "p")
        temperatures = f"T{te:g}" if te == ti else f"Te{te:g}_Ti{ti:g}"
        formula = "CH1p36" if tuple(STOICHIOMETRIC_COUNTS) == (1., 1.36) else f"C{STOICHIOMETRIC_COUNTS[0]:g}H{STOICHIOMETRIC_COUNTS[1]:g}"
        path = OUTPUT_DIR / f"{formula}_rho{rho_token}gcc_{temperatures}kK_otter.npz"
        save_npz_atomic(path, payload)
        print(f"[saved] {path}")
    return loaded


def plot_results(results):
    results = {(key if len(key) == 3 else (*key, key[1])): value for key, value in results.items()}
    equilibrium = {(rho, te) for rho, te, ti in results if te == ti}
    references = (published_curves(equilibrium, pair_order=PAIR_ORDER)
                  if tuple(STOICHIOMETRIC_COUNTS) == (1., 1.36) else {})
    print(
        f"{'rho':>6s} {'T[kK]':>6s} {'pair':>4s} "
        f"{'RMSE':>10s} {'MAE':>10s} {'max':>10s}"
    )
    for key in sorted(references):
        result = results[(*key, key[1])]
        r_model = np.asarray(result["r_bohr"], dtype=float)
        g_ab = np.asarray(result["g_ab"], dtype=float)
        for pair_index, pair in enumerate(PAIR_ORDER):
            r_ref, g_ref = references[key][pair]
            mask = (
                (r_ref >= r_model[0])
                & (r_ref <= min(6.0, float(r_model[-1])))
            )
            delta = np.interp(r_ref[mask], r_model, g_ab[pair_index]) - g_ref[mask]
            print(
                f"{key[0]:6.2f} {key[1]:6d} {pair:>4s} "
                f"{np.sqrt(np.mean(delta**2)):10.4e} "
                f"{np.mean(np.abs(delta)):10.4e} "
                f"{np.max(np.abs(delta)):10.4e}"
            )


    with style_context("thesis", palette="bing"):
        fig, axes = plt.subplots(
            len(RHO_VALUES_G_CC), len(TE_VALUES_KK), squeeze=False,
            figsize=grid_figsize(len(RHO_VALUES_G_CC), len(TE_VALUES_KK)),
            sharex=True,
            sharey=True,
        )
        for row, density in enumerate(RHO_VALUES_G_CC):
            for column, (temperature, ti) in enumerate(zip(TE_VALUES_KK, TI_VALUES_KK, strict=True)):
                axis = axes[row, column]
                key = (float(density), temperature)
                result = results[(*key, ti)]
                r_model = np.asarray(result["r_bohr"], dtype=float)
                g_model = np.asarray(result["g_ab"], dtype=float)
                for pair_index, pair in enumerate(PAIR_ORDER):
                    if ti == temperature and key in references:
                        r_ref, g_ref = references[key][pair]
                        axis.plot(
                            r_ref,
                            g_ref,
                            marker="o",
                            markersize=6.0,
                            markerfacecolor="none",
                            markeredgewidth=1.0,
                            color=PAIR_COLORS[pair],
                            linestyle="none",
                            alpha=0.75,
                        )
                    axis.plot(
                        r_model,
                        g_model[pair_index],
                        color=PAIR_COLORS[pair],
                        lw=1.4,
                    )
                axis.set(xlim=(-0.5, 6.0), ylim=(-0.05, 2.0))
                if row == 0:
                    axis.set_title(f"{temperature:g} kK" if ti == temperature else f"Te={temperature:g}, Ti={ti:g} kK")
                if column == 0:
                    axis.set_ylabel(
                        rf"$\rho={density:g}$ g cm$^{{-3}}$"
                        + "\n"
                        + r"$g_{ab}(r)$"
                    )
                if row == len(RHO_VALUES_G_CC) - 1:
                    axis.set_xlabel(r"$r$ [$a_{\rm B}$]")

        handles = [
            *(
                Line2D([], [], color=PAIR_COLORS[pair], lw=2.0, label=pair)
                for pair in PAIR_ORDER
            ),
            Line2D(
                [],
                [],
                color="0.35",
                marker="o",
                markersize=7.5,
                markeredgewidth=1.2,
                markerfacecolor="none",
                linestyle="none",
                label="Starrett Fig. 3 digitized",
            ),
            Line2D([], [], color="0.35", lw=2.0, label="Otter"),
        ]
        if not references:
            handles.pop(-2)
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=5,
            frameon=False,
        )
        formula = "".join(symbol + (rf"$_{{{n:g}}}$" if n != 1 else "")
                          for symbol, n in zip(("C", "H"), STOICHIOMETRIC_COUNTS, strict=True))
        title = f"{formula}: Starrett et al. (2014), Figure 3" if references else f"{formula} pair distributions"
        fig.suptitle(title, y=0.985)
        if references:
            fig.text(0.5, 0.006, "Reference data: Starrett et al. (2014), "
                     "doi:10.1103/PhysRevE.90.033110.", ha="center", va="bottom", fontsize=7.5)
        fig.tight_layout(
            rect=(0.0, 0.025, 1.0, 0.90),
            pad=0.45,
            w_pad=0.25,
            h_pad=0.25,
        )

        save_figure(
            fig,
            FIGURE_DIR / "starrett_et_al_2014_mixtures_fig3",
            close=False,
        )

    plt.show()


def state_key(record: dict[str, Any]) -> tuple[float, int]:
    return float(record["rho_g_cc"]), int(record["temperature_kk"])


def load_reference(
    path: Path, *, pair_order
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read the two-header, six-column Figure 3 digitization."""
    data = np.atleast_2d(
        np.asarray(np.genfromtxt(path, delimiter=",", skip_header=2), dtype=float)
    )
    if data.shape[1] != 6:
        raise ValueError(f"Expected six columns in {path}, got {data.shape}.")
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pair in pair_order:
        r_column, g_column = PAIR_COLUMNS[pair]
        r = data[:, r_column]
        g = data[:, g_column]
        mask = np.isfinite(r) & np.isfinite(g) & (r >= 0.0)
        r = r[mask]
        g = g[mask]
        order = np.argsort(r)
        r = r[order]
        g = g[order]
        unique_r = np.unique(r)
        curves[pair] = (
            unique_r,
            np.asarray([np.mean(g[r == value]) for value in unique_r]),
        )
    return curves


def published_curves(states, *, pair_order):
    """Read the checksummed Figure 3 digitizations for the requested states."""
    curves = {}
    manifest = json.loads((REFERENCE_DIR / "manifest.json").read_text())
    if manifest["reference_id"] != REFERENCE_DIR.name or len(manifest["files"]) != 9:
        raise ValueError("Invalid Figure 3 reference manifest.")
    for record in manifest["files"]:
        key = state_key(record)
        if key in states:
            path = REFERENCE_DIR / record["file"]
            if sha256_file(path) != record["sha256"]:
                raise RuntimeError(f"Checksum mismatch for {path.name}.")
            curves[key] = load_reference(path, pair_order=pair_order)
    return curves


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_starrett_et_al_2014_mixtures_fig3/thumbnail.png"
