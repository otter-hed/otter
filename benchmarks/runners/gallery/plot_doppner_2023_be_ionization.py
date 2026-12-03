"""Beryllium ionization: Döppner et al. (2023)"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from otter.data import REFERENCE_DATA
from otter.electronic import FullExternalConfig, solve_full_only
from otter.io.files import sha256_file
from otter.plotting import PALETTES, grid_figsize, save_figure, set_style

# =============================================================================
# User input
# =============================================================================
ELEMENT = "Be"
TE_VALUES_EV = (50, 100, 150)
RHO_VALUES_G_CC = (1, 3, 6, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70)
over_write = {}
# =============================================================================


def main(**overrides) -> None:
    overrides = over_write | overrides
    rows = []
    for te in TE_VALUES_EV:
        for rho in RHO_VALUES_G_CC:
            config = FullExternalConfig(
                element=ELEMENT, rho_g_cc=rho, temperature_ev=te, run_mode="full",
                **overrides,
            )
            started = time.perf_counter()
            aa = solve_full_only(config)
            if not aa["stage2_converged"]:
                raise RuntimeError(f"{ELEMENT}: full SCF failed at {te:g} eV, {rho:g} g/cm³.")
            rows.append({
                "te_ev": te, "rho_g_cc": rho, "zbar": aa["zbar"], "zstar": aa["zstar"],
                "mu_ha": aa["mu"], "threshold_state_status": aa["threshold_state_status"],
                "elapsed_s": time.perf_counter() - started,
            })
    if not rows:
        raise ValueError("Select at least one electron temperature and density.")
    data = {field: np.array([row[field] for row in rows]) for field in rows[0]}
    if not all(np.isfinite(data[key]).all() for key in ("zbar", "zstar", "mu_ha")):
        raise ValueError("The ionization scan contains non-finite results.")
    show_results(data, xc_model=config.xc_model,
                 requested=len(TE_VALUES_EV) * len(RHO_VALUES_G_CC))


PACKAGE = "doppner_2023_be_ionization"


def load_reference() -> list[dict]:
    """Verify and parse ragged two-column series, never treating blanks as zero."""
    directory = REFERENCE_DATA / "doppner_2023_Be_ionization_fig3a"
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / manifest["file"]
    if sha256_file(path) != manifest["sha256"]:
        raise ValueError("Be reference checksum mismatch")
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    curves = []
    for series in manifest["series"]:
        i, j = series["columns"]
        if rows[0][i] != series["header"] or [rows[1][i], rows[1][j]] != ["rho", "Zbar"]:
            raise ValueError("Be reference column mapping changed")
        values = []
        for row in rows[2:]:
            if bool(row[i]) != bool(row[j]):
                raise ValueError("Incomplete reference coordinate pair")
            if row[i]:
                values.append((float(row[i]), float(row[j])))
        array = np.asarray(values)
        if (len(array) != series["points"] or not np.all(np.isfinite(array))
                or not np.all(np.diff(array[:, 0]) > 0)):
            raise ValueError("Invalid Be reference series")
        curves.append({**series, "rho": array[:, 0], "z": array[:, 1]})
    return curves


def plot_comparison(data: dict[str, np.ndarray], references: list[dict]):
    """Use the Bethkenhagen gallery's Otter/reference visual convention."""
    set_style("thesis", palette="bing")
    colors = PALETTES["bing"]
    reference_styles = {
        "DFT-MD": (colors[2], ":", "o"),
        "Stewart-Pyatt": (colors[3], "-.", None),
        "OPAL": (colors[4], "--", None),
    }
    temperatures = np.unique(data["te_ev"])
    fig, axes = plt.subplots(1, len(temperatures), figsize=grid_figsize(1, len(temperatures)),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, temperature in zip(axes, temperatures, strict=True):
        mask = data["te_ev"] == temperature
        rho = np.unique(data["rho_g_cc"])
        indices = np.searchsorted(rho, data["rho_g_cc"][mask])
        resolved = data["threshold_state_status"][mask] == "resolved"
        for field, label, color in (
            ("zbar", r"Otter $\overline{Z}_{\rm AA,WS}$", "#131313"),
            ("zstar", r"Otter $Z^*$", colors[1]),
        ):
            y = data[field][mask]
            plotted = np.full(rho.size, np.nan)
            plotted[indices] = np.where(resolved, y, np.nan)
            ax.plot(rho, plotted, color=color, ls="-", lw=2.3,
                    alpha=0.45, marker="o", ms=4.0, label=label)
            if np.any(~resolved):
                ax.scatter(rho[indices[~resolved]], y[~resolved], color=color, marker="x", zorder=5)
        for reference in references:
            t_ref = reference["temperature_ev"]
            if t_ref != temperature and not (temperature == 150 and t_ref == 160):
                continue
            method = reference["method"]
            label = method + (" (160 eV)" if t_ref == 160 else "")
            color, line_style, marker = reference_styles[method]
            ax.plot(reference["rho"], reference["z"],
                    color=color, ls=line_style, lw=1.75,
                    marker=marker, ms=5.0 if marker else None,
                    markerfacecolor="white" if marker else None,
                    markeredgewidth=1.1 if marker else None,
                    alpha=0.75, label=label)
        ax.set(title=rf"{ELEMENT}: $T_e={temperature:g}$ eV", xlabel=r"$\rho$ (g cm$^{-3}$)",
               xlim=(0, max(72 if ELEMENT == "Be" else 0, 1.03 * rho.max())))
        ax.legend(ncol=1 if temperature == 150 else 2, fontsize="small",
                  loc="best", columnspacing=0.8, handlelength=1.8)
    axes[0].set_ylabel(f"Ionization (electrons per {ELEMENT})")
    fig.tight_layout()
    return fig


def show_results(data, *, xc_model, requested):
    references = load_reference() if ELEMENT == "Be" else []
    fig = plot_comparison(data, references)
    save_figure(fig, Path.cwd() / "benchmarks/outputs" / PACKAGE / "figures" / f"{ELEMENT.lower()}_ionization")
    statuses, counts = np.unique(data["threshold_state_status"], return_counts=True)
    threshold = ", ".join(f"{key}={value}" for key, value in zip(statuses, counts, strict=True))
    print(f"QM ion-sphere, XC={xc_model}")
    print(f"Full SCF: {len(data['zbar'])}/{requested}; threshold: {threshold}; failed={requested - len(data['zbar'])}")
    if np.any(data["threshold_state_status"] != "resolved"):
        print("Crosses mark non-resolved threshold states.")
    print(
        f"{'T [eV]':>8} {'rho [g/cc]':>12} {'Zbar AA,WS':>12} {'Zstar':>10} {'mu [Ha]':>12} {'threshold':>12} {'time [s]':>10}"
    )
    for i in range(data["zbar"].size):
        print(f"{data['te_ev'][i]:8g} {data['rho_g_cc'][i]:12g} {data['zbar'][i]:12.6f} "
              f"{data['zstar'][i]:10.6f} {data['mu_ha'][i]:12.6f} "
              f"{data['threshold_state_status'][i]:>12} {data['elapsed_s'][i]:10.2f}")


if __name__ == "__main__":
    main()


# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_doppner_2023_be_ionization/thumbnail.png"
