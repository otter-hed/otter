"""Bethkenhagen et al. carbon-ionization comparison"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from otter.data import REFERENCE_DATA
from otter.electronic import FullExternalConfig, solve_full_only
from otter.io.files import sha256_file
from otter.plotting import PALETTES, grid_figsize, save_figure, style_context

# =============================================================================
# User input
# =============================================================================
ELEMENT = "C"
TE_EV = 100.0
RHO_VALUES_G_CC = (
    0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
    0.8, 0.9, 1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2,
    2.1, 2.2, 2.3, 2.35, 2.4, 2.5, 2.55, 2.6, 2.7, 2.8, 2.9, 3, 3.2, 3.5, 3.8, 4,
    4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5, 5.2, 5.4, 5.5, 5.6, 5.8, 6, 8,
    10, 15, 20, 30, 50, 75, 100, 116, 136, 150, 185, 200, 216, 250, 270, 300, 320,
    350, 370, 400, 450,
)
over_write = {}
# =============================================================================


def main(**overrides):
    overrides = over_write | overrides
    state = {"rho_g_cc": RHO_VALUES_G_CC, "zbar": [], "zstar": []}
    for rho in RHO_VALUES_G_CC:
        aa = solve_full_only(configuration(rho, **overrides))
        if not aa["stage2_converged"]:
            raise RuntimeError(f"{ELEMENT}: full SCF failed at {TE_EV:g} eV, {rho:g} g/cm³.")
        if not np.isfinite([aa["zbar"], aa["zstar"]]).all():
            raise ValueError(f"Non-finite ionization at {rho:g} g/cm³.")
        state["zbar"].append(aa["zbar"])
        state["zstar"].append(aa["zstar"])
    published = load_published_curves() if ELEMENT == "C" and TE_EV == 100 else {}
    plot_comparison(state, published)
    plt.show()


REFERENCE_DIR = REFERENCE_DATA / "bethkenhagen_et_al_2020_carbon_ionization"
FIGURE_DIR = Path.cwd() / "benchmarks/outputs/bethkenhagen_et_al_2020_carbon_ionization/figures"


def load_published_curves() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load the checksummed digitization of published Figure 3."""
    manifest_path = REFERENCE_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != "otter_reference_manifest_v1"
        or manifest.get("dataset_id")
        != "bethkenhagen_et_al_2020_carbon_ionization"
        or str(manifest["source"]["doi"])
        != "10.1103/PhysRevResearch.2.023260"
    ):
        raise ValueError("Unexpected Bethkenhagen et al. reference manifest.")

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record in manifest["files"]:
        path = REFERENCE_DIR / str(record["file"])
        if sha256_file(path) != str(record["sha256"]):
            raise RuntimeError(f"Reference checksum mismatch: {path.name}.")
        values = np.loadtxt(path, delimiter=",", comments="#")
        if (
            values.ndim != 2
            or values.shape[1] != 2
            or np.any(~np.isfinite(values))
            or np.any(values[:, 0] <= 0.0)
            or np.any(np.diff(values[:, 0]) <= 0.0)
        ):
            raise ValueError(f"Malformed reference curve: {path.name}.")
        curves[str(record["label"])] = (values[:, 0], values[:, 1])
    return curves


def plot_comparison(
    state: dict[str, np.ndarray],
    published: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Plot Otter and published ionization diagnostics."""
    rho = np.asarray(state["rho_g_cc"], dtype=float)
    colors = PALETTES["bing"]
    styles = {
        "DFT-MD": (colors[2], ":", "o"),
        "Purgatorio": (colors[3], "--", None),
        "OPAL": (colors[4], "--", None),
        "ATOMIC": (colors[5], ":", None),
        "BU-EK": (colors[6], ":", None),
        "BU-SP": (colors[7], "-.", None),
        "BU-SP + Pauli blocking": ("0.48", "--", None),
    }

    with style_context("thesis", palette="bing"):
        fig, ax = plt.subplots(figsize=grid_figsize(1, 1))
        for label, (rho_ref, z_ref) in published.items():
            color, line_style, marker = styles[label]
            ax.plot(
                rho_ref,
                z_ref,
                color=color,
                ls=line_style,
                lw=1.75,
                marker=marker,
                ms=5.0 if marker else None,
                markerfacecolor="white" if marker else None,
                markeredgewidth=1.1 if marker else None,
                alpha=0.75,
                label=label,
            )
        ax.plot(
            rho,
            np.asarray(state["zbar"], dtype=float),
            color="#131313",
            lw=2.3,
            marker="o",
            ms=4.0,
            alpha=0.45,
            label=r"Otter $\overline{Z}=Z-Q_{\rm ion}(R_{\rm WS})$",
        )
        ax.plot(
            rho,
            np.asarray(state["zstar"], dtype=float),
            color=colors[1],
            lw=2.3,
            marker="o",
            ms=4.0,
            alpha=0.45,
            label=r"Otter $Z^*=n_e^0/n_i$",
        )
        ax.set(
            xscale="log",
            xlabel=r"$\rho$ [g cm$^{-3}$]",
            ylabel=f"{ELEMENT} ionization",
            title=rf"{ELEMENT} at $T_e={TE_EV:g}$ eV",
        )
        if published:
            ax.set(xlim=(0.09, 900.0), ylim=(3.55, 6.15), ylabel="carbon ionization",
                   title=r"Carbon at $T_e=100$ eV")
        ax.legend(ncol=2, fontsize="small", loc="best")
        fig.tight_layout()
        save_figure(
            fig,
            FIGURE_DIR / "bethkenhagen_2020_carbon_ionization",
        )


def configuration(rho, **over_write):
    return FullExternalConfig(
        element=ELEMENT, rho_g_cc=rho, temperature_ev=TE_EV,
        run_mode="full", **over_write,
    )


if __name__ == "__main__":
    main()

# sphinx_gallery_thumbnail_path = "_static/gallery_results/plot_bethkenhagen_et_al_2020_carbon_ionization/thumbnail.png"
