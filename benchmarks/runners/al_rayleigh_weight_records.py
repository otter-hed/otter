"""Regenerate the compact multi-density Rayleigh benchmark archive."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any
import numpy as np
import otter
from otter.io.state import StateExportOptions, build_state_arrays


SCHEMA = "otter_al_rayleigh_weight_10ev_v2"
ROOT = Path(__file__).resolve().parents[2]



def pack_workflow(
    workflow: dict[str, Any],
    rho_g_cc: float,
    elapsed_s: float,
    *,
    element,
    te_ev,
    ti_ev,
) -> dict[str, np.ndarray]:
    """Extract the three factors needed by the historical scan format."""
    exported = build_state_arrays(
        workflow,
        options=StateExportOptions(
            profile="ion_structure",
        ),
    )
    k = np.asarray(exported["k_bohr_inv"], dtype=float)
    q = np.asarray(exported["q_k"], dtype=float)[0]
    f = np.asarray(exported["f_k"], dtype=float)[0]
    sii = np.asarray(exported["sij_k"], dtype=float)[0, 0]
    if not (k.shape == q.shape == f.shape == sii.shape):
        raise ValueError("q, f, Sii and k do not share a reciprocal grid.")
    electronic = workflow["electronic"]["species"][0]["result"]
    ion = dict(workflow["ion"])
    return {
        "schema_version": np.asarray(SCHEMA),
        "storage_profile": np.asarray("gallery_analysis"),
        "element": np.asarray(element),
        "rho_g_cc": np.asarray(float(rho_g_cc)),
        "te_ev": np.asarray(te_ev),
        "ti_ev": np.asarray(ti_ev),
        "k_bohr_inv": k,
        "q_k": q,
        "f_k": f,
        "sii_k": sii,
        "mu_ha": np.asarray(float(electronic["mu"])),
        "zbar": np.asarray(np.asarray(ion["zbar_qoz"]).item()),
        "elapsed_s": np.asarray(float(elapsed_s)),
    }


def main() -> None:
    from examples.runners import plot_al_rayleigh_weight as example

    started = time.perf_counter()
    states = []
    ions = []
    for rho in example.RHO_VALUES_G_CC:
        state_started = time.perf_counter()
        plasma = otter.Plasma(
            formula=example.ELEMENT,
            rho_g_cc=rho,
            Te_ev=example.TE_EV,
            Ti_ev=example.TI_EV,
            **example.over_write,
        )
        result = plasma.solve()
        ions.append((rho, result["ion"]))
        states.append(pack_workflow(
            result, rho, time.perf_counter() - state_started, element=example.ELEMENT,
            te_ev=example.TE_EV, ti_ev=example.TI_EV,
        ))
    payload = {
        "schema_version": np.asarray(SCHEMA),
        "storage_profile": np.asarray("gallery_analysis"),
        "state_count": np.asarray(len(states)),
        "rho_values_g_cc": np.asarray(example.RHO_VALUES_G_CC),
        "producer_elapsed_s": np.asarray(time.perf_counter() - started),
    }
    for i, state in enumerate(states):
        payload.update({f"state_{i}_{key}": value for key, value in state.items()
                        if key != "schema_version"})
    directory = example.OUTPUT_DIR / "recomputed"
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f"{example.ELEMENT}_Te{example.TE_EV:g}eV_rayleigh.npz", **payload)
    example.plot(ions)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
