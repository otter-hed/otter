"""Run the calculation stage of the CH2 benchmark from a source checkout."""
import json
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks.runners.gallery import plot_ch2_hnc_md as case
    options = json.loads(os.environ.get("OTTER_CH2_SETTINGS", "{}"))
    # Preserve the physical overrides accepted by the batch entry point.
    for key, name in (("temperatures_ev", "TE_VALUES_EV"), ("ti_over_te", "TI_OVER_TE"),
                      ("rho_g_cc", "RHO_G_CC")):
        if key in options:
            setattr(case, name, options[key])
    controls = case.MD_SETTINGS | options.get("md", {})
    case.calculate_cases(controls, **options.get("over_write", {}))
    if case.RUN_MD and (output := os.environ.get("OTTER_CH2_COLLECT")):
        case.save_npz_atomic(output, case.collect_results(controls))
