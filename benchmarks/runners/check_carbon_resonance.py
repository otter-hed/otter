"""Check the carbon p peak on its converged potential by two energy measures.

Run from a source checkout with
`poetry run python benchmarks/runners/check_carbon_resonance.py`.
"""
from pathlib import Path
import json

from otter.electronic import FullExternalConfig
from otter.io.files import repository_root

import sys
sys.path.insert(0, str(repository_root(__file__)))
from benchmarks.runners.gallery.plot_carbon_resonance_dos import check_peak

ROOT = Path(__file__).resolve().parents[2]


def main():
    _, record = check_peak(FullExternalConfig("C", 1., 1.), (0.0001, 0.0020))
    output = ROOT / "benchmarks/outputs/carbon_resonance_dos"
    output.mkdir(parents=True, exist_ok=True)
    (output / "checks.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
