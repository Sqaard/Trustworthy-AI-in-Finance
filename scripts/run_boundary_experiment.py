"""Run the controlled boundary perturbation experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.boundary_experiment import run_boundary_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row.to_dict() for row in run_boundary_experiment()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
