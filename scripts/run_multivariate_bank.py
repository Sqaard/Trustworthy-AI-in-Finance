"""Run a small factor-parent multivariate Pattern Bank example."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from financial_xai.multivariate import FactorPatternBank


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panel = FactorPatternBank().generate(np.array([0.6, 0.9, 1.1, 1.4]), seed=7, length=512)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(panel.metadata(), indent=2), encoding="utf-8")
    print(json.dumps(panel.metadata(), indent=2))


if __name__ == "__main__":
    main()
