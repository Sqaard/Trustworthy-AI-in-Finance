"""Run the known-world shock sensitivity curve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.validation import shock_sensitivity_curve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    args = parser.parse_args()
    result = shock_sensitivity_curve(replicates=args.replicates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
