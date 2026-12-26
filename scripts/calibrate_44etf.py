"""Calibrate Part 7 thresholds on a supplied local ETF directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.market import calibrate_panel, load_return_panel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--train-end", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panel = load_return_panel(args.data_dir)
    summary = calibrate_panel(panel, train_end=args.train_end, source_files=[path.name for path in sorted(args.data_dir.glob("*.csv"))])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()
