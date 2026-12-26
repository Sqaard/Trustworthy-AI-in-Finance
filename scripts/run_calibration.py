"""Fit exploratory Pattern Bank parameters on development returns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.calibration import fit_pattern_parameters
from financial_xai.discovery import load_asset_series, select_assets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--train-end", default="2020-12-31")
    parser.add_argument("--end-date", default="2023-12-29")
    parser.add_argument("--min-length", type=int, default=1500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    loaded = load_asset_series(args.data_dir, end_date=args.end_date)
    selected, rejected = select_assets(loaded, min_length=args.min_length)
    result = fit_pattern_parameters(selected, train_end=args.train_end)
    payload = result.to_dict()
    payload["rejected_short_assets"] = list(rejected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
