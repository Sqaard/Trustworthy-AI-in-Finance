"""Run leave-one-out market-factor residual control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.discovery import load_asset_series, select_assets
from financial_xai.factor import leave_one_out_factor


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
    factors = leave_one_out_factor(selected, train_end=args.train_end)
    payload = {"assets": sorted(factors), "rejected_short_assets": rejected, "rows": [item.to_dict() for item in factors.values()]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
