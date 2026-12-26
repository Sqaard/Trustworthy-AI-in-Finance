"""Run E5 stability checks for exploratory top compositions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.discovery import load_asset_series, select_assets
from financial_xai.stability import stability_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--train-end", default="2020-12-31")
    parser.add_argument("--end-date", default="2023-12-29")
    parser.add_argument("--min-length", type=int, default=1500)
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    loaded = load_asset_series(args.data_dir, end_date=args.end_date)
    selected, rejected = select_assets(loaded, min_length=args.min_length)
    rows = stability_rows(selected, train_end=args.train_end, sequences=args.sequences)
    payload = {"assets": sorted(selected), "rejected_short_assets": rejected, "rows": [row.to_dict() for row in rows]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
