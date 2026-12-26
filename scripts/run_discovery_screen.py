"""Run the E1 multi-view detector screen on the selected asset histories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.discovery import load_asset_series, run_screen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--train-end", default="2020-12-31")
    parser.add_argument("--validation-end", default="2021-12-31")
    parser.add_argument("--end-date", default="2023-12-29")
    parser.add_argument("--min-length", type=int, default=1500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    series = load_asset_series(args.data_dir, end_date=args.end_date)
    screen = run_screen(series, train_end=args.train_end, validation_end=args.validation_end, min_length=args.min_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(screen.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(screen.to_dict(), indent=2))


if __name__ == "__main__":
    main()
