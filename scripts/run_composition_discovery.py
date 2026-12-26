"""Run E4 ordered composition discovery on the E1 development panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.discovery import fit_thresholds, load_asset_series, select_assets
from financial_xai.compositions import discover_sequences, mask_events, split_events


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--train-end", default="2020-12-31")
    parser.add_argument("--end-date", default="2023-12-29")
    parser.add_argument("--min-length", type=int, default=1500)
    parser.add_argument("--n-null", type=int, default=199)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--null-mode", choices=("block", "iid", "circular"), default="block")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    series = load_asset_series(args.data_dir, end_date=args.end_date)
    selected, rejected = select_assets(series, min_length=args.min_length)
    thresholds = fit_thresholds(selected, train_end=args.train_end)
    events = []
    for item in selected.values():
        end_index = max(i for i, date in enumerate(item.dates) if date <= args.train_end)
        events.extend(split_events(mask_events(item, thresholds), train_end_index=end_index))
    stats = discover_sequences(
        events,
        n_null=args.n_null,
        block_size=(None if args.block_size <= 0 else args.block_size),
        circular_shift=args.null_mode == "circular",
    )
    payload = {"assets": sorted(selected), "rejected_short_assets": rejected, "thresholds": thresholds, "n_events": len(events), "stats": [item.to_dict() for item in stats]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
