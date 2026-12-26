"""Run synthetic quality evaluation from a calibration JSON file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.calibration import fit_pattern_parameters
from financial_xai.discovery import load_asset_series, select_assets
from financial_xai.pattern_bank import PatternBank, PatternParameters
from financial_xai.quality import evaluate_pattern_bank_quality


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--train-end", default="2020-12-31")
    parser.add_argument("--end-date", default="2023-12-29")
    parser.add_argument("--min-length", type=int, default=1500)
    parser.add_argument("--paths", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    loaded = load_asset_series(args.data_dir, end_date=args.end_date)
    selected, _ = select_assets(loaded, min_length=args.min_length)
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    bank = PatternBank(PatternParameters(**calibration["parameters"]))
    report = evaluate_pattern_bank_quality(selected, bank, active=("DRIFT", "VOLATILITY_CLUSTER", "SHOCK", "LEVERAGE"), n_paths=args.paths, length=1024)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
