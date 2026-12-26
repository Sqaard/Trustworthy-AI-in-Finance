"""Run XAI-Units on exploratory calibrated financial mechanisms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.benchmark import run_benchmark, summarize, write_rows
from financial_xai.pattern_bank import PatternBank, PatternParameters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    bank = PatternBank(PatternParameters(**calibration["parameters"]))
    scenarios = [
        ("DRIFT", "VOLATILITY_CLUSTER", "SHOCK", "LEVERAGE"),
        ("DRIFT", "SHOCK"),
        ("VOLATILITY_CLUSTER", "LEVERAGE"),
        ("SHOCK", "LEVERAGE"),
    ]
    rows = run_benchmark(scenarios=scenarios, seeds=(7, 11, 19), length=8, n_permutations=128, bank=bank)
    write_rows(rows, args.output)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summarize(rows), indent=2), encoding="utf-8")
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
