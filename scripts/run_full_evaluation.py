"""Run the consolidated Financial XAI-Units evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.benchmark import run_benchmark
from financial_xai.evaluation import evaluate_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_rows(run_benchmark())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
