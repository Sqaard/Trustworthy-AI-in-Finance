"""Run the Part 9 synthetic XAI-Units benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.benchmark import run_benchmark, summarize, write_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--permutations", type=int, default=128)
    args = parser.parse_args()
    rows = run_benchmark(length=args.length, n_permutations=args.permutations)
    write_rows(rows, args.output)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summarize(rows), indent=2), encoding="utf-8")
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
