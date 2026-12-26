"""Compute paired statistics from the Part 9 benchmark CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from financial_xai.statistics import paired_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.input.open("r", encoding="utf-8", newline="")))
    output = {}
    for model in sorted({row["model"] for row in rows}):
        exact = {row["scenario"] + "|" + row["seed"]: float(row["mae"]) for row in rows if row["model"] == model and row["method"] == "exact_shapley"}
        permutation = {row["scenario"] + "|" + row["seed"]: float(row["mae"]) for row in rows if row["model"] == model and row["method"] == "permutation"}
        keys = sorted(set(exact) & set(permutation))
        output[model] = paired_summary([permutation[key] for key in keys], [exact[key] for key in keys])
        output[model]["n_pairs"] = len(keys)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
