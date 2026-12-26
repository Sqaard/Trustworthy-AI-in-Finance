"""Small command-line smoke test for the Part 1 representation layer."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .representation import RepresentationBundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--levels", type=int, default=5)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    returns = rng.normal(0.0, 0.01, args.length)
    bundle = RepresentationBundle.from_returns(returns, levels=args.levels)
    print(json.dumps({"length": args.length, "levels": args.levels, "facts": bundle.facts}, indent=2))


if __name__ == "__main__":
    main()
