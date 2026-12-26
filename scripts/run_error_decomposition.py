"""Run the deterministic Part 10 error-decomposition example."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from financial_xai.error_decomposition import decompose_attribution_error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The three vectors stand for an estimated attribution, the exact oracle
    # under recovered event boundaries, and the exact oracle under original
    # boundaries. They are deliberately non-collinear to expose cancellation.
    result = decompose_attribution_error(np.array([0.8, -0.1, 0.5]), np.array([0.7, 0.0, 0.3]), np.array([0.4, 0.2, 0.2]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(result.norms(), indent=2))


if __name__ == "__main__":
    main()
