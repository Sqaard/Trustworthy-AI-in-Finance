"""Run known-world detector validation and write a JSON result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from financial_xai.validation import make_known_world, permutation_negative_control_details, validate_known_world


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    world = make_known_world()
    positive = {key: value.to_dict() for key, value in validate_known_world(world).items()}
    negative_details = permutation_negative_control_details(world)
    negative = {key: value.to_dict() for key, value in negative_details["metrics"].items()}
    payload = {"world": dict(world.metadata), "positive": positive, "permutation_negative": negative, "negative_control_details": {key: value for key, value in negative_details.items() if key != "metrics"}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
