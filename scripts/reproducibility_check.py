"""Release gate for the committed Financial XAI-Units artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


REQUIRED = (
    "README.md",
    "pyproject.toml",
    "docs/RESEARCH_PROTOCOL.md",
    "docs/LITERATURE_MAP.md",
    "reports/calibration_44etf.json",
    "reports/known_world_validation.json",
    "reports/xai_units_summary.json",
    "reports/error_decomposition.json",
    "reports/part12_report.md",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    missing = [path for path in REQUIRED if not (root / path).exists()]
    if missing:
        raise SystemExit(f"missing release files: {missing}")
    test = subprocess.run(["python", "-m", "pytest", "-q"], cwd=root, capture_output=True, text=True, check=False)
    if test.returncode:
        raise SystemExit(test.stdout + "\n" + test.stderr)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    manifest = {
        "release": "0.1.0-part13",
        "source_commit_before_manifest": commit,
        "tests": test.stdout.strip().splitlines()[-1] if test.stdout.strip() else "",
        "files": {path: sha256(root / path) for path in REQUIRED},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
