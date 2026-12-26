"""Build a compact Part 12 report from committed JSON artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def svg_summary(summary: list[dict[str, object]]) -> str:
    width, height = 720, 260
    bars = []
    max_value = max(float(row["mae_mean"]) for row in summary) or 1.0
    bar_width = 110
    for i, row in enumerate(summary):
        x = 35 + i * (bar_width + 25)
        value = float(row["mae_mean"])
        h = 170 * value / max_value
        y = 200 - h
        label = f"{row['model']}:{row['method']}"
        bars.append(f'<rect x="{x}" y="{y:.2f}" width="{bar_width}" height="{h:.2f}" fill="#3978a8"/><text x="{x + bar_width/2}" y="220" text-anchor="middle" font-size="10">{label}</text><text x="{x + bar_width/2}" y="{y - 5:.2f}" text-anchor="middle" font-size="10">{value:.2e}</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><text x="360" y="20" text-anchor="middle" font-family="sans-serif" font-size="14">Mean attribution MAE by model and method</text><line x1="30" y1="200" x2="700" y2="200" stroke="#222"/>{"".join(bars)}</svg>'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("reports"))
    args = parser.parse_args()
    calibration = load(args.root / "calibration_44etf.json")
    known = load(args.root / "known_world_validation.json")
    summary = load(args.root / "xai_units_summary.json")
    stats = load(args.root / "xai_units_stats.json")
    decomposition = load(args.root / "error_decomposition.json")
    report = f"""# Financial XAI-Units Part 12 report

## Scope

This report is generated from committed artifacts. It covers the foundation, primitive contracts, Pattern Bank, typed grammar, exact oracles, attribution adapters, current 44-file calibration screen, known-world validation, the first synthetic benchmark, error decomposition, and paired statistics.

## Market calibration

The strict common-date loader found **{calibration['assets']} assets** and **{calibration['observations']} common return rows**. **{calibration['development_observations']} rows** through `{calibration['train_end']}` were used for threshold fitting. This alignment is intentionally documented because it differs from the earlier local 44-ETF report.

Thresholds were {json.dumps(calibration['thresholds'], indent=2)}.

## Known-world detector validation

Shock sensitivity was {known['positive']['SHOCK']['recall']:.3f} with precision {known['positive']['SHOCK']['precision']:.3f}. Drawdown-depth sensitivity was {known['positive']['DRAWDOWN_DEPTH']['recall']:.3f} with precision {known['positive']['DRAWDOWN_DEPTH']['precision']:.3f}. The permutation negative control produced {known['permutation_negative']['SHOCK']['fp']} Shock and {known['permutation_negative']['DRAWDOWN_DEPTH']['fp']} Drawdown false-positive points. These results support calibration work and do not establish validated primitives.

## Synthetic XAI-Units

The first run contains 42 units per model and method. Exact Shapley is the reference. Mean results are shown below.

| Model | Method | MAE | RMSE | Mean completeness residual |
|---|---|---:|---:|---:|
""" + "\n".join(f"| {row['model']} | {row['method']} | {row['mae_mean']:.3e} | {row['rmse_mean']:.3e} | {row['completeness_abs_mean']:.3e} |" for row in summary) + f"""

The paired bilinear permutation MAE difference relative to exact Shapley was {stats['bilinear']['bootstrap']['estimate']:.3e}, with bootstrap interval [{stats['bilinear']['bootstrap']['lower']:.3e}, {stats['bilinear']['bootstrap']['upper']:.3e}]. This is a Monte Carlo approximation result for the declared game, not evidence that one method is universally better.

## Error decomposition

The representation/attribution identity residual was {decomposition['norms']['identity_residual']:.3e}. Attribution MAE was {decomposition['norms']['attribution_mae']:.3f}, representation MAE was {decomposition['norms']['representation_mae']:.3f}, and total MAE was {decomposition['norms']['total_mae']:.3f} in the deterministic example.

## Limitations and next release gate

- The current market panel uses strict intersection and therefore is not the same sample as the earlier exploratory report.
- Detector thresholds are operational and require stronger specificity, block-preserving nulls, and held-out assets.
- The benchmark uses transparent models and small windows. It does not train a Transformer or claim FinFM generalization.
- Real-world economic causes are not inferred from a return pattern alone.

Part 13 will add release checks, provenance hashes, and a final reproducibility command.
"""
    (args.root / "part12_report.md").write_text(report, encoding="utf-8")
    (args.root / "xai_units_summary.svg").write_text(svg_summary(summary), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
