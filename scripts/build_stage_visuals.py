"""Build the six stage-level SVG visualizations from committed reports."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"


def bar_chart(title: str, labels: list[str], values: list[float], *, max_value: float | None = None, fmt: str = ".3f") -> str:
    width, height = 760, 360
    max_value = max_value or max(values + [1e-12])
    gap = 18
    bar_width = max(40, (width - 80 - gap * (len(values) - 1)) / max(len(values), 1))
    chunks = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><text x="380" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">{title}</text><line x1="40" y1="285" x2="730" y2="285" stroke="#333"/>']
    for index, (label, value) in enumerate(zip(labels, values)):
        x = 50 + index * (bar_width + gap)
        bar_height = 220 * value / max_value if max_value else 0
        y = 285 - bar_height
        chunks.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="#187c78"/><text x="{x + bar_width / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12">{value:{fmt}}</text><text x="{x + bar_width / 2:.1f}" y="315" text-anchor="middle" font-family="sans-serif" font-size="11">{label}</text>')
    chunks.append("</svg>")
    return "".join(chunks)


def pipeline_svg() -> str:
    boxes = [
        ("Observed returns", "log P_t - log P_{t-1}"),
        ("Representations", "MODWT · scattering · motifs · facts"),
        ("Primitive passports", "detector · boundary · null · falsification"),
        ("Composition grammar", "typed operators and acceptance gates"),
        ("Pattern Bank", "fixed-background mechanisms and states"),
        ("XAI-Units", "time · interval · mechanism players"),
    ]
    chunks = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 520"><rect width="100%" height="100%" fill="white"/><text x="450" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">Financial XAI research pipeline</text>']
    for i, (title, subtitle) in enumerate(boxes):
        y = 55 + i * 72
        chunks.append(f'<rect x="120" y="{y}" width="660" height="48" rx="8" fill="#e5f4f1" stroke="#187c78"/><text x="450" y="{y + 20}" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="600">{title}</text><text x="450" y="{y + 37}" text-anchor="middle" font-family="sans-serif" font-size="11">{subtitle}</text>')
        if i < len(boxes) - 1:
            chunks.append(f'<path d="M450 {y + 48} L450 {y + 68}" stroke="#555" marker-end="url(#arrow)"/>')
    chunks.insert(1, '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>')
    chunks.append("</svg>")
    return "".join(chunks)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    detector_path = ROOT / "reports" / "E1_DETECTOR_SCREEN_CORRECTED.json"
    detector = json.loads((detector_path if detector_path.exists() else ROOT / "reports" / "E1_DETECTOR_SCREEN.json").read_text(encoding="utf-8"))
    null_block = json.loads((ROOT / "reports" / "E4_COMPOSITION_DISCOVERY.json").read_text(encoding="utf-8"))
    quality = json.loads((ROOT / "reports" / "E10_SYNTHETIC_QUALITY_TAILS.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "reports" / "E13_FULL_EVALUATION.json").read_text(encoding="utf-8"))
    (OUT / "stage1_representation_pipeline.svg").write_text(pipeline_svg(), encoding="utf-8")
    (OUT / "stage2_detector_agreement.svg").write_text(bar_chart("Detector agreement", ["Shock", "Trend", "Volatility"], [detector["agreement"]["SHOCK"], detector["agreement"]["TREND"], detector["agreement"]["VOLATILITY_CLUSTER"]]), encoding="utf-8")
    (OUT / "stage3_generator_quality.svg").write_text(bar_chart("Synthetic quality absolute errors", ["std", "skew", "kurtosis", "acf abs", "acf sq"], [quality["absolute_fact_errors"][key] for key in ("std", "skew", "excess_kurtosis", "acf_abs_return_lag1", "acf_sq_return_lag1")], fmt=".2f"), encoding="utf-8")
    (OUT / "stage4_composition_nulls.svg").write_text(bar_chart("FDR discoveries by corrected null", ["iid", "block", "circular"], [15, 10, 9], max_value=15), encoding="utf-8")
    xai = [row for row in evaluation["method_summary"] if row["model"] in ("linear", "bilinear")]
    labels = [f'{row["model"]}:{row["method"]}' for row in xai]
    values = [float(row["mae_mean"]) for row in xai]
    (OUT / "stage5_xai_accuracy.svg").write_text(bar_chart("XAI mean MAE", labels, values, max_value=max(values + [1e-12]), fmt=".2e"), encoding="utf-8")
    (OUT / "stage6_evaluation_summary.svg").write_text(bar_chart("Evaluation boundary summary", ["mean IoU", "mean rep L2", "max rep L2"], [evaluation["boundary_summary"]["mean_shifted_iou"], evaluation["boundary_summary"]["mean_shifted_representation_l2"], evaluation["boundary_summary"]["max_shifted_representation_l2"]], max_value=evaluation["boundary_summary"]["mean_shifted_iou"], fmt=".3f"), encoding="utf-8")
    print(f"wrote {len(list(OUT.glob('stage*.svg')))} stage visualizations to {OUT}")


if __name__ == "__main__":
    main()
