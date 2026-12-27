"""Aggregate evaluator for Financial XAI-Units experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .benchmark import BenchmarkRow, summarize
from .boundary_experiment import run_boundary_experiment


@dataclass(frozen=True)
class EvaluationReport:
    method_summary: list[dict[str, object]]
    interaction_rows: list[dict[str, object]]
    boundary_summary: dict[str, float]
    claims: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_rows(rows: list[BenchmarkRow]) -> EvaluationReport:
    summary = summarize(rows)
    interaction = [row for row in summary if row["model"] == "bilinear"]
    boundary = run_boundary_experiment()
    shifted = [row for row in boundary if row.shift != 0]
    boundary_summary = {
        "mean_shifted_iou": float(np.mean([row.interval_iou for row in shifted])),
        "mean_shifted_representation_l2": float(np.mean([row.representation_l2 for row in shifted])),
        "max_shifted_representation_l2": float(max(row.representation_l2 for row in shifted)),
    }
    claims = (
        "Exact oracle methods are implementation controls, not market-realism evidence.",
        "Bilinear interaction results measure the declared interventional game.",
        "Boundary error is reported separately from attribution approximation error.",
    )
    return EvaluationReport(summary, interaction, boundary_summary, claims)
