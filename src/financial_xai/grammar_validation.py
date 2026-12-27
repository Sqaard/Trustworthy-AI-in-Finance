"""Acceptance gates for typed composition expressions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np

from .grammar import Node


@dataclass(frozen=True)
class CompositionAssessment:
    mathematical_valid: bool
    economic_interpretable: bool
    statistically_realistic: bool
    identifiable: bool
    errors: tuple[str, ...]
    metrics: Mapping[str, float]

    @property
    def accepted(self) -> bool:
        return self.mathematical_valid and self.economic_interpretable and self.statistically_realistic and self.identifiable

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"accepted": self.accepted}


def assess_composition(
    expression: Node,
    *,
    economic_claim: str = "",
    observed_stats: Mapping[str, float] | None = None,
    reference_stats: Mapping[str, float] | None = None,
    tolerance: float = 0.20,
    counterfactual_outputs: tuple[Any, Any] | None = None,
) -> CompositionAssessment:
    errors = list(expression.validate())
    mathematical_valid = not errors
    economic_interpretable = bool(economic_claim.strip())
    if not economic_interpretable:
        errors.append("economic claim is missing")
    metrics: dict[str, float] = {}
    if observed_stats is None or reference_stats is None:
        statistically_realistic = False
        errors.append("observed and reference statistics are required")
    else:
        deviations = []
        for key, reference in reference_stats.items():
            if key not in observed_stats:
                errors.append(f"missing statistic: {key}")
                continue
            relative = abs(float(observed_stats[key]) - float(reference)) / max(abs(float(reference)), 1e-12)
            metrics[f"relative_error_{key}"] = relative
            deviations.append(relative)
        statistically_realistic = bool(deviations) and max(deviations) <= tolerance
        if not statistically_realistic:
            errors.append("statistical realism gate failed")
    if counterfactual_outputs is None:
        identifiable = False
        errors.append("counterfactual outputs are required")
    else:
        left, right = (np.asarray(counterfactual_outputs[0], dtype=float), np.asarray(counterfactual_outputs[1], dtype=float))
        identifiable = left.shape == right.shape and np.linalg.norm(left - right) > 1e-12
        if not identifiable:
            errors.append("counterfactual toggle is not identifiable")
    return CompositionAssessment(mathematical_valid, economic_interpretable, statistically_realistic, identifiable, tuple(errors), metrics)
