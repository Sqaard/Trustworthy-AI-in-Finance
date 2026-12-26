"""Synthetic financial path quality and diversity evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .detectors import detect_shocks, detect_volatility_clusters
from .discovery import AssetSeries
from .pattern_bank import PatternBank
from .representation import stylized_facts


@dataclass(frozen=True)
class QualityReport:
    real_facts: dict[str, float]
    synthetic_mean_facts: dict[str, float]
    absolute_fact_errors: dict[str, float]
    shock_event_mean: float
    volatility_event_mean: float
    diversity_mean_abs_correlation: float
    n_paths: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mean_facts(facts: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([item[key] for item in facts])) for key in facts[0]}


def evaluate_pattern_bank_quality(real_series: dict[str, AssetSeries], bank: PatternBank, *, active: tuple[str, ...], n_paths: int = 32, length: int = 1024) -> QualityReport:
    real_facts = _mean_facts([stylized_facts(item.returns) for item in real_series.values()])
    synthetic_returns: list[np.ndarray] = []
    synthetic_facts: list[dict[str, float]] = []
    shock_counts: list[int] = []
    volatility_counts: list[int] = []
    for seed in range(n_paths):
        world = bank.generate(active, seed=seed + 1000, length=length)
        synthetic_returns.append(world.returns)
        synthetic_facts.append(stylized_facts(world.returns))
        shock_counts.append(len(detect_shocks(world.returns, threshold=8.0, window=63, min_duration=1).intervals))
        volatility_counts.append(len(detect_volatility_clusters(world.returns, threshold=0.50, window=21, baseline=126, min_duration=3).intervals))
    mean_facts = _mean_facts(synthetic_facts)
    errors = {key: abs(mean_facts[key] - real_facts[key]) for key in real_facts}
    correlations = []
    for i in range(len(synthetic_returns)):
        for j in range(i + 1, len(synthetic_returns)):
            correlations.append(abs(float(np.corrcoef(synthetic_returns[i], synthetic_returns[j])[0, 1])))
    return QualityReport(real_facts, mean_facts, errors, float(np.mean(shock_counts)), float(np.mean(volatility_counts)), float(np.mean(correlations)), n_paths, "exploratory")
