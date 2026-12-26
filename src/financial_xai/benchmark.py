"""Small reproducible Financial XAI-Units benchmark runner."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np

from .attribution import attribution_metrics, integrated_gradients, permutation_attribution, shapley_attribution
from .oracles import BilinearWindowModel, LinearWindowModel, exact_shapley
from .pattern_bank import MECHANISMS, PatternBank


@dataclass(frozen=True)
class BenchmarkRow:
    scenario: str
    active: tuple[str, ...]
    seed: int
    model: str
    method: str
    mae: float
    rmse: float
    relative_l2: float
    rank_correlation: float
    completeness_abs: float
    evaluations: int

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["active"] = "+".join(self.active)
        return result


def default_scenarios() -> tuple[tuple[str, ...], ...]:
    core = ("DRIFT", "MEAN_REVERSION", "VOLATILITY_CLUSTER", "SHOCK")
    singles = [(x,) for x in core]
    pairs = list(combinations(core, 2))
    triples = list(combinations(core, 3))
    return tuple(singles + pairs + triples)


def _row(scenario: tuple[str, ...], seed: int, model_name: str, method: str, result, reference: np.ndarray) -> BenchmarkRow:
    metrics = attribution_metrics(result, reference)
    return BenchmarkRow("+".join(scenario), scenario, seed, model_name, method, metrics["mae"], metrics["rmse"], metrics["relative_l2"], metrics["rank_correlation"], metrics["completeness_abs"], int(metrics["evaluations"]))


def run_benchmark(*, scenarios: Iterable[tuple[str, ...]] | None = None, seeds: Iterable[int] = (7, 11, 19), length: int = 8, n_permutations: int = 128, bank: PatternBank | None = None) -> list[BenchmarkRow]:
    scenarios = tuple(scenarios or default_scenarios())
    bank = bank or PatternBank()
    rows: list[BenchmarkRow] = []
    weights = np.linspace(-0.5, 0.7, length)
    linear = LinearWindowModel(weights)
    for scenario in scenarios:
        for seed in seeds:
            world = bank.generate(scenario, seed=seed, length=max(16, length))
            x, baseline = world.returns[-length:], np.zeros(length)
            linear_reference = weights * x
            for method, result in (
                ("exact_shapley", shapley_attribution(linear.predict, x, baseline)),
                ("integrated_gradients", integrated_gradients(linear.predict, x, baseline, steps=32)),
                ("permutation", permutation_attribution(linear.predict, x, baseline, n_permutations=n_permutations, seed=seed)),
            ):
                rows.append(_row(scenario, seed, "linear", method, result, linear_reference))

            bilinear = BilinearWindowModel(weights, pair=(0, length - 1), interaction=1.5)
            bilinear_reference = exact_shapley(bilinear.predict, x, baseline)
            for method, result in (
                ("exact_shapley", shapley_attribution(bilinear.predict, x, baseline)),
                ("permutation", permutation_attribution(bilinear.predict, x, baseline, n_permutations=n_permutations, seed=seed)),
            ):
                rows.append(_row(scenario, seed, "bilinear", method, result, bilinear_reference))
    return rows


def write_rows(rows: Iterable[BenchmarkRow], path: str | Path) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("cannot write empty benchmark")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].to_dict()))
        writer.writeheader()
        writer.writerows(row.to_dict() for row in rows)


def summarize(rows: Iterable[BenchmarkRow]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[BenchmarkRow]] = {}
    for row in rows:
        grouped.setdefault((row.model, row.method), []).append(row)
    result = []
    for (model, method), group in sorted(grouped.items()):
        result.append({
            "model": model,
            "method": method,
            "n": len(group),
            "mae_mean": float(np.mean([row.mae for row in group])),
            "rmse_mean": float(np.mean([row.rmse for row in group])),
            "completeness_abs_mean": float(np.mean([row.completeness_abs for row in group])),
            "evaluations_mean": float(np.mean([row.evaluations for row in group])),
        })
    return result
