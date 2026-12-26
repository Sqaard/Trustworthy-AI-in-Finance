"""Attribution adapters with a common, auditable result contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from .oracles import exact_shapley


Predictor = Callable[[np.ndarray], float]


@dataclass(frozen=True)
class AttributionResult:
    method: str
    values: np.ndarray
    baseline: np.ndarray
    model_output: float
    baseline_output: float
    evaluations: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=float)
        baseline = np.asarray(self.baseline, dtype=float)
        if values.ndim != 1 or baseline.shape != values.shape or not np.all(np.isfinite(values)):
            raise ValueError("attribution values and baseline must be finite equal-length vectors")
        if self.evaluations < 1:
            raise ValueError("evaluations must be positive")
        object.__setattr__(self, "values", values.copy())
        object.__setattr__(self, "baseline", baseline.copy())

    @property
    def completeness_residual(self) -> float:
        return float((self.model_output - self.baseline_output) - np.sum(self.values))


def _validate_inputs(model: Predictor, x: Any, baseline: Any) -> tuple[np.ndarray, np.ndarray, float, float]:
    values = np.asarray(x, dtype=float)
    base = np.asarray(baseline, dtype=float)
    if values.ndim != 1 or base.shape != values.shape or not np.all(np.isfinite(values)) or not np.all(np.isfinite(base)):
        raise ValueError("x and baseline must be finite equal-length vectors")
    return values, base, float(model(values)), float(model(base))


def permutation_attribution(model: Predictor, x: Any, baseline: Any, *, n_permutations: int = 128, seed: int = 7) -> AttributionResult:
    values, base, output, base_output = _validate_inputs(model, x, baseline)
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    rng = np.random.default_rng(seed)
    n = values.size
    result = np.zeros(n, dtype=float)
    evaluations = 1
    for _ in range(n_permutations):
        order = rng.permutation(n)
        current = base.copy()
        previous = base_output
        for i in order:
            current[i] = values[i]
            new = float(model(current))
            result[i] += new - previous
            previous = new
            evaluations += 1
    result /= n_permutations
    return AttributionResult("permutation", result, base, output, base_output, evaluations, {"n_permutations": n_permutations, "seed": seed})


def shapley_attribution(model: Predictor, x: Any, baseline: Any) -> AttributionResult:
    values, base, output, base_output = _validate_inputs(model, x, baseline)
    attribution = exact_shapley(model, values, base)
    evaluations = 2 ** values.size if values.size < 20 else 0
    if not evaluations:
        raise ValueError("exact Shapley adapter is limited to 19 players")
    return AttributionResult("exact_shapley", attribution, base, output, base_output, evaluations, {"game": "interventional_baseline"})


def integrated_gradients(model: Predictor, x: Any, baseline: Any, *, steps: int = 64, finite_difference: float = 1e-6) -> AttributionResult:
    """Integrated gradients using central finite differences for a black box."""

    values, base, output, base_output = _validate_inputs(model, x, baseline)
    if steps < 2 or finite_difference <= 0:
        raise ValueError("steps must be >= 2 and finite_difference must be positive")
    delta = values - base
    total_gradient = np.zeros_like(values)
    evaluations = 0
    for alpha in np.linspace(0.0, 1.0, steps):
        point = base + alpha * delta
        gradient = np.zeros_like(values)
        for i in range(values.size):
            plus, minus = point.copy(), point.copy()
            plus[i] += finite_difference
            minus[i] -= finite_difference
            gradient[i] = (float(model(plus)) - float(model(minus))) / (2.0 * finite_difference)
            evaluations += 2
        total_gradient += gradient
    attribution = delta * total_gradient / steps
    return AttributionResult("integrated_gradients", attribution, base, output, base_output, evaluations, {"steps": steps, "finite_difference": finite_difference})


def occlusion_attribution(model: Predictor, x: Any, baseline: Any, groups: Iterable[Iterable[int]]) -> AttributionResult:
    values, base, output, base_output = _validate_inputs(model, x, baseline)
    groups_tuple = tuple(tuple(sorted(set(int(i) for i in group))) for group in groups)
    if not groups_tuple or any(not group for group in groups_tuple):
        raise ValueError("groups must be non-empty")
    if set(i for group in groups_tuple for i in group) - set(range(values.size)):
        raise ValueError("group index out of range")
    result = np.zeros_like(values)
    for group in groups_tuple:
        intervened = values.copy()
        intervened[list(group)] = base[list(group)]
        contribution = output - float(model(intervened))
        result[list(group)] = contribution / len(group)
    return AttributionResult("occlusion", result, base, output, base_output, len(groups_tuple) + 1, {"groups": groups_tuple})


def attribution_metrics(result: AttributionResult, reference: Any) -> dict[str, float]:
    truth = np.asarray(reference, dtype=float)
    if truth.shape != result.values.shape:
        raise ValueError("reference shape does not match attribution")
    error = result.values - truth
    norm = max(float(np.linalg.norm(truth)), 1e-12)
    rank_order = np.argsort(np.argsort(result.values))
    truth_order = np.argsort(np.argsort(truth))
    rank_corr = float(np.corrcoef(rank_order, truth_order)[0, 1]) if truth.size > 1 else 1.0
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "relative_l2": float(np.linalg.norm(error) / norm),
        "rank_correlation": rank_corr,
        "completeness_abs": abs(result.completeness_residual),
        "evaluations": float(result.evaluations),
    }
