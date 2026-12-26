"""Transparent model oracles and exact attribution games."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .pattern_bank import GeneratedWorld


@dataclass(frozen=True)
class LinearWindowModel:
    """A fixed linear model over a return window."""

    weights: np.ndarray
    intercept: float = 0.0

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=float)
        if w.ndim != 1 or w.size < 1 or not np.all(np.isfinite(w)):
            raise ValueError("weights must be a finite non-empty vector")
        object.__setattr__(self, "weights", w.copy())

    @property
    def n_players(self) -> int:
        return int(self.weights.size)

    def predict(self, x: Any) -> float:
        values = np.asarray(x, dtype=float)
        if values.shape != self.weights.shape:
            raise ValueError(f"expected input shape {self.weights.shape}, got {values.shape}")
        return float(self.intercept + np.dot(self.weights, values))


@dataclass(frozen=True)
class BilinearWindowModel:
    """A small nonlinear model used to test interaction-aware oracles."""

    weights: np.ndarray
    pair: tuple[int, int]
    interaction: float
    intercept: float = 0.0

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=float)
        i, j = self.pair
        if w.ndim != 1 or w.size < 2 or i == j or not (0 <= i < w.size and 0 <= j < w.size):
            raise ValueError("invalid bilinear model dimensions or pair")
        object.__setattr__(self, "weights", w.copy())

    @property
    def n_players(self) -> int:
        return int(self.weights.size)

    def predict(self, x: Any) -> float:
        values = np.asarray(x, dtype=float)
        if values.shape != self.weights.shape:
            raise ValueError(f"expected input shape {self.weights.shape}, got {values.shape}")
        i, j = self.pair
        return float(self.intercept + np.dot(self.weights, values) + self.interaction * values[i] * values[j])


def _coalition_value(model: Callable[[np.ndarray], float], x: np.ndarray, baseline: np.ndarray, coalition: frozenset[int]) -> float:
    replaced = baseline.copy()
    indices = np.fromiter(coalition, dtype=int, count=len(coalition)) if coalition else np.empty(0, dtype=int)
    if indices.size:
        replaced[indices] = x[indices]
    return float(model(replaced))


def exact_shapley(model: Callable[[np.ndarray], float], x: Any, baseline: Any) -> np.ndarray:
    """Compute exact interventional Shapley values by coalition enumeration.

    This is intentionally used only for small unit-test windows. It defines an
    interventional game in which absent players are replaced by ``baseline``.
    """

    values = np.asarray(x, dtype=float)
    base = np.asarray(baseline, dtype=float)
    if values.ndim != 1 or base.shape != values.shape:
        raise ValueError("x and baseline must be equal-length vectors")
    n = values.size
    if n > 12:
        raise ValueError("exact enumeration is limited to 12 players")
    players = range(n)
    result = np.zeros(n, dtype=float)
    for i in players:
        others = [p for p in players if p != i]
        for size in range(n):
            for subset in combinations(others, size):
                coalition = frozenset(subset)
                weight = factorial(size) * factorial(n - size - 1) / factorial(n)
                marginal = _coalition_value(model, values, base, coalition | {i}) - _coalition_value(model, values, base, coalition)
                result[i] += weight * marginal
    return result


def exact_linear_attribution(model: LinearWindowModel, x: Any, baseline: Any) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    base = np.asarray(baseline, dtype=float)
    if values.shape != model.weights.shape or base.shape != values.shape:
        raise ValueError("input shape does not match model")
    return model.weights * (values - base)


def mechanism_attribution(model: LinearWindowModel, world: GeneratedWorld, *, baseline: float = 0.0) -> dict[str, float]:
    """Exact mechanism-level attribution for an additive observed-return model."""

    if world.returns.size != model.weights.size:
        raise ValueError("model window and world length differ")
    return {name: float(np.dot(model.weights, values - baseline)) for name, values in world.components.items()}


@dataclass(frozen=True)
class XAIUnit:
    """One benchmark unit with observed and hidden ground truth."""

    unit_id: str
    input_window: np.ndarray
    model_output: float
    time_attribution: np.ndarray
    mechanism_attribution: Mapping[str, float]
    active_mechanisms: tuple[str, ...]
    baseline: np.ndarray
    model_name: str

    def __post_init__(self) -> None:
        x = np.asarray(self.input_window, dtype=float)
        phi = np.asarray(self.time_attribution, dtype=float)
        base = np.asarray(self.baseline, dtype=float)
        if x.ndim != 1 or phi.shape != x.shape or base.shape != x.shape:
            raise ValueError("unit arrays must be equal-length vectors")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(phi)) or not np.all(np.isfinite(base)):
            raise ValueError("unit arrays must be finite")
        object.__setattr__(self, "input_window", x.copy())
        object.__setattr__(self, "time_attribution", phi.copy())
        object.__setattr__(self, "baseline", base.copy())

    @property
    def completeness_residual(self) -> float:
        return float(self.model_output - np.sum(self.time_attribution))


def make_linear_unit(world: GeneratedWorld, model: LinearWindowModel, *, baseline: float = 0.0, unit_id: str = "unit-0") -> XAIUnit:
    if world.returns.size != model.n_players:
        raise ValueError("world length must match model players")
    base = np.full(model.n_players, float(baseline))
    phi = exact_linear_attribution(model, world.returns, base)
    output = model.predict(world.returns)
    output_base = model.predict(base)
    # The unit stores the local output difference as the target for completeness.
    return XAIUnit(unit_id, world.returns, output - output_base, phi, mechanism_attribution(model, world, baseline=baseline), world.active, base, "linear_window")
