"""Known-world validation and negative controls for primitive detectors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping

import numpy as np

from .detectors import detect_drawdowns, detect_shocks


@dataclass(frozen=True)
class KnownWorld:
    returns: np.ndarray
    oracle_masks: Mapping[str, np.ndarray]
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        values = np.asarray(self.returns, dtype=float)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("returns must be finite vector")
        for name, mask in self.oracle_masks.items():
            arr = np.asarray(mask, dtype=bool)
            if arr.shape != values.shape:
                raise ValueError(f"oracle mask shape differs for {name}")
        object.__setattr__(self, "returns", values.copy())


def make_known_world(*, length: int = 256, shock_indices: tuple[int, ...] = (80, 160, 220), drawdown_start: int = 120, drawdown_end: int = 150, seed: int = 7) -> KnownWorld:
    if length < 32 or not (0 <= drawdown_start < drawdown_end < length):
        raise ValueError("invalid known-world dimensions")
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.003, length)
    shock_mask = np.zeros(length, dtype=bool)
    for index in shock_indices:
        if 0 <= index < length:
            returns[index] += 0.15
            shock_mask[index] = True
    drawdown_mask = np.zeros(length, dtype=bool)
    drawdown_mask[drawdown_start : drawdown_end + 1] = True
    returns[drawdown_mask] -= 0.01
    return KnownWorld(returns, {"SHOCK": shock_mask, "DRAWDOWN_DEPTH": drawdown_mask}, {"seed": seed, "shock_indices": shock_indices, "drawdown_start": drawdown_start, "drawdown_end": drawdown_end})


@dataclass(frozen=True)
class BinaryMetrics:
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def binary_metrics(predicted: Any, oracle: Any) -> BinaryMetrics:
    p = np.asarray(predicted, dtype=bool)
    o = np.asarray(oracle, dtype=bool)
    if p.shape != o.shape:
        raise ValueError("predicted and oracle masks must have equal shape")
    tp = int(np.sum(p & o))
    fp = int(np.sum(p & ~o))
    fn = int(np.sum(~p & o))
    tn = int(np.sum(~p & ~o))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return BinaryMetrics(tp, fp, fn, tn, precision, recall, f1)


def validate_known_world(world: KnownWorld, *, shock_threshold: float = 8.0, drawdown_threshold: float = 0.05) -> dict[str, BinaryMetrics]:
    shock = detect_shocks(world.returns, threshold=shock_threshold, window=min(63, max(15, world.returns.size // 4)), min_duration=1)
    drawdown = detect_drawdowns(world.returns, threshold=drawdown_threshold, lookback=min(63, max(15, world.returns.size // 4)), min_duration=3)
    return {
        "SHOCK": binary_metrics(shock.active, world.oracle_masks["SHOCK"]),
        "DRAWDOWN_DEPTH": binary_metrics(drawdown.active, world.oracle_masks["DRAWDOWN_DEPTH"]),
    }


def permutation_negative_control(world: KnownWorld, *, seed: int = 19) -> dict[str, BinaryMetrics]:
    rng = np.random.default_rng(seed)
    shuffled = world.returns[rng.permutation(world.returns.size)]
    shock = detect_shocks(shuffled, threshold=8.0, window=min(63, max(15, shuffled.size // 4)), min_duration=1)
    drawdown = detect_drawdowns(shuffled, threshold=0.05, lookback=min(63, max(15, shuffled.size // 4)), min_duration=3)
    return {
        "SHOCK": binary_metrics(shock.active, np.zeros(shuffled.size, dtype=bool)),
        "DRAWDOWN_DEPTH": binary_metrics(drawdown.active, np.zeros(shuffled.size, dtype=bool)),
    }


def boundary_iou(mask: Any, shifted_mask: Any) -> float:
    left, right = np.asarray(mask, dtype=bool), np.asarray(shifted_mask, dtype=bool)
    if left.shape != right.shape:
        raise ValueError("masks must have equal shape")
    union = np.sum(left | right)
    return float(np.sum(left & right) / union) if union else 1.0
