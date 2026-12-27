"""Interval-player and mechanism-player attribution oracles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from .oracles import exact_shapley


@dataclass(frozen=True)
class GroupAttribution:
    groups: tuple[tuple[int, ...], ...]
    values: np.ndarray
    method: str
    evaluations: int


def interval_shapley(model: Callable[[np.ndarray], float], x: Any, baseline: Any, intervals: list[tuple[int, int]]) -> GroupAttribution:
    values = np.asarray(x, dtype=float)
    base = np.asarray(baseline, dtype=float)
    groups = tuple(tuple(range(start, end + 1)) for start, end in intervals)
    if values.ndim != 1 or base.shape != values.shape or not groups:
        raise ValueError("invalid interval player definition")
    if any(start < 0 or end >= values.size or start > end for start, end in intervals):
        raise ValueError("interval out of range")
    if len({index for group in groups for index in group}) != sum(len(group) for group in groups):
        raise ValueError("interval players overlap")

    from itertools import combinations
    from math import factorial

    def coalition(indices: frozenset[int]) -> float:
        reconstructed = base.copy()
        for index in indices:
            reconstructed[list(groups[index])] = values[list(groups[index])]
        return float(model(reconstructed))

    group_values = np.zeros(len(groups), dtype=float)
    for i in range(len(groups)):
        others = [index for index in range(len(groups)) if index != i]
        for size in range(len(groups)):
            for subset in combinations(others, size):
                weight = factorial(size) * factorial(len(groups) - size - 1) / factorial(len(groups))
                group_values[i] += weight * (coalition(frozenset(subset) | {i}) - coalition(frozenset(subset)))
    return GroupAttribution(groups, group_values, "exact_interval_shapley", 2 ** len(groups))


def mechanism_shapley(model: Callable[[np.ndarray], float], components: Mapping[str, np.ndarray], baseline: Any | None = None) -> dict[str, float]:
    names = tuple(components)
    arrays = [np.asarray(components[name], dtype=float) for name in names]
    if not arrays or any(array.ndim != 1 or not np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("components must be finite one-dimensional arrays")
    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("component shapes differ")
    base = np.zeros_like(arrays[0]) if baseline is None else np.asarray(baseline, dtype=float)
    if base.shape != arrays[0].shape:
        raise ValueError("baseline shape differs")

    def coalition_model(values: np.ndarray) -> float:
        return float(model(values))

    # Each mechanism is a player whose value is its full time path. The model
    # receives the sum of selected paths under an interventional zero baseline.
    def player_model(flattened: np.ndarray) -> float:
        matrix = flattened.reshape(len(names), arrays[0].size)
        return coalition_model(np.sum(matrix, axis=0) + base)

    # Use an explicit mechanism coalition enumeration. Flattened coordinate
    # Shapley would answer a different game and is intentionally avoided.
    from itertools import combinations
    from math import factorial

    values = np.zeros(len(names), dtype=float)
    index_set = range(len(names))
    def coalition(indices: frozenset[int]) -> float:
        total = base.copy()
        for index in indices:
            total += arrays[index]
        return float(model(total))
    for i in index_set:
        others = [index for index in index_set if index != i]
        for size in range(len(names)):
            for subset in combinations(others, size):
                weight = factorial(size) * factorial(len(names) - size - 1) / factorial(len(names))
                values[i] += weight * (coalition(frozenset(subset) | {i}) - coalition(frozenset(subset)))
    return {name: float(values[index]) for index, name in enumerate(names)}
