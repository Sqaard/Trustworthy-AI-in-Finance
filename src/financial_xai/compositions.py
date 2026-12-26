"""Ordered composition discovery with dependence-preserving label nulls."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any, Iterable

import numpy as np

from .discovery import AssetSeries, masks_for_asset


@dataclass(frozen=True)
class Event:
    asset: str
    primitive: str
    start: int
    end: int
    score: float = 1.0


@dataclass(frozen=True)
class SequenceStat:
    sequence: str
    length: int
    observed: int
    assets: int
    null_mean: float
    null_p95: float
    p_value: float
    fdr_rejected: bool
    n_null: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mask_events(asset: AssetSeries, thresholds: dict[str, float], *, max_events_per_asset: int = 2000) -> list[Event]:
    masks = masks_for_asset(asset, thresholds)
    events: list[Event] = []
    for primitive, mask in masks.items():
        min_duration = 1 if primitive == "SHOCK" else 3 if primitive == "VOLATILITY_CLUSTER" else 5
        start: int | None = None
        for i, active in enumerate(mask):
            if active and start is None:
                start = i
            if start is not None and (not active or i == mask.size - 1):
                end = i if active and i == mask.size - 1 else i - 1
                if end - start + 1 >= min_duration:
                    events.append(Event(asset.asset, primitive, start, end, float(np.mean(mask[start : end + 1]))))
                start = None
    events.sort(key=lambda event: (event.start, event.end, event.primitive))
    return events[:max_events_per_asset]


def split_events(events: Iterable[Event], *, train_end_index: int) -> list[Event]:
    return [event for event in events if event.end <= train_end_index]


def mine_sequences(events: Iterable[Event], *, max_gap: int = 21, max_length: int = 3) -> dict[str, tuple[int, set[str]]]:
    by_asset: dict[str, list[Event]] = {}
    for event in events:
        by_asset.setdefault(event.asset, []).append(event)
    counts: dict[str, int] = {}
    assets: dict[str, set[str]] = {}
    for asset, group in by_asset.items():
        group.sort(key=lambda event: (event.start, event.end))
        for i, first in enumerate(group):
            paths: list[list[Event]] = [[first]]
            for _ in range(1, max_length):
                new_paths: list[list[Event]] = []
                for path in paths:
                    last = path[-1]
                    for candidate in group:
                        gap = candidate.start - last.end - 1
                        if gap < 0 or gap > max_gap:
                            continue
                        if candidate.start <= last.start:
                            continue
                        new_paths.append(path + [candidate])
                paths = new_paths
                for path in paths:
                    key = " -> ".join(item.primitive for item in path)
                    counts[key] = counts.get(key, 0) + 1
                    assets.setdefault(key, set()).add(asset)
    return {key: (count, assets[key]) for key, count in counts.items()}


def _permuted_events(events: list[Event], rng: np.random.Generator, *, block_size: int | None = None, circular_shift: bool = False) -> list[Event]:
    by_asset: dict[str, list[Event]] = {}
    for event in events:
        by_asset.setdefault(event.asset, []).append(event)
    result: list[Event] = []
    for asset, group in by_asset.items():
        labels = [event.primitive for event in group]
        if circular_shift:
            shift = int(rng.integers(0, len(labels))) if labels else 0
            labels = labels[shift:] + labels[:shift]
        elif block_size is None:
            rng.shuffle(labels)
        else:
            blocks = [labels[i : i + block_size] for i in range(0, len(labels), block_size)]
            rng.shuffle(blocks)
            labels = [label for block in blocks for label in block]
        result.extend(Event(event.asset, labels[i], event.start, event.end, event.score) for i, event in enumerate(group))
    return result


def discover_sequences(events: Iterable[Event], *, max_gap: int = 21, max_length: int = 3, n_null: int = 199, seed: int = 7, block_size: int | None = 5, circular_shift: bool = False, fdr_q: float = 0.05) -> list[SequenceStat]:
    observed_map = mine_sequences(events, max_gap=max_gap, max_length=max_length)
    if not observed_map:
        return []
    observed_events = list(events)
    rng = np.random.default_rng(seed)
    null_counts: dict[str, list[int]] = {key: [] for key in observed_map}
    for _ in range(n_null):
        null_map = mine_sequences(_permuted_events(observed_events, rng, block_size=block_size, circular_shift=circular_shift), max_gap=max_gap, max_length=max_length)
        for key in null_counts:
            null_counts[key].append(null_map.get(key, (0, set()))[0])
    raw_p: list[float] = []
    preliminary: list[tuple[str, int, int, float, float, float, set[str]]] = []
    for sequence, (observed, asset_set) in observed_map.items():
        values = np.asarray(null_counts[sequence], dtype=float)
        p = float((1 + np.sum(values >= observed)) / (1 + n_null))
        raw_p.append(p)
        preliminary.append((sequence, len(sequence.split(" -> ")), observed, float(np.mean(values)), float(np.quantile(values, 0.95)), p, asset_set))
    order = np.argsort(raw_p)
    thresholds = fdr_q * (np.arange(1, len(raw_p) + 1) / len(raw_p))
    reject = np.zeros(len(raw_p), dtype=bool)
    if np.any(raw_p_np := np.asarray(raw_p)[order] <= thresholds):
        reject[order[: int(np.where(raw_p_np)[0].max()) + 1]] = True
    stats = [SequenceStat(seq, length, observed, len(asset_set), null_mean, null_p95, p, bool(reject[i]), n_null) for i, (seq, length, observed, null_mean, null_p95, p, asset_set) in enumerate(preliminary)]
    return sorted(stats, key=lambda item: (item.p_value, -item.observed))
