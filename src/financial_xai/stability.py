"""Temporal and asset-group stability checks for exploratory compositions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .compositions import Event, mine_sequences, mask_events, split_events
from .discovery import AssetSeries, fit_thresholds


@dataclass(frozen=True)
class StabilityRow:
    sequence: str
    development_occurrences: int
    development_assets: int
    post_occurrences: int
    post_assets: int
    transfer_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_asset_events(asset: AssetSeries, thresholds: dict[str, float], *, train_end: str) -> tuple[list[Event], list[Event]]:
    events = mask_events(asset, thresholds)
    train_end_index = max(i for i, date in enumerate(asset.dates) if date <= train_end)
    return split_events(events, train_end_index=train_end_index), [event for event in events if event.start > train_end_index]


def stability_rows(series: dict[str, AssetSeries], *, train_end: str, sequences: list[str], max_gap: int = 21) -> list[StabilityRow]:
    thresholds = fit_thresholds(series, train_end=train_end)
    train_events: list[Event] = []
    post_events: list[Event] = []
    for asset in series.values():
        left, right = split_asset_events(asset, thresholds, train_end=train_end)
        train_events.extend(left)
        post_events.extend(right)
    train_map = mine_sequences(train_events, max_gap=max_gap, max_length=3)
    post_map = mine_sequences(post_events, max_gap=max_gap, max_length=3)
    rows: list[StabilityRow] = []
    for sequence in sequences:
        train_count, train_assets = train_map.get(sequence, (0, set()))
        post_count, post_assets = post_map.get(sequence, (0, set()))
        rows.append(StabilityRow(sequence, train_count, len(train_assets), post_count, len(post_assets), float(post_count / train_count) if train_count else 0.0))
    return rows
