"""Lightweight market-panel loading and detector calibration.

The module accepts the existing long-format ETF CSV convention (``date`` and
``ret`` or ``close`` columns) without committing the source files. Thresholds
are fitted on a declared development prefix and then applied unchanged.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .detectors import (
    detect_drawdowns,
    detect_shocks,
    detect_trend,
    detect_volatility_clusters,
    fit_quantile_threshold,
    mask_jaccard,
    robust_magnitude_score,
    drawdown_depth_score,
    trend_score,
    volatility_score,
)


@dataclass(frozen=True)
class ReturnPanel:
    dates: tuple[str, ...]
    assets: tuple[str, ...]
    returns: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.returns, dtype=float)
        if values.ndim != 2 or values.shape != (len(self.dates), len(self.assets)):
            raise ValueError("returns shape does not match dates and assets")
        if not np.all(np.isfinite(values)):
            raise ValueError("return panel contains non-finite values")
        object.__setattr__(self, "returns", values.copy())


@dataclass(frozen=True)
class CalibrationSummary:
    assets: int
    observations: int
    development_observations: int
    train_end: str
    thresholds: dict[str, float]
    active_points: dict[str, int]
    event_counts: dict[str, int]
    source_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_file(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not rows.fieldnames or "date" not in rows.fieldnames:
            raise ValueError(f"missing date column in {path}")
        result: dict[str, float] = {}
        for row in rows:
            date = (row.get("date") or "").strip()
            if not date:
                continue
            value = row.get("ret")
            if value in (None, "") and row.get("close") not in (None, ""):
                # The first close has no return. The next step below computes
                # returns from the price sequence when ret is unavailable.
                value = None
            if value not in (None, ""):
                number = float(value)
                if np.isfinite(number):
                    result[date] = number
        return result


def _parse_prices(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not rows.fieldnames or "date" not in rows.fieldnames or "close" not in rows.fieldnames:
            raise ValueError(f"missing date/close columns in {path}")
        result: dict[str, float] = {}
        for row in rows:
            date = (row.get("date") or "").strip()
            if not date or row.get("close") in (None, ""):
                continue
            value = float(row["close"])
            if value > 0 and np.isfinite(value):
                result[date] = value
        ordered = sorted(result)
        return {date: float(np.log(result[date]) - np.log(result[ordered[i - 1]])) for i, date in enumerate(ordered) if i > 0}


def load_return_panel(directory: str | Path, *, pattern: str = "*.csv", min_assets: int = 2) -> ReturnPanel:
    source = Path(directory)
    paths = sorted(source.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no CSV files in {source}")
    per_asset: dict[str, dict[str, float]] = {}
    for path in paths:
        returns = _parse_file(path)
        if not returns:
            returns = _parse_prices(path)
        if returns:
            per_asset[path.stem] = returns
    if len(per_asset) < min_assets:
        raise ValueError(f"need at least {min_assets} assets, found {len(per_asset)}")
    common_dates = sorted(set.intersection(*(set(values) for values in per_asset.values())))
    if len(common_dates) < 2:
        raise ValueError("fewer than two common return dates")
    assets = tuple(sorted(per_asset))
    values = np.array([[per_asset[asset][date] for asset in assets] for date in common_dates], dtype=float)
    return ReturnPanel(tuple(common_dates), assets, values)


def split_panel(panel: ReturnPanel, *, train_end: str) -> tuple[ReturnPanel, ReturnPanel]:
    mask = np.array([date <= train_end for date in panel.dates], dtype=bool)
    if mask.sum() < 2 or (~mask).sum() < 1:
        raise ValueError("train_end must leave at least two development and one post-development row")
    def make(indices: np.ndarray) -> ReturnPanel:
        return ReturnPanel(tuple(panel.dates[i] for i in indices), panel.assets, panel.returns[indices])
    return make(np.where(mask)[0]), make(np.where(~mask)[0])


def _scores(series: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "SHOCK": robust_magnitude_score(series, window=min(63, max(5, series.size // 4))),
        "DRAWDOWN_DEPTH": drawdown_depth_score(series, lookback=min(63, max(5, series.size // 4))),
        "VOLATILITY_CLUSTER": volatility_score(series, window=min(21, max(3, series.size // 8)), baseline=min(126, max(10, series.size // 2))),
        "TREND_ABS": np.abs(trend_score(series, window=min(21, max(3, series.size // 8)))),
    }


def calibrate_thresholds(development: ReturnPanel) -> dict[str, float]:
    all_scores: dict[str, list[np.ndarray]] = {name: [] for name in ("SHOCK", "DRAWDOWN_DEPTH", "VOLATILITY_CLUSTER", "TREND_ABS")}
    for column in development.returns.T:
        score = _scores(column)
        for name, values in score.items():
            finite = values[np.isfinite(values)]
            if finite.size:
                all_scores[name].append(finite)
    quantiles = {"SHOCK": 0.995, "DRAWDOWN_DEPTH": 0.80, "VOLATILITY_CLUSTER": 0.80, "TREND_ABS": 0.80}
    return {name: fit_quantile_threshold(np.concatenate(chunks), quantiles[name]) for name, chunks in all_scores.items() if chunks}


def apply_thresholds(panel: ReturnPanel, thresholds: dict[str, float]) -> tuple[dict[str, int], dict[str, int]]:
    active_points = {name: 0 for name in thresholds}
    event_counts = {name: 0 for name in thresholds}
    for column in panel.returns.T:
        scores = _scores(column)
        detectors = {
            "SHOCK": detect_shocks(column, threshold=thresholds["SHOCK"], window=min(63, max(5, column.size // 4)), min_duration=1),
            "DRAWDOWN_DEPTH": detect_drawdowns(column, threshold=thresholds["DRAWDOWN_DEPTH"], lookback=min(63, max(5, column.size // 4)), min_duration=5),
            "VOLATILITY_CLUSTER": detect_volatility_clusters(column, threshold=thresholds["VOLATILITY_CLUSTER"], window=min(21, max(3, column.size // 8)), baseline=min(126, max(10, column.size // 2)), min_duration=3),
            "TREND_ABS": None,
        }
        trend = scores["TREND_ABS"]
        for name, detector in detectors.items():
            if name == "TREND_ABS":
                mask = trend >= thresholds[name]
                runs = int(np.sum(mask[1:] & ~mask[:-1])) + int(mask[0])
                active_points[name] += int(np.sum(mask))
                event_counts[name] += runs
            else:
                active_points[name] += int(np.sum(detector.active))
                event_counts[name] += len(detector.intervals)
    return active_points, event_counts


def calibrate_panel(panel: ReturnPanel, *, train_end: str, source_files: Iterable[str] = ()) -> CalibrationSummary:
    development, _ = split_panel(panel, train_end=train_end)
    thresholds = calibrate_thresholds(development)
    active_points, event_counts = apply_thresholds(panel, thresholds)
    return CalibrationSummary(len(panel.assets), len(panel.dates), len(development.dates), train_end, thresholds, active_points, event_counts, tuple(source_files))


def detector_pair_jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a, b = np.asarray(left, dtype=bool), np.asarray(right, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("masks must have equal shape")
    union = np.sum(a | b)
    return float(np.sum(a & b) / union) if union else 1.0
