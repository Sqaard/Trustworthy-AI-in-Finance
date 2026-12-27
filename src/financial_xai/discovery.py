"""Leakage-safe multi-view primitive discovery on assetwise return histories."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .detectors import rolling_mean, rolling_std, rolling_median, rolling_mad


@dataclass(frozen=True)
class AssetSeries:
    asset: str
    dates: tuple[str, ...]
    returns: np.ndarray


@dataclass(frozen=True)
class DiscoveryScreen:
    window_start: str
    window_end: str
    train_end: str
    assets: tuple[str, ...]
    thresholds: dict[str, float]
    agreement: dict[str, float]
    agreement_coverage: dict[str, float]
    counts_by_split: dict[str, dict[str, int]]
    events_by_split: dict[str, dict[str, int]]
    rejected_short_assets: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_asset_series(directory: str | Path, *, end_date: str) -> dict[str, AssetSeries]:
    result: dict[str, AssetSeries] = {}
    for path in sorted(Path(directory).glob("*.csv")):
        dates: list[str] = []
        returns: list[float] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = csv.DictReader(handle)
            for row in rows:
                date = (row.get("date") or "").strip()
                if not date or date > end_date:
                    continue
                value = row.get("ret")
                if value in (None, ""):
                    continue
                try:
                    number = float(value)
                except ValueError:
                    continue
                if np.isfinite(number):
                    dates.append(date)
                    returns.append(number)
        if len(returns) >= 32:
            result[path.stem] = AssetSeries(path.stem, tuple(dates), np.asarray(returns, dtype=float))
    return result


def select_assets(series: dict[str, AssetSeries], *, min_length: int, rejected_short: set[str] | None = None) -> tuple[dict[str, AssetSeries], tuple[str, ...]]:
    rejected = set(rejected_short or set())
    selected = {name: item for name, item in series.items() if item.returns.size >= min_length and name not in rejected}
    rejected.update(set(series).difference(selected))
    return selected, tuple(sorted(rejected))


def _score_views(returns: np.ndarray) -> dict[str, np.ndarray]:
    n = returns.size
    short = min(21, max(5, n // 12))
    long = min(63, max(15, n // 4))
    med = rolling_median(returns, long)
    mad = rolling_mad(returns, long)
    robust_shock = np.abs(returns - np.nan_to_num(med, nan=0.0)) / np.maximum(1.4826 * np.nan_to_num(mad, nan=np.nan), 1e-12)
    median_jump = np.abs(returns) / np.maximum(rolling_median(np.abs(returns), long), 1e-12)
    local_jump = np.full(n, np.nan)
    if n >= 3:
        neighbour = (np.roll(returns, 1) + np.roll(returns, -1)) / 2.0
        local_jump[1:-1] = np.abs(returns[1:-1] - neighbour[1:-1])
        local_jump = local_jump / np.maximum(1.4826 * np.nan_to_num(mad, nan=np.nan), 1e-12)
    local_vol = rolling_std(returns, short)
    baseline_vol = rolling_median(np.nan_to_num(local_vol, nan=0.0), long)
    vol_level = local_vol / np.maximum(baseline_vol, 1e-12)
    vol_abs_acf = np.full(n, np.nan)
    absolute = np.abs(returns)
    for i in range(long - 1, n):
        chunk = absolute[i - long + 1 : i + 1]
        left, right = chunk[:-1], chunk[1:]
        left = left - np.mean(left)
        right = right - np.mean(right)
        denominator = np.sqrt(np.sum(left * left) * np.sum(right * right))
        vol_abs_acf[i] = np.sum(left * right) / denominator if denominator else 0.0
    trend_short = rolling_mean(returns, short) / np.maximum(rolling_std(returns, short) / np.sqrt(short), 1e-12)
    trend_long = rolling_mean(returns, long) / np.maximum(rolling_std(returns, long) / np.sqrt(long), 1e-12)
    log_price = np.cumsum(returns)
    drawdown = np.full(n, np.nan)
    for i in range(long - 1, n):
        drawdown[i] = np.max(log_price[i - long + 1 : i + 1]) - log_price[i]
    return {
        "SHOCK_ROBUST": robust_shock,
        "SHOCK_MEDIAN": median_jump,
        "SHOCK_LOCAL": local_jump,
        "VOL_LEVEL": vol_level,
        "VOL_ABS_ACF": vol_abs_acf,
        "TREND_SHORT": trend_short,
        "TREND_LONG": trend_long,
        "DRAWDOWN_DEPTH": drawdown,
    }


def _quantile(values: list[np.ndarray], q: float) -> float:
    finite = np.concatenate([x[np.isfinite(x)] for x in values if np.any(np.isfinite(x))])
    if finite.size == 0:
        raise ValueError("no finite scores for threshold")
    return float(np.quantile(finite, q))


def fit_thresholds(series: dict[str, AssetSeries], *, train_end: str) -> dict[str, float]:
    scores: dict[str, list[np.ndarray]] = {name: [] for name in _score_views(next(iter(series.values())).returns)}
    for item in series.values():
        mask = np.array([date <= train_end for date in item.dates], dtype=bool)
        views = _score_views(item.returns)
        for name, values in views.items():
            scores[name].append(values[mask])
    return {
        "SHOCK_ROBUST": _quantile(scores["SHOCK_ROBUST"], 0.995),
        "SHOCK_MEDIAN": _quantile(scores["SHOCK_MEDIAN"], 0.995),
        "SHOCK_LOCAL": _quantile(scores["SHOCK_LOCAL"], 0.995),
        "VOL_LEVEL": _quantile(scores["VOL_LEVEL"], 0.80),
        "VOL_ABS_ACF": _quantile(scores["VOL_ABS_ACF"], 0.80),
        "TREND_SHORT": _quantile(scores["TREND_SHORT"], 0.80),
        "TREND_LONG": _quantile(scores["TREND_LONG"], 0.80),
        "DRAWDOWN_DEPTH": _quantile(scores["DRAWDOWN_DEPTH"], 0.80),
    }


def _active_intervals(mask: np.ndarray, min_duration: int) -> int:
    count = 0
    start: int | None = None
    for i, active in enumerate(mask):
        if active and start is None:
            start = i
        if start is not None and (not active or i == mask.size - 1):
            end = i if active and i == mask.size - 1 else i - 1
            if end - start + 1 >= min_duration:
                count += 1
            start = None
    return count


def masks_for_asset(item: AssetSeries, thresholds: dict[str, float]) -> dict[str, np.ndarray]:
    values = _score_views(item.returns)
    masks = {
        "SHOCK": (values["SHOCK_ROBUST"] >= thresholds["SHOCK_ROBUST"]) & (values["SHOCK_LOCAL"] >= thresholds["SHOCK_LOCAL"]),
        "VOLATILITY_CLUSTER": (values["VOL_LEVEL"] >= thresholds["VOL_LEVEL"]) & (values["VOL_ABS_ACF"] >= thresholds["VOL_ABS_ACF"]),
        "TREND_UP": (values["TREND_SHORT"] >= thresholds["TREND_SHORT"]) & (values["TREND_LONG"] >= thresholds["TREND_LONG"]),
        "TREND_DOWN": (values["TREND_SHORT"] <= -thresholds["TREND_SHORT"]) & (values["TREND_LONG"] <= -thresholds["TREND_LONG"]),
        "DRAWDOWN_DEPTH": values["DRAWDOWN_DEPTH"] >= thresholds["DRAWDOWN_DEPTH"],
    }
    return {name: np.nan_to_num(mask, nan=False).astype(bool) for name, mask in masks.items()}


def _jaccard(left: np.ndarray, right: np.ndarray) -> float:
    union = np.sum(left | right)
    return float(np.sum(left & right) / union) if union else float("nan")


def run_screen(series: dict[str, AssetSeries], *, train_end: str, validation_end: str, min_length: int = 500) -> DiscoveryScreen:
    selected, rejected = select_assets(series, min_length=min_length)
    if not selected:
        raise ValueError("no assets pass minimum length")
    thresholds = fit_thresholds(selected, train_end=train_end)
    split_counts: dict[str, dict[str, int]] = {"development": {}, "post_development": {}}
    split_events: dict[str, dict[str, int]] = {"development": {}, "post_development": {}}
    agreements: dict[str, list[float]] = {"SHOCK": [], "TREND": [], "VOLATILITY_CLUSTER": []}
    agreement_coverage: dict[str, list[float]] = {"SHOCK": [], "TREND": [], "VOLATILITY_CLUSTER": []}
    for item in selected.values():
        masks = masks_for_asset(item, thresholds)
        train_mask = np.array([date <= train_end for date in item.dates], dtype=bool)
        post_mask = ~train_mask
        for split_name, period in (("development", train_mask), ("post_development", post_mask)):
            for name, mask in masks.items():
                split_counts[split_name][name] = split_counts[split_name].get(name, 0) + int(np.sum(mask & period))
                min_duration = 1 if name == "SHOCK" else 3 if name == "VOLATILITY_CLUSTER" else 5
                # Count events inside the split only after applying the mask.
                split_events[split_name][name] = split_events[split_name].get(name, 0) + _active_intervals(mask & period, min_duration)
        raw = _score_views(item.returns)
        for name, left, right in (
            ("SHOCK", raw["SHOCK_ROBUST"] >= thresholds["SHOCK_ROBUST"], raw["SHOCK_LOCAL"] >= thresholds["SHOCK_LOCAL"]),
            ("TREND", raw["TREND_SHORT"] >= thresholds["TREND_SHORT"], raw["TREND_LONG"] >= thresholds["TREND_LONG"]),
            ("VOLATILITY_CLUSTER", raw["VOL_LEVEL"] >= thresholds["VOL_LEVEL"], raw["VOL_ABS_ACF"] >= thresholds["VOL_ABS_ACF"]),
        ):
            union = float(np.sum(left | right))
            agreement_coverage[name].append(float(union > 0))
            agreements[name].append(_jaccard(left, right))
    return DiscoveryScreen(
        min(min(item.dates) for item in selected.values()),
        max(max(item.dates) for item in selected.values()),
        train_end,
        tuple(sorted(selected)),
        thresholds,
        {name: float(np.nanmean(values)) for name, values in agreements.items()},
        {name: float(np.mean(values)) for name, values in agreement_coverage.items()},
        split_counts,
        split_events,
        rejected,
    )
