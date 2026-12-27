"""Detectors for primitive candidates beyond shocks and drawdowns."""

from __future__ import annotations

from typing import Any

import numpy as np

from .detectors import _intervals, rolling_mean, rolling_std
from .primitives import DetectorOutput


def _output(primitive: str, detector: str, scores: np.ndarray, threshold: float, min_duration: int) -> DetectorOutput:
    safe = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    active = safe >= threshold
    active &= np.isfinite(scores)
    intervals = _intervals(active, safe, primitive=primitive, detector=detector, threshold=threshold, min_duration=min_duration)
    return DetectorOutput(primitive, detector, safe, active, float(threshold), intervals, {})


def rolling_ar1_score(values: Any, *, window: int = 63) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < window + 1:
        raise ValueError("values are too short for rolling AR1")
    scores = np.full(x.size, np.nan)
    for end in range(window, x.size):
        chunk = x[end - window : end]
        left, right = chunk[:-1], chunk[1:]
        left = left - np.mean(left)
        right = right - np.mean(right)
        denominator = np.sqrt(np.sum(left * left) * np.sum(right * right))
        scores[end] = np.sum(left * right) / denominator if denominator else 0.0
    return scores


def detect_mean_reversion(values: Any, *, threshold: float = 0.20, window: int = 63, min_duration: int = 5) -> DetectorOutput:
    """Detect negative local AR(1) dependence as a reversion-shape candidate."""

    scores = -rolling_ar1_score(values, window=window)
    return _output("MEAN_REVERSION", "negative_rolling_ar1", scores, threshold, min_duration)


def leverage_score(values: Any, *, window: int = 63) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < window + 1:
        raise ValueError("values are too short for leverage score")
    scores = np.full(x.size, np.nan)
    for end in range(window, x.size):
        lagged = x[end - window : end - 1]
        future_squared = x[end - window + 1 : end] ** 2
        denominator = np.sqrt(np.sum((lagged - lagged.mean()) ** 2) * np.sum((future_squared - future_squared.mean()) ** 2))
        corr = np.sum((lagged - lagged.mean()) * (future_squared - future_squared.mean())) / denominator if denominator else 0.0
        scores[end] = -corr
    return scores


def detect_leverage(values: Any, *, threshold: float = 0.15, window: int = 63, min_duration: int = 5) -> DetectorOutput:
    return _output("LEVERAGE", "negative_return_future_variance", leverage_score(values, window=window), threshold, min_duration)


def regime_shift_score(values: Any, *, short_window: int = 21, long_window: int = 126) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < long_window + 1:
        raise ValueError("values are too short for regime score")
    short_mean = rolling_mean(x, short_window)
    long_mean = rolling_mean(x, long_window)
    short_vol = rolling_std(x, short_window)
    long_vol = rolling_std(x, long_window)
    mean_change = np.abs(short_mean - long_mean) / np.maximum(long_vol, 1e-12)
    vol_change = np.abs(short_vol - long_vol) / np.maximum(long_vol, 1e-12)
    return np.nan_to_num(mean_change, nan=0.0) + np.nan_to_num(vol_change, nan=0.0)


def detect_regime_transition(values: Any, *, threshold: float = 1.0, short_window: int = 21, long_window: int = 126, min_duration: int = 3) -> DetectorOutput:
    return _output("REGIME_TRANSITION", "rolling_mean_vol_shift", regime_shift_score(values, short_window=short_window, long_window=long_window), threshold, min_duration)
