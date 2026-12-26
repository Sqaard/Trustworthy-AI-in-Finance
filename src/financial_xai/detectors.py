"""Leakage-aware candidate detectors for Part 2.

All functions operate on a single return vector. Threshold fitting is a
separate function so callers can fit on a development prefix and apply the
result to a later period without accidentally refitting on the test data.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .primitives import DetectorOutput, EventInterval


def _series(values: Any) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite one-dimensional vector of length >= 2")
    return x


def rolling_mean(values: Any, window: int) -> np.ndarray:
    x = _series(values)
    if window < 1:
        raise ValueError("window must be positive")
    out = np.full(x.size, np.nan)
    csum = np.r_[0.0, np.cumsum(x)]
    n = np.arange(1, x.size + 1)
    valid = n >= window
    out[valid] = (csum[window:] - csum[:-window]) / window
    return out


def rolling_std(values: Any, window: int) -> np.ndarray:
    x = _series(values)
    if window < 2:
        raise ValueError("window must be at least 2")
    out = np.full(x.size, np.nan)
    for end in range(window - 1, x.size):
        out[end] = np.std(x[end - window + 1 : end + 1], ddof=1)
    return out


def rolling_median(values: Any, window: int) -> np.ndarray:
    x = _series(values)
    if window < 1:
        raise ValueError("window must be positive")
    out = np.full(x.size, np.nan)
    for end in range(window - 1, x.size):
        out[end] = np.median(x[end - window + 1 : end + 1])
    return out


def rolling_mad(values: Any, window: int) -> np.ndarray:
    x = _series(values)
    if window < 1:
        raise ValueError("window must be positive")
    out = np.full(x.size, np.nan)
    for end in range(window - 1, x.size):
        chunk = x[end - window + 1 : end + 1]
        med = np.median(chunk)
        out[end] = np.median(np.abs(chunk - med))
    return out


def fit_quantile_threshold(scores: Any, quantile: float, *, prefix_length: int | None = None) -> float:
    s = _series(scores)
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be strictly between 0 and 1")
    if prefix_length is None:
        prefix_length = s.size
    if prefix_length < 1 or prefix_length > s.size:
        raise ValueError("prefix_length must be within the score vector")
    finite = s[:prefix_length][np.isfinite(s[:prefix_length])]
    if finite.size == 0:
        raise ValueError("no finite scores in threshold-fitting prefix")
    return float(np.quantile(finite, quantile))


def _intervals(mask: np.ndarray, scores: np.ndarray, *, primitive: str, detector: str, threshold: float, min_duration: int, uncertainty: np.ndarray | None = None) -> tuple[EventInterval, ...]:
    if min_duration < 1:
        raise ValueError("min_duration must be positive")
    out: list[EventInterval] = []
    start: int | None = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        closing = start is not None and (not value or i == mask.size - 1)
        if closing:
            end = i if value and i == mask.size - 1 else i - 1
            if end - start + 1 >= min_duration:
                sl = slice(start, end + 1)
                score = float(np.mean(scores[sl]))
                conf = float(np.mean(np.clip(scores[sl] / max(abs(threshold), 1e-12), 0.0, 1.0)))
                unc = float(np.mean(uncertainty[sl])) if uncertainty is not None else max(0.0, 1.0 - conf)
                out.append(EventInterval(primitive, start, end, score, conf, unc, detector))
            start = None
    return tuple(out)


def _output(primitive: str, detector: str, scores: np.ndarray, threshold: float, min_duration: int, *, higher_is_active: bool = True, uncertainty: np.ndarray | None = None, metadata: dict[str, Any] | None = None) -> DetectorOutput:
    available = np.isfinite(scores)
    safe_scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    active = safe_scores >= threshold if higher_is_active else safe_scores <= threshold
    active &= available
    return DetectorOutput(primitive, detector, safe_scores, active, float(threshold), _intervals(active, safe_scores, primitive=primitive, detector=detector, threshold=threshold, min_duration=min_duration, uncertainty=uncertainty), metadata or {})


def robust_magnitude_score(returns: Any, *, window: int = 63) -> np.ndarray:
    r = _series(returns)
    med = rolling_median(r, window)
    mad = rolling_mad(r, window)
    return np.abs(r - np.nan_to_num(med, nan=0.0)) / np.maximum(1.4826022185 * np.nan_to_num(mad, nan=np.nan), 1e-12)


def detect_shocks(returns: Any, *, threshold: float = 8.0, window: int = 63, min_duration: int = 1) -> DetectorOutput:
    scores = robust_magnitude_score(returns, window=window)
    return _output("SHOCK", "rolling_robust_magnitude", scores, threshold, min_duration, metadata={"window": window})


def drawdown_depth_score(returns: Any, *, lookback: int = 63) -> np.ndarray:
    r = _series(returns)
    log_price = np.cumsum(r)
    out = np.full(r.size, np.nan)
    for end in range(lookback - 1, r.size):
        peak = np.max(log_price[end - lookback + 1 : end + 1])
        out[end] = peak - log_price[end]
    return out


def detect_drawdowns(returns: Any, *, threshold: float = 0.10, lookback: int = 63, min_duration: int = 5) -> DetectorOutput:
    scores = drawdown_depth_score(returns, lookback=lookback)
    return _output("DRAWDOWN_DEPTH", "rolling_peak_depth", scores, threshold, min_duration, metadata={"lookback": lookback})


def volatility_score(returns: Any, *, window: int = 21, baseline: int = 126) -> np.ndarray:
    r = _series(returns)
    local = rolling_std(r, window)
    log_local = np.log(np.maximum(local, 1e-12))
    out = np.full(r.size, np.nan)
    for end in range(baseline - 1, r.size):
        history = log_local[max(0, end - baseline + 1) : end + 1]
        history = history[np.isfinite(history)]
        if history.size:
            out[end] = log_local[end] - np.median(history)
    return out


def detect_volatility_clusters(returns: Any, *, threshold: float = 0.50, window: int = 21, baseline: int = 126, min_duration: int = 3) -> DetectorOutput:
    scores = volatility_score(returns, window=window, baseline=baseline)
    return _output("VOLATILITY_CLUSTER", "relative_log_volatility", scores, threshold, min_duration, metadata={"window": window, "baseline": baseline})


def trend_score(returns: Any, *, window: int = 21) -> np.ndarray:
    r = _series(returns)
    mean = rolling_mean(r, window)
    scale = rolling_std(r, window)
    return mean / np.maximum(scale / np.sqrt(window), 1e-12)


def detect_trend(returns: Any, *, direction: str, threshold: float = 1.5, window: int = 21, min_duration: int = 5) -> DetectorOutput:
    if direction not in {"up", "down"}:
        raise ValueError("direction must be up or down")
    base = trend_score(returns, window=window)
    scores = base if direction == "up" else -base
    return _output(f"TREND_{direction.upper()}", "rolling_mean_t_stat", scores, threshold, min_duration, metadata={"window": window})


def interval_iou(left: EventInterval, right: EventInterval) -> float:
    intersection = max(0, min(left.end, right.end) - max(left.start, right.start) + 1)
    union = left.duration + right.duration - intersection
    return intersection / union if union else 0.0


def mask_jaccard(left: DetectorOutput, right: DetectorOutput) -> float:
    if left.active.shape != right.active.shape:
        raise ValueError("detector outputs must have equal length")
    intersection = np.sum(left.active & right.active)
    union = np.sum(left.active | right.active)
    return float(intersection / union) if union else 1.0
