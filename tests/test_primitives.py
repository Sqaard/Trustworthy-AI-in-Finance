import numpy as np
import pytest

from financial_xai.detectors import (
    detect_drawdowns,
    detect_shocks,
    detect_trend,
    detect_volatility_clusters,
    fit_quantile_threshold,
    mask_jaccard,
)
from financial_xai.primitives import EventInterval, PrimitiveSpec, default_registry


def test_default_registry_keeps_candidates_separate_from_provisional_symbols():
    registry = default_registry()
    assert registry.get("SHOCK").status == "provisional"
    assert registry.get("TREND_UP").status == "candidate"
    assert "VOLATILITY_CLUSTER" in registry.names()


def test_registry_rejects_duplicate_without_explicit_replace():
    registry = default_registry()
    with pytest.raises(ValueError):
        registry.add(registry.get("SHOCK"))


def test_event_interval_validation_and_duration():
    event = EventInterval("SHOCK", 3, 5, 4.0, 0.8, 0.2, "test")
    assert event.duration == 3
    with pytest.raises(ValueError):
        EventInterval("SHOCK", 5, 3, 1.0, 0.5, 0.5, "test")


def test_known_world_shock_is_detected():
    returns = np.zeros(256)
    returns[120] = 0.25
    result = detect_shocks(returns, threshold=8.0, window=31)
    assert any(event.start <= 120 <= event.end for event in result.intervals)


def test_known_world_drawdown_and_volatility_are_detected():
    returns = np.zeros(256)
    returns[80:100] = -0.01
    returns[160:180] = 0.06 * np.sin(np.arange(20))
    drawdown = detect_drawdowns(returns, threshold=0.05, lookback=63, min_duration=3)
    volatility = detect_volatility_clusters(returns, threshold=0.01, window=5, baseline=21, min_duration=2)
    assert drawdown.intervals
    assert volatility.intervals


def test_trend_direction_is_explicit():
    returns = np.linspace(0.0, 0.02, 128)
    up = detect_trend(returns, direction="up", threshold=1.0, window=11, min_duration=5)
    down = detect_trend(returns, direction="down", threshold=1.0, window=11, min_duration=5)
    assert up.intervals
    assert not down.intervals


def test_threshold_fit_uses_only_requested_prefix():
    scores = np.r_[np.ones(50), np.full(50, 100.0)]
    threshold = fit_quantile_threshold(scores, 0.9, prefix_length=50)
    assert threshold == 1.0


def test_mask_jaccard_is_symmetric_and_bounded():
    returns = np.zeros(64)
    returns[20] = 0.25
    left = detect_shocks(returns, threshold=8.0, window=15)
    right = detect_shocks(returns, threshold=9.0, window=15)
    assert mask_jaccard(left, right) == mask_jaccard(right, left)
    assert 0.0 <= mask_jaccard(left, right) <= 1.0
