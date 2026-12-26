import numpy as np

from financial_xai.discovery import AssetSeries, fit_thresholds, masks_for_asset, run_screen


def _asset(name: str, offset: int = 0) -> AssetSeries:
    dates = tuple(f"2020-01-{i + 1:02d}" for i in range(1, 80))
    returns = np.zeros(79)
    returns[20 + offset] = 0.2
    returns[40:50] = -0.01
    return AssetSeries(name, dates, returns)


def test_discovery_thresholds_are_fitted_and_masks_have_expected_names():
    series = {"A": _asset("A"), "B": _asset("B", 1)}
    thresholds = fit_thresholds(series, train_end="2020-02-15")
    masks = masks_for_asset(series["A"], thresholds)
    assert {"SHOCK", "DRAWDOWN_DEPTH", "VOLATILITY_CLUSTER", "TREND_UP", "TREND_DOWN"}.issubset(masks)


def test_run_screen_keeps_short_assets_out():
    series = {"A": _asset("A"), "B": _asset("B", 1), "SHORT": AssetSeries("SHORT", ("2020-01-01",) * 32, np.zeros(32))}
    result = run_screen(series, train_end="2020-01-20", validation_end="2020-02-15", min_length=50)
    assert "SHORT" in result.rejected_short_assets
    assert result.assets == ("A", "B")
