import numpy as np

from financial_xai.calibration import fit_pattern_parameters
from financial_xai.discovery import AssetSeries


def test_fit_pattern_parameters_returns_exploratory_result():
    dates = tuple(f"2020-01-{i + 1:02d}" for i in range(128))
    returns = np.random.default_rng(7).normal(0, 0.01, 128)
    result = fit_pattern_parameters({"A": AssetSeries("A", dates, returns)}, train_end="2020-04-15")
    assert result.status == "exploratory"
    assert result.parameters.base_sigma > 0
