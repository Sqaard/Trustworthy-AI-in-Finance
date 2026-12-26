import numpy as np

from financial_xai.discovery import AssetSeries
from financial_xai.factor import leave_one_out_factor


def test_leave_one_out_factor_removes_common_component():
    dates = tuple(f"2020-01-{i + 1:02d}" for i in range(64))
    factor = np.sin(np.arange(64) / 5) * 0.01
    series = {
        "A": AssetSeries("A", dates, factor + 0.001),
        "B": AssetSeries("B", dates, factor - 0.001),
        "C": AssetSeries("C", dates, factor + 0.002),
        "D": AssetSeries("D", dates, factor - 0.002),
    }
    result = leave_one_out_factor(series, train_end="2020-02-15")
    assert result["A"].beta > 0.5
    assert np.std(result["A"].residual) < np.std(result["A"].returns)
