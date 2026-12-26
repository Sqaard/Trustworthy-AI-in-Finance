import numpy as np

from financial_xai.discovery import AssetSeries
from financial_xai.stability import stability_rows


def test_stability_rows_compare_two_periods():
    dates = tuple(f"2020-01-{i + 1:02d}" for i in range(1, 80))
    returns = np.zeros(79)
    returns[[10, 20, 60]] = 0.2
    series = {"A": AssetSeries("A", dates, returns)}
    rows = stability_rows(series, train_end="2020-02-15", sequences=["SHOCK -> SHOCK"])
    assert len(rows) == 1
    assert rows[0].development_occurrences >= 0
