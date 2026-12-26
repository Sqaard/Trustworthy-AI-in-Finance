import numpy as np

from financial_xai.discovery import AssetSeries
from financial_xai.pattern_bank import PatternBank
from financial_xai.quality import evaluate_pattern_bank_quality


def test_quality_report_contains_fidelity_and_diversity_fields():
    dates = tuple(f"2020-01-{i + 1:02d}" for i in range(128))
    series = {"A": AssetSeries("A", dates, np.random.default_rng(7).normal(0, 0.01, 128))}
    report = evaluate_pattern_bank_quality(series, PatternBank(), active=("DRIFT", "VOLATILITY_CLUSTER"), n_paths=3, length=64)
    assert report.n_paths == 3
    assert report.diversity_mean_abs_correlation >= 0
    assert "acf_abs_return_lag1" in report.absolute_fact_errors
