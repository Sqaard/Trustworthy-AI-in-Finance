import numpy as np

from financial_xai.candidate_detectors import detect_leverage, detect_mean_reversion, detect_regime_transition
from financial_xai.primitive_library import primitive_library


def test_library_contains_all_candidate_families():
    library = primitive_library()
    assert {"SHOCK", "DRAWDOWN_DEPTH", "MEAN_REVERSION", "LEVERAGE", "REGIME_TRANSITION", "MARKET_FACTOR"}.issubset(library)
    assert all(entry.falsification for entry in library.values())


def test_candidate_detectors_return_intervals():
    rng = np.random.default_rng(7)
    values = rng.normal(size=256)
    assert detect_mean_reversion(values, window=21).scores.shape == values.shape
    assert detect_leverage(values, window=21).scores.shape == values.shape
    assert detect_regime_transition(values, short_window=10, long_window=40).scores.shape == values.shape
