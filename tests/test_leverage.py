import numpy as np

from financial_xai.pattern_bank import PatternBank


def test_leverage_toggle_changes_conditional_sigma_with_same_background():
    bank = PatternBank()
    on, off = bank.counterfactual_pair(["DRIFT", "VOLATILITY_CLUSTER"], toggle="LEVERAGE", seed=7, length=128)
    np.testing.assert_array_equal(on.components["DRIFT"], off.components["DRIFT"])
    assert np.any(on.states["CONDITIONAL_SIGMA"] != off.states["CONDITIONAL_SIGMA"])
    assert np.any(on.returns != off.returns)


def test_garch_volatility_model_is_reproducible():
    from financial_xai.pattern_bank import PatternParameters

    bank = PatternBank(PatternParameters(volatility_model="garch", vol_garch_alpha=0.08, vol_garch_beta=0.90))
    left = bank.generate(["DRIFT", "VOLATILITY_CLUSTER"], seed=7, length=128)
    right = bank.generate(["DRIFT", "VOLATILITY_CLUSTER"], seed=7, length=128)
    np.testing.assert_array_equal(left.returns, right.returns)
