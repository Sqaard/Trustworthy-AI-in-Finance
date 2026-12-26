import numpy as np
import pytest

from financial_xai.pattern_bank import PatternBank, PatternParameters


def test_pattern_bank_reconstructs_returns_from_logged_components():
    world = PatternBank().generate(["DRIFT", "SHOCK", "VOLATILITY_CLUSTER"], seed=7, length=128)
    np.testing.assert_allclose(world.returns, sum(world.components.values()), atol=1e-12)
    assert world.states["CONDITIONAL_SIGMA"].shape == world.returns.shape
    assert world.metadata()["active"] == ["DRIFT", "SHOCK", "VOLATILITY_CLUSTER"]


def test_toggle_pair_reuses_background_noise():
    bank = PatternBank()
    on, off = bank.counterfactual_pair(["DRIFT", "SHOCK"], toggle="SHOCK", seed=11, length=256)
    np.testing.assert_allclose(on.components["DRIFT"], off.components["DRIFT"])
    np.testing.assert_allclose(on.components["VOLATILITY_CLUSTER"], off.components["VOLATILITY_CLUSTER"])
    np.testing.assert_allclose(on.states["CONDITIONAL_SIGMA"], off.states["CONDITIONAL_SIGMA"])
    assert np.any(on.returns != off.returns)


def test_toggle_absent_from_active_is_still_a_valid_pair():
    on, off = PatternBank().counterfactual_pair(["DRIFT"], toggle="MEAN_REVERSION", seed=4, length=64)
    assert "MEAN_REVERSION" in on.active
    assert "MEAN_REVERSION" not in off.active


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        PatternBank(PatternParameters(shock_probability=1.5))


def test_same_seed_and_active_set_is_bitwise_reproducible():
    bank = PatternBank()
    left = bank.generate(["DRIFT", "SEASONALITY"], seed=19, length=100)
    right = bank.generate(["DRIFT", "SEASONALITY"], seed=19, length=100)
    np.testing.assert_array_equal(left.returns, right.returns)
