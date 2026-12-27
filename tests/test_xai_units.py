import numpy as np

from financial_xai.oracles import LinearWindowModel
from financial_xai.xai_units import interval_shapley, mechanism_shapley


def test_interval_shapley_uses_declared_nonoverlapping_players():
    model = LinearWindowModel(np.ones(6))
    result = interval_shapley(model.predict, np.arange(6, dtype=float), np.zeros(6), [(0, 1), (2, 5)])
    assert result.groups == ((0, 1), (2, 3, 4, 5))
    np.testing.assert_allclose(result.values, [1.0, 14.0])


def test_mechanism_shapley_allocates_additive_components():
    model = LinearWindowModel(np.ones(4))
    values = mechanism_shapley(model.predict, {"DRIFT": np.ones(4), "SHOCK": np.array([0.0, 1.0, 0.0, 0.0])})
    assert values["DRIFT"] == 4.0
    assert values["SHOCK"] == 1.0
