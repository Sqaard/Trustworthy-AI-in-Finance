import numpy as np
import pytest

from financial_xai.attribution import (
    attribution_metrics,
    integrated_gradients,
    occlusion_attribution,
    permutation_attribution,
    shapley_attribution,
)
from financial_xai.oracles import LinearWindowModel


def test_integrated_gradients_matches_linear_oracle():
    model = LinearWindowModel(np.array([1.0, -2.0, 0.5]))
    x = np.array([2.0, 3.0, -1.0])
    baseline = np.zeros(3)
    result = integrated_gradients(model.predict, x, baseline, steps=16)
    np.testing.assert_allclose(result.values, np.array([2.0, -6.0, -0.5]), atol=1e-6)
    assert abs(result.completeness_residual) < 1e-5


def test_exact_shapley_adapter_has_zero_linear_error():
    model = LinearWindowModel(np.array([1.0, -2.0, 0.5]))
    x = np.array([2.0, 3.0, -1.0])
    result = shapley_attribution(model.predict, x, np.zeros(3))
    np.testing.assert_allclose(result.values, [2.0, -6.0, -0.5])
    assert attribution_metrics(result, result.values)["mae"] == 0.0


def test_permutation_attribution_is_reproducible_and_complete_for_linear_model():
    model = LinearWindowModel(np.array([1.0, -2.0, 0.5]))
    x = np.array([2.0, 3.0, -1.0])
    left = permutation_attribution(model.predict, x, np.zeros(3), n_permutations=256, seed=7)
    right = permutation_attribution(model.predict, x, np.zeros(3), n_permutations=256, seed=7)
    np.testing.assert_array_equal(left.values, right.values)
    assert abs(left.completeness_residual) < 1e-12


def test_occlusion_supports_group_players():
    model = LinearWindowModel(np.array([1.0, 1.0, 1.0, 1.0]))
    x = np.array([1.0, 2.0, 3.0, 4.0])
    result = occlusion_attribution(model.predict, x, np.zeros(4), [[0, 1], [2], [3]])
    np.testing.assert_allclose(result.values, [1.5, 1.5, 3.0, 4.0])


def test_invalid_group_is_rejected():
    with pytest.raises(ValueError):
        occlusion_attribution(lambda x: float(np.sum(x)), np.ones(3), np.zeros(3), [])
