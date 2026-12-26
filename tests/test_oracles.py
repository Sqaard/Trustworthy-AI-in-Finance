import numpy as np
import pytest

from financial_xai.oracles import (
    BilinearWindowModel,
    LinearWindowModel,
    exact_linear_attribution,
    exact_shapley,
    make_linear_unit,
)
from financial_xai.pattern_bank import PatternBank


def test_exact_linear_attribution_is_complete():
    model = LinearWindowModel(np.array([1.0, -2.0, 0.5]))
    x = np.array([2.0, 3.0, -1.0])
    baseline = np.zeros(3)
    phi = exact_linear_attribution(model, x, baseline)
    assert np.isclose(phi.sum(), model.predict(x) - model.predict(baseline))


def test_exact_shapley_matches_linear_closed_form():
    model = LinearWindowModel(np.array([1.0, -2.0, 0.5]))
    x = np.array([2.0, 3.0, -1.0])
    baseline = np.array([0.2, -0.5, 0.7])
    generic = exact_shapley(model.predict, x, baseline)
    closed = exact_linear_attribution(model, x, baseline)
    np.testing.assert_allclose(generic, closed, atol=1e-12)


def test_bilinear_oracle_allocates_interaction_between_players():
    model = BilinearWindowModel(np.array([1.0, 2.0]), pair=(0, 1), interaction=3.0)
    x = np.array([2.0, 4.0])
    phi = exact_shapley(model.predict, x, np.zeros(2))
    assert np.isclose(phi.sum(), model.predict(x) - model.predict(np.zeros(2)))
    assert np.isclose(phi[0], 2.0 + 0.5 * 3.0 * 2.0 * 4.0)
    assert np.isclose(phi[1], 8.0 + 0.5 * 3.0 * 2.0 * 4.0)


def test_xai_unit_has_mechanism_and_time_ground_truth():
    world = PatternBank().generate(["DRIFT", "SHOCK"], seed=7, length=32)
    model = LinearWindowModel(np.linspace(-1, 1, 32))
    unit = make_linear_unit(world, model, unit_id="example")
    assert unit.unit_id == "example"
    assert set(unit.mechanism_attribution) == set(world.components)
    assert abs(unit.completeness_residual) < 1e-12


def test_exact_enumeration_is_limited():
    model = LinearWindowModel(np.ones(13))
    with pytest.raises(ValueError):
        exact_shapley(model.predict, np.ones(13), np.zeros(13))
