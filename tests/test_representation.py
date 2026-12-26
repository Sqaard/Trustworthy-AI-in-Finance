import numpy as np
import pytest

from financial_xai.representation import (
    LogReturnSeries,
    RepresentationBundle,
    haar_mra,
    reconstruct_haar,
    robust_scale,
    stylized_facts,
)


def test_prices_and_returns_round_trip():
    prices = np.exp(np.cumsum(np.r_[0.0, [0.01, -0.02, 0.005, 0.0]]))
    series = LogReturnSeries.from_prices(prices)
    np.testing.assert_allclose(series.reconstruct_prices(), prices)
    recovered = LogReturnSeries.from_returns(series.returns, prices[0])
    np.testing.assert_allclose(recovered.prices, prices)


def test_haar_reconstruction_is_exact_on_padded_signal():
    x = np.linspace(-1.0, 1.0, 31) + 0.1 * np.sin(np.arange(31))
    details, approximation = haar_mra(x, levels=3)
    reconstructed = reconstruct_haar(details, approximation)
    expected = np.pad(x, (0, 1), mode="reflect")
    np.testing.assert_allclose(reconstructed, expected, atol=1e-12)


def test_haar_rejects_invalid_levels():
    with pytest.raises(ValueError):
        haar_mra(np.arange(8.0), levels=0)


def test_robust_scale_is_zero_for_constant_series():
    assert robust_scale(np.ones(16)) == 0.0


def test_stylized_facts_are_finite_for_nonconstant_series():
    facts = stylized_facts(np.array([-2.0, -1.0, 0.0, 1.0, 3.0]))
    assert facts["std"] > 0
    assert np.isfinite(list(facts.values())).all()


def test_bundle_has_named_descriptive_layers():
    bundle = RepresentationBundle.from_returns(np.sin(np.linspace(0, 10, 64)), levels=4)
    assert len(bundle.haar_details) == 4
    assert {"acf_abs_return_lag1", "excess_kurtosis"}.issubset(bundle.facts)
