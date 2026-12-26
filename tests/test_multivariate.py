import numpy as np

from financial_xai.multivariate import FactorPatternBank


def test_factor_pattern_bank_records_factor_and_residual_parentage():
    panel = FactorPatternBank().generate(np.array([0.5, 1.0, 1.5]), seed=7, length=64)
    assert panel.returns.shape == (3, 64)
    assert panel.metadata()["n_assets"] == 3
    np.testing.assert_allclose(panel.returns[1] - panel.returns[0] * 2, panel.residual_worlds[1].returns - 2 * panel.residual_worlds[0].returns)
