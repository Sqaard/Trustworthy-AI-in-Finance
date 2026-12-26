import numpy as np
import pytest

from financial_xai.error_decomposition import decompose_attribution_error


def test_error_decomposition_is_an_exact_vector_identity():
    result = decompose_attribution_error([1.0, 4.0], [0.5, 3.0], [0.0, 2.0])
    np.testing.assert_allclose(result.attribution_error, [0.5, 1.0])
    np.testing.assert_allclose(result.representation_error, [0.5, 1.0])
    np.testing.assert_allclose(result.total_error, [1.0, 2.0])
    assert result.identity_residual == 0.0


def test_norms_do_not_claim_additivity_of_l2_errors():
    result = decompose_attribution_error([1.0, -1.0], [0.0, -1.0], [0.0, 0.0])
    assert result.norms()["total_l2"] != result.norms()["attribution_l2"] + result.norms()["representation_l2"]


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        decompose_attribution_error([1, 2], [1], [0, 0])
