import numpy as np
import pytest

from financial_xai.statistics import benjamini_hochberg, paired_bootstrap, paired_randomization_pvalue


def test_paired_bootstrap_is_reproducible_and_contains_estimate():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([0.5, 1.5, 2.5, 3.5])
    left = paired_bootstrap(a, b, n_resamples=1000, seed=7)
    right = paired_bootstrap(a, b, n_resamples=1000, seed=7)
    assert left == right
    assert left.estimate == 0.5
    assert left.lower <= left.estimate <= left.upper


def test_randomization_pvalue_has_plus_one_correction():
    pvalue = paired_randomization_pvalue(np.ones(4), np.zeros(4), n_resamples=100, seed=7)
    assert 0 < pvalue <= 1


def test_bh_controls_rejections_in_sorted_order():
    reject = benjamini_hochberg([0.001, 0.01, 0.2, 0.8], q=0.05)
    assert reject.tolist() == [True, True, False, False]


def test_invalid_pvalues_rejected():
    with pytest.raises(ValueError):
        benjamini_hochberg([0.1, 1.2])
