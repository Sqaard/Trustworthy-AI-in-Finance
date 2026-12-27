import numpy as np

from financial_xai.discovery import _jaccard
from financial_xai.validation import make_known_world, permutation_negative_control_details


def test_empty_detector_union_is_not_perfect_agreement():
    assert np.isnan(_jaccard(np.zeros(8, dtype=bool), np.zeros(8, dtype=bool)))


def test_negative_control_removes_oracle_shocks_before_permutation():
    details = permutation_negative_control_details(make_known_world())
    assert details["removed_oracle_indices"] == [80, 160, 220]
    assert details["detected_shock_indices_after_cleaning"] == []
