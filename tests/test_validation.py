import numpy as np

from financial_xai.validation import (
    binary_metrics,
    boundary_iou,
    make_known_world,
    permutation_negative_control,
    validate_known_world,
)


def test_binary_metrics_counts_and_f1():
    result = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (result.tp, result.fp, result.fn, result.tn) == (1, 1, 1, 1)
    assert result.f1 == 0.5


def test_known_world_has_oracle_events():
    world = make_known_world()
    assert world.oracle_masks["SHOCK"].sum() == 3
    assert world.oracle_masks["DRAWDOWN_DEPTH"].sum() == 31
    metrics = validate_known_world(world)
    assert metrics["SHOCK"].recall > 0
    assert metrics["DRAWDOWN_DEPTH"].recall > 0


def test_permutation_negative_control_is_reported_separately():
    world = make_known_world()
    negative = permutation_negative_control(world)
    assert negative["SHOCK"].tp == 0
    assert negative["DRAWDOWN_DEPTH"].tp == 0


def test_boundary_iou_is_one_for_same_mask_and_zero_for_disjoint():
    left = np.array([0, 1, 1, 0], dtype=bool)
    assert boundary_iou(left, left) == 1.0
    assert boundary_iou(left, np.array([0, 0, 0, 1], dtype=bool)) == 0.0
