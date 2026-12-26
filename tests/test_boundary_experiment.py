from financial_xai.boundary_experiment import run_boundary_experiment


def test_boundary_experiment_has_zero_error_at_true_boundary():
    rows = run_boundary_experiment(length=128)
    center = next(row for row in rows if row.shift == 0)
    assert center.interval_iou == 1.0
    assert center.representation_l2 == 0.0
    assert rows[0].representation_l2 > 0
