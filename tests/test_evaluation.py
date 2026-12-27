from financial_xai.benchmark import run_benchmark
from financial_xai.evaluation import evaluate_rows


def test_evaluation_report_contains_interaction_and_boundary_sections():
    rows = run_benchmark(scenarios=[("DRIFT",)], seeds=[7], length=6, n_permutations=16)
    report = evaluate_rows(rows)
    assert report.interaction_rows
    assert report.boundary_summary["mean_shifted_iou"] < 1
    assert report.claims
