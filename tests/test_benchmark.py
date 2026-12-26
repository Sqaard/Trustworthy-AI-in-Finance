from financial_xai.benchmark import default_scenarios, run_benchmark, summarize


def test_default_scenarios_include_singletons_pairs_and_triples():
    scenarios = default_scenarios()
    lengths = {len(scenario) for scenario in scenarios}
    assert lengths == {1, 2, 3}


def test_benchmark_row_count_and_zero_exact_error():
    rows = run_benchmark(scenarios=[("DRIFT",), ("SHOCK", "VOLATILITY_CLUSTER")], seeds=[7], length=6, n_permutations=32)
    assert len(rows) == 10
    exact = [row for row in rows if row.method == "exact_shapley"]
    assert exact
    assert max(row.mae for row in exact) < 1e-12


def test_summary_is_grouped_by_model_and_method():
    rows = run_benchmark(scenarios=[("DRIFT",)], seeds=[7, 11], length=5, n_permutations=16)
    summary = summarize(rows)
    assert {(item["model"], item["method"]) for item in summary} == {("linear", "exact_shapley"), ("linear", "integrated_gradients"), ("linear", "permutation"), ("bilinear", "exact_shapley"), ("bilinear", "permutation")}
