from financial_xai.benchmark import run_benchmark
from financial_xai.pattern_bank import PatternBank, PatternParameters


def test_benchmark_accepts_calibrated_pattern_bank():
    bank = PatternBank(PatternParameters(leverage_strength=0.1))
    rows = run_benchmark(scenarios=[("DRIFT", "LEVERAGE")], seeds=[7], length=6, bank=bank)
    assert rows
