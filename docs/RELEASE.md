# Part 13 release gate

The first public release is a foundation and controlled benchmark release. It includes 13 reviewable parts and 51 deterministic tests at the time of the release check.

## Reproduce

```powershell
python -m pip install -e .
python -m pytest -q
python scripts/validate_known_world.py --output reports/known_world_validation.json
python scripts/run_xai_benchmark.py --output reports/xai_units.csv --summary reports/xai_units_summary.json
python scripts/run_statistics.py reports/xai_units.csv --output reports/xai_units_stats.json
python scripts/run_error_decomposition.py --output reports/error_decomposition.json
python scripts/build_report.py --root reports
python scripts/reproducibility_check.py --output reports/release_manifest.json
```

The repository contains no private price data, API keys, model checkpoints, or large generated event tables. The local 44-file calibration summary records its strict alignment policy and source filenames. A future empirical release must add a public data lock, stronger missing-value policy, held-out assets, and block-preserving nulls before making market-level primitive claims.

## Claim boundary

The release demonstrates an auditable software foundation, controlled counterfactual generation, typed composition, exact oracles, and reproducible synthetic XAI-unit checks. It does not claim a validated universal financial grammar, a causal interpretation of detected events, or improved FinFM generalization.
