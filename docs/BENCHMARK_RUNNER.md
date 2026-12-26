# Part 9 synthetic XAI-Units benchmark

The benchmark enumerates singleton, pair, and triple compositions of four core mechanisms (`DRIFT`, `MEAN_REVERSION`, `VOLATILITY_CLUSTER`, `SHOCK`). Each composition is generated under three seeds and presented to a fixed linear model and a fixed bilinear interaction model.

The evaluated adapters are exact Shapley, Integrated Gradients, and permutation attribution for the linear model. Exact Shapley and permutation attribution are evaluated for the bilinear model. The reference is computed under the same interventional baseline game.

The first run is intentionally small. It is a software and oracle check, not a general ranking of XAI methods. The next parts will add temporal groups, mechanism-level counterfactuals, calibrated market paths, multiple horizons, and path-level uncertainty intervals.

Run it with

```powershell
python scripts/run_xai_benchmark.py `
  --output reports/xai_units.csv `
  --summary reports/xai_units_summary.json
```

All rows retain the scenario, seed, model, method, error metrics, completeness residual, and evaluation count. This makes a negative result useful because it identifies whether the error arises from approximation, interaction allocation, or the declared game.
