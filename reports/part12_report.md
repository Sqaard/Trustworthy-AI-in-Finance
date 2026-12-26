# Financial XAI-Units Part 12 report

## Scope

This report is generated from committed artifacts. It covers the foundation, primitive contracts, Pattern Bank, typed grammar, exact oracles, attribution adapters, current 44-file calibration screen, known-world validation, the first synthetic benchmark, error decomposition, and paired statistics.

## Market calibration

The strict common-date loader found **44 assets** and **274 common return rows**. **154 rows** through `2023-06-30` were used for threshold fitting. This alignment is intentionally documented because it differs from the earlier local 44-ETF report.

Thresholds were {
  "SHOCK": 3.5753691419290146,
  "DRAWDOWN_DEPTH": 0.0778113476010972,
  "VOLATILITY_CLUSTER": 0.11827014678199417,
  "TREND_ABS": 1.3201514004612822
}.

## Known-world detector validation

Shock sensitivity was 1.000 with precision 1.000. Drawdown-depth sensitivity was 0.903 with precision 0.389. The permutation negative control produced 3 Shock and 121 Drawdown false-positive points. These results support calibration work and do not establish validated primitives.

## Synthetic XAI-Units

The first run contains 42 units per model and method. Exact Shapley is the reference. Mean results are shown below.

| Model | Method | MAE | RMSE | Mean completeness residual |
|---|---|---:|---:|---:|
| bilinear | exact_shapley | 0.000e+00 | 0.000e+00 | 9.458e-18 |
| bilinear | permutation | 7.219e-07 | 1.444e-06 | 1.662e-17 |
| linear | exact_shapley | 3.567e-18 | 5.886e-18 | 1.295e-17 |
| linear | integrated_gradients | 5.193e-16 | 7.888e-16 | 2.177e-15 |
| linear | permutation | 4.525e-18 | 7.080e-18 | 1.990e-17 |

The paired bilinear permutation MAE difference relative to exact Shapley was 7.219e-07, with bootstrap interval [6.119e-07, 8.394e-07]. This is a Monte Carlo approximation result for the declared game, not evidence that one method is universally better.

## Error decomposition

The representation/attribution identity residual was 0.000e+00. Attribution MAE was 0.133, representation MAE was 0.200, and total MAE was 0.333 in the deterministic example.

## Limitations and next release gate

- The current market panel uses strict intersection and therefore is not the same sample as the earlier exploratory report.
- Detector thresholds are operational and require stronger specificity, block-preserving nulls, and held-out assets.
- The benchmark uses transparent models and small windows. It does not train a Transformer or claim FinFM generalization.
- Real-world economic causes are not inferred from a return pattern alone.

Part 13 will add release checks, provenance hashes, and a final reproducibility command.
