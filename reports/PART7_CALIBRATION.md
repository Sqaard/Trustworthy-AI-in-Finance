# Part 7 calibration record

This record was produced from the local 44-file ETF directory that was available during Part 7. The loader used the strict common-date intersection. It found 44 assets and 274 common return rows, with 154 rows through 2023-06-30 used for threshold fitting and 120 rows held after the cutoff.

The strict intersection starts in 2022 because the source directory mixes instruments with different listing histories. This is a data-contract finding. It is not comparable to the earlier exploratory report that used a different alignment policy and reported 2,812 calendar rows from 2016–2023. The two results must not be merged. A future data-lock part will define whether the panel is asset-specific, a balanced US-only subset, or an explicitly missing-value-aware panel.

## Fitted thresholds

| Candidate | Development quantile | Threshold |
|---|---:|---:|
| Shock | 0.995 | 3.575369 |
| Drawdown depth | 0.80 | 0.077811 |
| Volatility cluster | 0.80 | 0.118270 |
| Absolute trend score | 0.80 | 1.320151 |

The counts in `calibration_44etf.json` are descriptive operational output. They do not validate a primitive or a grammar rule. The source files remain outside the repository.
