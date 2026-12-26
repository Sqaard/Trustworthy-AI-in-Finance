# Part 7 market calibration contract

The market layer connects the controlled Pattern Bank to the existing 44-ETF experiments without committing raw files. It reads long-format CSV files with `date` and `ret`, or computes log returns from positive `close` prices.

## Leakage policy

`calibrate_panel` receives an explicit `train_end`. Detector thresholds are fitted only on the development prefix. The same thresholds are then applied to the complete panel for event counts. No post-development value influences the threshold.

## Current operational thresholds

- `SHOCK` uses the 99.5th percentile of rolling robust magnitude.
- `DRAWDOWN_DEPTH` uses the 80th percentile of rolling peak depth.
- `VOLATILITY_CLUSTER` uses the 80th percentile of relative log volatility.
- `TREND_ABS` uses the 80th percentile of absolute rolling t-statistic.

These are operational definitions for a calibration screen. They do not settle the ontology. The previous 44-ETF audit found that Shock and Drawdown-depth had stronger detector consistency, while Trend and Volatility clustering remained unresolved.

## Reproduction

```powershell
python scripts/calibrate_44etf.py ..\FA_methods_selection\lab\bridge\composition\data `
  --train-end 2020-12-31 --output reports\calibration_44etf.json
```

The output records the panel dimensions, development size, fitted thresholds, event counts, and source filenames. It excludes prices and raw events so that public commits remain lightweight.
