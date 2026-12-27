# Stage 3 — Financial Pattern Bank

## Results

The Pattern Bank supports fixed-background toggles, hidden-state logs, independent mechanism activation, GARCH, HARCH, long-memory controls, leverage, asymmetric jumps and a multivariate factor-parent extension.

The best current exploratory calibration uses GARCH-like volatility, leverage and jump (df=8). On 32 quality paths, mean absolute-return ACF error is 0.016 and excess-kurtosis error is 1.752. Mean cross-path absolute correlation is 0.025.

![Synthetic quality errors](figures/stage3_generator_quality.svg)

## Reproducible artifacts

- Code `src/financial_xai/pattern_bank.py`, `calibration.py`, `quality.py`, `multivariate.py`
- Calibration `reports/E6_CALIBRATION_TAILS.json`
- Quality `reports/E10_SYNTHETIC_QUALITY_TAILS.json`
- Multivariate metadata `reports/E12_MULTIVARIATE_BANK.json`
- Tests `tests/test_pattern_bank.py`, `tests/test_calibration.py`, `tests/test_quality.py`, `tests/test_multivariate.py`

## Limitations

- Calibration is exploratory and not a structural market estimate.
- The current panel is daily and lacks intraday realized volatility.
- Factor/residual coupling is implemented, but not fully calibrated across assets.
- Conditional event fidelity is not yet sufficient for market-realism claims.

## Negative results

HARCH and finite power-law controls did not match absolute and squared-return dependence simultaneously. The generator still underestimates squared-return memory and keeps a positive lag-1 return correlation in some calibrations.
