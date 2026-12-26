# E6 final exploratory calibration pass

The calibration search now compares exogenous log-AR volatility with a GARCH-like state, leverage strength, and shock sign bias. It selects the GARCH hypothesis with `alpha=0.12`, `beta=0.84`, and leverage strength 0.30 for the current development sample.

Across three generated seeds, the selected model has mean absolute-return autocorrelation 0.264 versus 0.281 in the panel. Its mean remains close to zero and its skew and kurtosis move in the correct direction, but squared-return autocorrelation remains below the panel target and return autocorrelation remains positive. The calibration is therefore improved and still exploratory.
