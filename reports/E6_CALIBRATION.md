# E6 exploratory Pattern Bank calibration

Parameters were fitted on the 36-asset development panel through 2020-12-31. A small grid searched volatility persistence, volatility innovation scale, jump probability, and jump scale. The objective used standard deviation, absolute-return autocorrelation, skewness, and excess kurtosis.

The grid improved the first calibration, but the generator still fails conditional fidelity. Real development facts have mean absolute-return autocorrelation 0.281, skew -0.344, and excess kurtosis 9.962. The selected synthetic world has values 0.123, -1.260, and 15.231 respectively. The generator also produces a positive return autocorrelation instead of the negative real value.

This is a useful negative result. The current additive drift plus stochastic volatility plus heavy-tailed jump model is insufficient for the observed ETF panel. It should not be used as a validated financial Pattern Bank. The next generator must model leverage asymmetry, cross-asset factors, and calibrated event durations before XAI experiments are interpreted as financial.
