# E7 calibrated financial XAI-Units

The calibrated Pattern Bank was used to generate 12 units for each model/method combination. The calibration is explicitly exploratory because E6 failed the conditional fidelity gate.

Exact Shapley remained numerically exact. Integrated Gradients matched the linear oracle up to finite-difference error. Bilinear permutation attribution had mean MAE (1.30\times10^{-6}). These results validate the XAI oracle and adapter implementation on financial-shaped controlled paths. They do not show that the paths reproduce real ETF dynamics.
