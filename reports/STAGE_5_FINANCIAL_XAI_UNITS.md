# Stage 5 — Financial XAI-Units

## Results

The XAI layer contains linear and bilinear handcrafted models, exact time-player Shapley values, interval-player Shapley values, hidden-mechanism Shapley values, Integrated Gradients, permutation attribution and occlusion.

For 42 units per model/method group

| Model | Method | Mean MAE | Mean evaluations |
|---|---|---:|---:|
| Linear | Exact Shapley | (3.57\times10^{-18}) | 256 |
| Linear | Integrated Gradients | (5.19\times10^{-16}) | 512 |
| Linear | Permutation | (4.52\times10^{-18}) | 1,025 |
| Bilinear | Exact Shapley | 0 | 256 |
| Bilinear | Permutation | (7.22\times10^{-7}) | 1,025 |

![XAI accuracy](figures/stage5_xai_accuracy.svg)

## Reproducible artifacts

- Code `src/financial_xai/oracles.py`, `attribution.py`, `xai_units.py`, `error_decomposition.py`, `boundary_experiment.py`
- Reports `reports/E7_CALIBRATED_XAI_FINAL.md`, `reports/E9_BOUNDARY_EXPERIMENT.md`, `docs/XAI_UNITS_PLAYERS.md`
- Tests `tests/test_oracles.py`, `tests/test_attribution.py`, `tests/test_xai_units.py`, `tests/test_error_decomposition.py`

## Limitations

- The current models are handcrafted linear/bilinear controls.
- The attribution estimand is interventional and baseline-dependent.
- Mechanism Shapley is exact for declared component paths, not for unknown real mechanisms.
- Neural architectures and broad attribution libraries are deferred.

## Negative result

Boundary uncertainty creates representation error even when the attribution method is exact for the recovered representation. A detector mask is not a valid attribution oracle by itself.
