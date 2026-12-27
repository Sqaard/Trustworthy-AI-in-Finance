# Stage 2 — Financial Primitive Discovery

## Results

The primitive library now stores mathematical definition, observable feature, generator mechanism, detector, parameters, boundary rule, uncertainty, null model and falsification criterion.

The current 36-asset development screen produced

| Candidate | Mean detector agreement |
|---|---:|
| Shock | 0.404 |
| Trend | 0.239 |
| Volatility cluster | 0.204 |

The corrected screen detected 695 development events. Eight short-history assets were retained as a sensitivity group and excluded from the main 2016–2023 discovery panel. Shock detector coverage is 0.917.

![Detector agreement](figures/stage2_detector_agreement.svg)

## Reproducible artifacts

- Code `src/financial_xai/primitive_library.py`, `candidate_detectors.py`, `discovery.py`, `data_contract.py`
- Corrected result `reports/E1_DETECTOR_SCREEN_CORRECTED.json`
- Known-world result `reports/known_world_validation.json`
- Stability result `reports/E5_STABILITY.json`
- Tests `tests/test_primitive_library.py`, `tests/test_discovery.py`, `tests/test_validation.py`

## Limitations

- Detector thresholds are operational and fitted on one development split.
- No external news or causal identification is used.
- Drawdown currently has one main detector family, so detector agreement is incomplete.
- Short-history assets and missingness policies affect transfer.

## Negative results

Trend and volatility views disagree strongly. Corrected Shock persistence disappears post-development. No primitive is declared a universal economic mechanism.
