# Methodological audit corrections

The independent audit identified four issues. They are now corrected in code and re-run.

## 1. Shock detector agreement

The previous `SHOCK_ROBUST` and `SHOCK_MEDIAN` views were near-collinear because both divide a daily return magnitude by a local robust scale. A third local-jump residual view was added and the discovery screen now requires robust and local-jump agreement.

| Quantity | Previous | Corrected |
|---|---:|---:|
| Shock agreement | 0.887 | 0.404 |
| Shock agreement coverage | not reported | 0.917 |
| Development Shock events | 120 | 63 |
| Post-development Shock events | 3 | 0 |

The old 0.887 value must not be used as evidence of reliable Shock discovery.

## 2. Empty-mask agreement

An empty union no longer receives automatic agreement 1.0. Agreement is now reported with coverage. This prevents rare-event reliability from being inflated by pairs of detectors that both fire nowhere.

## 3. Known-world negative control

The previous permutation control permuted paths that still contained injected shocks. The corrected control removes oracle shock indices before permutation and reports removed indices and detected indices after cleaning.

The corrected Shock negative control has zero false-positive points after removal. The original result is superseded.

## 4. Shock sensitivity

With background standard deviation 0.003 and fixed E1 thresholds, detection probability is

| Injected amplitude | Sigma units | Detection probability |
|---:|---:|---:|
| 0.009 | 3σ | 0.1% |
| 0.015 | 5σ | 2.4% |
| 0.021 | 7σ | 24.4% |
| 0.027 | 9σ | 71.0% |
| 0.036 | 12σ | 99.2% |

The previous 15% shock on 0.3% noise was a 50σ impulse and therefore only tested an extreme software control.

## 5. High-resolution composition nulls

The corrected detector screen contains 695 development events. With 9,999 null replicates

- block-preserving null: 10 FDR-rejected exploratory sequences
- circular-shift null: 9 FDR-rejected exploratory sequences
- iid null with 199 replicates: 15 FDR-rejected sequences

The previous claim of zero significant sequences was caused by the old Shock detector and insufficient null resolution. The corrected significant sequences remain exploratory. They require held-out asset stability, order-vs-unordered controls, duration correction and economic interpretation before entering the Financial Grammar.

## Reproducible artifacts

- `reports/E1_DETECTOR_SCREEN_CORRECTED.json`
- `reports/known_world_validation_corrected.json`
- `reports/shock_sensitivity_corrected.json`
- `reports/E4_COMPOSITION_DISCOVERY_BLOCK_9999.json`
- `reports/E4_COMPOSITION_DISCOVERY_CIRCULAR_9999.json`
- `reports/E4_COMPOSITION_DISCOVERY_IID_CORRECTED.json`
