# Attribution error by financial profile

[Project overview](../../README.md) · [All scores and intervals](scores.csv) · [Analysis code](../../scripts/profile_errors.py)

**Question.** In a three-source mixture, how accurately does each method recover the contribution of the source drawn from a particular profile?

## Design

- We grouped ETF windows using MODWT-MRA, Scattering Spectra, return statistics and local descriptors. P0 describes frequent losses, P1 low dispersion, P2 high dispersion and P4 rising volatility. P3 and P5 describe negative and positive links between returns and subsequent squared returns. These are profile labels of the donors, not causal labels.
- The test panel consists of 166 equal-weight mixtures, each with 128 daily log returns and three distinct profiles. A source combines the mean and scale of one window with the standardized shape of another from the same profile. Donors came from 14 held-out ETFs in 2024–November 2026. This period has been examined before.
- The fixed rule weights realized volatility, maximum drawdown and largest daily loss by 0.5, 0.3 and 0.2 after division by each training 90th percentile. Five neural networks with three hidden layers of 100 units learned to approximate this rule.
- A player is one source. Switching it off replaces its share with a fixed Gaussian background, retaining the scale and denominator. All eight subsets are evaluated through the risk features and model. Each model has its own exact Shapley reference.

## Results

Each cell is relative error in percent. Lower is better. Bold indicates the smallest observed value in each column.

### Handcrafted

| Method | P0 | P1 | P2 | P3 | P4 | P5 |
|---|---:|---:|---:|---:|---:|---:|
| DeepLIFT | 16.61 | 7.63 | 31.06 | 10.35 | 15.26 | 14.08 |
| Input × Gradient | 309.39 | 124.31 | 542.53 | 178.32 | 283.51 | 247.50 |
| Integrated Gradients | **14.43** | **7.20** | 33.74 | **9.47** | **14.21** | **12.08** |
| KernelSHAP | 40.16 | 21.73 | 57.66 | 23.52 | 30.36 | 28.64 |
| SV Sampling | 22.88 | 11.38 | **30.14** | 14.84 | 17.86 | 17.34 |
| LIME Linear | 26.64 | 13.83 | 38.72 | 18.52 | 20.72 | 20.40 |
| LIME Lasso | 57.85 | 41.20 | 60.09 | 44.75 | 53.60 | 54.19 |

### Trained

| Method | P0 | P1 | P2 | P3 | P4 | P5 |
|---|---:|---:|---:|---:|---:|---:|
| DeepLIFT | 16.68 | 7.66 | 31.15 | 10.33 | 15.25 | 14.15 |
| Input × Gradient | 309.44 | 124.49 | 544.47 | 178.44 | 283.42 | 247.81 |
| Integrated Gradients | **14.42** | **7.21** | 33.62 | **9.59** | **14.43** | **12.16** |
| KernelSHAP | 40.17 | 21.72 | 57.69 | 23.52 | 30.34 | 28.59 |
| SV Sampling | 22.88 | 11.37 | **30.13** | 14.83 | 17.83 | 17.34 |
| LIME Linear | 26.64 | 13.81 | 38.64 | 18.56 | 20.72 | 20.33 |
| LIME Lasso | 57.86 | 41.20 | 60.12 | 44.81 | 53.56 | 54.20 |

## Metric and uncertainty

For each profile, retain just its source coordinate per mixture. Pool across five runs and report 100 times the square root of the sum of squared attribution errors divided by the sum of squared reference contributions. This ratio may exceed 100%. The estimates use 91, 78, 68, 91, 87 and 83 mixtures respectively for P0 through P5.

We resampled the ten unordered triples containing each profile and the five runs with replacement, pairing methods within each draw. The CSV gives the 2.5th and 97.5th percentiles across 4,999 draws. The fixed rule does not change across runs. Repeated donors and overlapping market periods limit the interpretation to this panel.

For P2 on trained networks, SV Sampling scored 30.13% (24.18–39.44%). The ranking alone does not establish statistical superiority. Changing the operation, baseline or reference can change the ranking.

## Reproduction boundary

Run python scripts/profile_errors.py from the repository root to inspect the public scores. The score calculation and bootstrap can be rerun with --arrays PATH when the local evaluation arrays are available. This option rewrites scores.csv. The two input files profile_H.npz and profile_M.npz contain pat (166 × 3 profile identifiers), phi (5 × 166 × 3 reference values), est (5 × 7 × 166 × 3 estimates) and method (seven ordered names).

The public release contains aggregate results and scoring code only. Rebuilding the donor bank, fitting the networks and generating per-case attributions require unpublished inputs.
