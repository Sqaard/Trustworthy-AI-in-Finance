# Audit of pre-existing local work

The working directory contained two substantial projects before this repository was cloned. They are not silently copied or modified in Part 1.

## `compositional_benchmark`

Location in the working directory: `../compositional_benchmark` relative to this repository's parent folder.

The project already implements a controlled generator with Trend, Mean Reversion, Volatility Clustering, Shock, Seasonality, and Regime Switching, strict composition splits, a causal patch-transformer, and P0/P1 reports. It also includes exploratory 44-ETF detector, soft alphabet, context-conditioned grammar, known-world validation, and segmentation-sensitivity experiments.

The strongest reusable result is a protocol result rather than a universal financial claim. M3 curriculum beat M4 controls in the recorded P0/P1 runs, but the reports correctly label the effects as preliminary and request more parameter profiles, path-level bootstrap intervals, and a second architecture. The 44-ETF work finds provisional Shock and Drawdown-depth entries, while Trend and Volatility-clustering detector agreement is low. The grammar stability report rejects a universal unconditional transition rule and motivates context conditioning.

Important negative findings to preserve:

- known-world detector sensitivity was high but precision was low,
- self-transition rules can be artifacts of segmentation,
- post-development and cross-group stability was not established,
- a daily 44-ETF panel is too small for universal grammar claims.

## `txai-bench`

Location in the working directory: `../txai-bench` relative to this repository's parent folder.

This project contains the broader XAI benchmark, model-free controls, temporal and market experiments, reports, and contract tests. It should be treated as a provenance source for attribution adapters and reporting discipline. Part 5 will import only documented interfaces, not opaque results.

## Data policy

No raw private data, API keys, large model checkpoints, or generated result directories are committed here. The source locations above, hashes, and future public data locks will be recorded in manifests. The Tiingo API key present in the working directory is intentionally excluded.
