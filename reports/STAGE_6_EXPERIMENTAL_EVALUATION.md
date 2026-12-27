# Stage 6 — Experimental Evaluation

## Results

The consolidated evaluator combines accuracy, interaction handling, completeness, computational cost, boundary sensitivity, factor control and synthetic quality.

![Evaluation boundary summary](figures/stage6_evaluation_summary.svg)

The mean shifted-boundary IoU is 0.880. Mean shifted representation (L_2) error is 0.00257. The maximum controlled boundary error is 0.00445.

## Reproducible artifacts

- Consolidated report `reports/E13_FULL_EVALUATION.json`
- Human-readable report `reports/E13_FULL_EVALUATION.md`
- Protocol `docs/EVALUATION_PROTOCOL.md`
- Main experiment report `reports/MAIN_EXPERIMENT_REPORT_2026-12-26.md`
- Full regression suite currently contains 79 tests.

## Limitations

- No Transformer or FinFM training is included.
- No heavy server run on `tsinghua-quant` was required for these dependency-light controls.
- The 44-ETF panel is not a public data lock and has heterogeneous histories.
- Market-realism and causal economic interpretation remain independent acceptance gates.

## Negative results

The current generator is not accepted as market-realistic. The current grammar is not accepted as universal. These conclusions are part of the evaluation output.
