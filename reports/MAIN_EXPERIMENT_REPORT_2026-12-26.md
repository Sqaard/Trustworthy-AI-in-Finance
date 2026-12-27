# Main experiments report

## Frozen protocol

The current work follows representation → primitive → composition → generator → explanation. The market panel uses assetwise finite windows from 2016-02-02 to 2023-12-29, thresholds fitted through 2020-12-31, and 36 assets with sufficient history. Eight short-history assets are retained as a sensitivity group.

## Results

### E0 data contract

The source directory contains 44 assets, 2,811 union return dates, and only 274 dates in the strict 44-asset intersection. The alignment policy is therefore part of the scientific design. No imputation is used.

### E1 detector screen

Shock has mean agreement 0.887 between robust-magnitude and median-jump views. Trend agreement is 0.239. Volatility agreement is 0.204 between relative-volatility and absolute-return-autocorrelation views. Only Shock is provisionally reproducible at detector level.

### E4 composition discovery

The development sample contains 752 detected events. Under a block-preserving label null, no ordered pair or triple survives FDR at (q=0.05). Under iid label permutation, 14 sequences are FDR-rejected. The iid result is treated as a false-positive sensitivity control.

A circular-shift null also yields zero FDR-rejected sequences. The dependence-aware negative result is stable across two null constructions.

### E5 stability

Shock self-persistence disappears in the post-development period. Drawdown self-persistence transfers with a ratio near one, but its block-null test is not significant. No universal grammar rule is accepted.

### E6 calibrated generator

Grid calibration with a GARCH-like volatility state improves the initial synthetic distribution. Across three seeds, absolute-return autocorrelation is 0.264 versus 0.281 in the development panel. Squared-return autocorrelation remains too low and return autocorrelation remains positive. Conditional fidelity remains exploratory.

### E7 XAI-Units

Exact Shapley is numerically exact. Integrated Gradients matches the linear oracle within finite-difference error. Bilinear permutation attribution has mean MAE (1.30\times10^{-6}). These are controlled oracle results under exploratory financial-shaped paths.

### E8 factor control

The leave-one-out cross-asset median factor has median beta 0.959 and reduces residual standard deviation to 0.840 of raw dispersion. Volatility memory remains in the residual process.

### E9 boundary sensitivity

A three-session boundary shift reduces interval IoU to 0.824 and creates non-zero representation error under an exact attribution oracle. Boundary uncertainty must therefore be measured separately from attribution approximation.

### E10 synthetic quality

The 32-path quality run shows low cross-path correlation and improved marginal tail fidelity after selecting jump degrees of freedom 8. Excess-kurtosis error falls to 1.752 and absolute-return autocorrelation error is 0.016. Squared-return autocorrelation error remains 0.079.

### E11 volatility controls

HARCH and finite power-law controls do not simultaneously match absolute and squared-return dependence. GARCH plus leverage remains the best current hypothesis, with conditional fidelity still exploratory.

### E12 multivariate Pattern Bank

The factor-parent bank generates a shared factor path, asset-specific residual worlds, beta exposures, hidden-state logs, and parentage metadata. It is ready for future factor/residual XAI units, but its market calibration has not yet passed the residual fidelity gate.

### E13 consolidated evaluation

The evaluator now aggregates accuracy, interaction handling, computational cost, and boundary sensitivity. It reports 42 units per model/method group, with exact oracle controls and explicit claim limits.

## Decisions

- No composition enters the accepted financial grammar.
- No market-calibrated generator is used for scientific claims yet.
- The next generator must include residual volatility memory, leverage asymmetry, jump-shape classes, duration distributions, and cross-asset coupling.
- XAI evaluation can proceed on controlled units while market realism remains an independent gate.
