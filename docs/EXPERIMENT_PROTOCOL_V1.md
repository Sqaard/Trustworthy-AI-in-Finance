# Main experiment protocol v1

This document freezes the sequence for the main empirical work. The protocol follows the distinction between representation, primitive, composition, generator, and explanation.

## Theory anchors

1. **Chronos KernelSynth** samples a bank of basis kernels and combines them with addition or multiplication before drawing a Gaussian-process path. The transferable idea is a bank, a composition operator, and a recorded expression. Its generic kernels are not financial primitives.
2. **CauKer** combines GP kernel composition with structural causal models and keeps a composition graph. The transferable idea is explicit parentage and controlled synthetic pretraining. Its generic roots do not establish financial meaning.
3. **Aubrun et al.** use wavelet scattering embeddings to classify financial jumps by volatility asymmetry, trend, and mean reversion. This supports the use of multi-view jump representations and warns that a shock is a family of shapes rather than one binary outlier.
4. **XAI-Units** pairs procedurally generated data with deterministic model behaviour and ground-truth attributions. The financial extension must add event uncertainty, temporal overlap, mechanism-level counterfactuals, and market-calibrated scenarios.

## Frozen objects

### Observation design

- source files and asset identifiers
- price field and corporate-action policy
- return definition
- calendar and time zone
- missing-value and alignment policy
- development, validation, and final test dates
- asset holdout policy

### Representation

For positive adjusted prices (P_{i,t}), use (r_{i,t}=\log P_{i,t}-\log P_{i,t-1}). Record raw price provenance separately. Use MODWT/MRA, scattering, rolling statistics, drawdown geometry, dictionary/motif views, and factor residuals as representations. A representation never receives a primitive label automatically.

### Primitive

Each candidate has a detector, boundary rule, parameters, confidence, uncertainty, null, and falsification criterion. Hard events are derived from soft states only after the threshold and hysteresis policy are frozen on development data.

### Composition

An ordered composition includes primitive identities, durations, intensities, gaps, context, and interaction rule. Ordered sequences and unordered co-occurrences are separate hypotheses.

## Sequential experiments

### E0. Data contract and representation audit

Compare strict intersection, union-with-missingness, and assetwise windows. Report asset histories, coverage, date ranges, and the impact of each policy. Do not mine events before selecting the policy.

### E1. Multi-view primitive detectors

Compute soft scores for shock, drawdown, volatility memory, directional persistence, mean reversion, regime transition, and cross-asset factor exposure. Fit thresholds on development data only.

### E2. Known-world specificity

Inject events with known onset, duration, sign, intensity, and background seed. Measure sensitivity, precision, boundary IoU, and false positives under dependence-preserving nulls.

### E3. Detector agreement and soft alphabet

Compare mathematically distinct detectors. Preserve disagreement and uncertainty. Promote a symbol only when detector agreement, known-world specificity, and stability gates are met.

### E4. Temporal composition discovery

Mine ordered pairs and triples. Compare against block-permutation, circular-shift, and label-preserving surrogates. Test whether order adds information beyond the unordered set. Control the complete search with Benjamini–Hochberg.

### E5. Stability and economic interpretation

Validate candidates on held-out assets, periods, and market groups. Check duration, volatility, drawdown, and cross-asset outcomes. Reject rules that do not transfer.

### E6. Calibrated Pattern Bank

Fit accepted primitive parameters and composition transitions from development data. Generate paths with fixed-background toggles, hidden-state logs, and exact composition manifests.

### E7. Financial XAI-Units

Pair each composition with a fixed transparent model and a declared attribution game. Evaluate time-player, interval-player, factor-player, and mechanism-level oracles.

### E8. Error decomposition and robustness

Separate attribution approximation error from representation and boundary error. Repeat across seeds, parameter ranges, horizons, assets, and at least one second model family.

### E9. Release gate

Publish data locks, code, manifests, negative results, confidence intervals, and an explicit claim boundary. Transformer pretraining is deferred until E0–E8 are complete.

## Current stopping rules

- A detector with low known-world specificity cannot enter the accepted alphabet.
- A sequence significant only under iid label permutation cannot enter the grammar.
- A grammar rule unstable across time or asset groups is context-conditioned at most.
- A generator that matches marginal stylized facts but fails conditional event statistics is rejected.
- An XAI result without a frozen intervention game is not comparable across methods.
