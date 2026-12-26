# Part 1 research protocol

## Research question

Can empirically validated and economically interpretable financial primitives and their admissible compositions improve the reliability of unit tests for feature-attribution methods applied to financial time-series models?

## Objects kept separate

### Representation

A deterministic map from an observed price or return path to numerical summaries. Examples include log returns, Haar/MODWT-style multiscale coefficients, scattering coefficients, stylized facts, a learned dictionary reconstruction, and matrix-profile distances. A representation is not an economic cause.

### Primitive

A parameterised mechanism with a generator, hidden state, observation map, detector, uncertainty, and a falsification rule. A primitive is accepted only when it survives known-world tests and market validation gates.

### Composition

A typed expression that combines mechanisms through an operator with declared units, timing, parent nodes, and intervention semantics. Mathematical validity does not imply financial validity.

### Explanation

An attribution produced for a fixed model, output, baseline, replacement distribution, player partition, and horizon. Changing the intervention game changes the question being answered.

## Core mathematical representation

For an adjusted positive price (P_t), define

\[
p_t = \log P_t, \qquad r_t = p_t-p_{t-1}, \qquad
P_t=P_0\exp\left(\sum_{u\le t}r_u\right).
\]

For a finite Haar multiresolution analysis,

\[
r = \sum_{j=1}^{J}D_j + S_J,
\]

where (D_j) are detail coefficients and (S_J) is the coarsest approximation after an explicitly recorded boundary rule. The detail index is a scale label. It is not a shock label.

For a factor-residual decomposition,

\[
r_{i,t}=\alpha_i+\beta_i m_{-i,t}+u_{i,t}.
\]

The residual may still contain omitted common factors. The decomposition is a model-based representation and requires a fitting window and an information-availability policy.

For stylized-fact diagnostics, record tail shape, return autocorrelation, absolute-return autocorrelation, volatility asymmetry, and aggregation behaviour. These diagnostics validate distributions and dependence. They do not identify a unique generator.

## Primitive acceptance gates

1. **Occurrence** — the candidate appears often enough for estimation.
2. **Detector agreement** — mathematically different detectors identify compatible intervals or calibrated soft states.
3. **Known-world sensitivity and specificity** — oracle events are detected while false positives are quantified.
4. **Temporal stability** — the result survives a preregistered time split and held-out assets or market groups.
5. **Null control** — sequence or co-occurrence claims use a surrogate preserving the relevant dependence.
6. **Economic interpretation** — claims distinguish an observed pattern, a model component, and an external cause.
7. **Generative validity** — toggling the mechanism changes the intended structure while holding the background seed fixed.

Failure at any gate leaves the entry in the candidate registry. It does not become an alphabet symbol.

## XAI unit contract

Every unit stores the generated path, mechanism log, model parameters, output, player definition, baseline or replacement law, and reference attribution. Results are reported separately for

- observed time points or intervals,
- input channels or factors,
- hidden mechanism nodes.

The decomposition used in Part 10 is the exact identity

\[
A(v_1)-\phi^*(v_0)=
\underbrace{A(v_1)-\phi^*(v_1)}_{\text{attribution error}}+
\underbrace{\phi^*(v_1)-\phi^*(v_0)}_{\text{representation error}}.
\]

The two terms must be evaluated under a common attribution game before they are compared.

## Reproducibility rules

- Every random stream has an explicit seed and a manifest hash.
- Synthetic counterfactuals reuse the same background noise where a toggle test requires it.
- Detector thresholds are fitted only on the development split.
- Historical availability, price adjustment, time zone, and missing-value policies are recorded.
- Exploratory results are labelled as exploratory and cannot silently become acceptance criteria.
