# Part 3 Financial Pattern Bank

The Pattern Bank is the first generative layer of the project. It produces one observed return vector and retains the hidden component values and state variables that created it. The model-facing input remains the aggregated return vector.

## Controlled counterfactual

For a fixed background seed (b), an active mechanism set (M), and a toggle (q), the bank produces

\[
r^{\mathrm{on}}(b,M\cup\{q\})
\quad\text{and}\quad
r^{\mathrm{off}}(b,M).
\]

The random streams for Gaussian noise, state innovations, jump magnitudes, jump timing, and regime switches are sampled once from (b) and reused by both paths. This isolates the requested intervention. It does not make the mechanisms statistically independent, because the design deliberately allows compositions.

## Mechanism layer

The current bank implements

- `DRIFT` as a constant return contribution,
- `MEAN_REVERSION` as a persistent latent AR(1) deviation with a signed return contribution,
- `VOLATILITY_CLUSTER` as a log-volatility state driven by persistent innovations,
- `SHOCK` as sparse heavy-tailed jumps,
- `SEASONALITY` as a periodic return component,
- `REGIME_SWITCH` as a persistent two-state contribution.
- `LEVERAGE` as a conditional-volatility response to negative innovations.

The volatility state supports competing hypotheses `log_ar`, `garch`, `harch`, and `long_memory`. The GARCH-like state and jump degrees-of-freedom calibration currently give the strongest diagnostics, while HARCH and finite power-law controls remain rejected alternatives for the tested panel.

The values are dimensionless defaults for controlled tests. They are not calibrated market parameters and should not be described as realistic until Part 7 fits them on a declared development split.

## State log

Every generated world stores

- `CONDITIONAL_SIGMA`,
- `MEAN_REVERSION_STATE`,
- `SHOCK_EVENT`,
- `REGIME_STATE`,
- component arrays,
- active mechanism names,
- parameter values,
- path and background seeds.

This state log is the oracle for later model and attribution tests. It must not be passed to the model under evaluation unless a unit explicitly tests mechanism-channel explanations.

## Required validation before market claims

The bank must be checked for component reconstruction, toggle isolation, distributional diagnostics, diversity, conditional fidelity, and sensitivity to parameter ranges. A successful reconstruction test proves software consistency. It does not prove that a generated mechanism exists in real markets.
