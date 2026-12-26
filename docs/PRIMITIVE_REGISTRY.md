# Part 2 primitive registry

Part 2 turns the research protocol into a machine-readable candidate alphabet. The registry is deliberately conservative. `candidate` means that a useful observation and detector family exist. `provisional` means that the local 44-ETF audit found comparatively stronger detector consistency. Neither status asserts a universal financial mechanism.

## Passport fields

Each `PrimitiveSpec` records

- the symbol and version,
- current evidence status,
- observation units,
- generator family,
- detector family,
- parameters that must be calibrated without leakage,
- acceptance gates,
- an economic claim written at the right level,
- a falsification statement.

Each detected interval stores start and end indices, score, confidence, detector identity, uncertainty, and detector metadata. Soft intensities are retained alongside hard intervals so that detector disagreement is not hidden by a binary label.

## Candidate entries

| Symbol | Current status | Observation | Generator family | Detector family |
|---|---|---|---|---|
| `SHOCK` | provisional | isolated unusually large return | jump | rolling robust magnitude |
| `DRAWDOWN_DEPTH` | provisional | below rolling peak by a depth threshold | path state | rolling peak depth |
| `TREND_UP` / `TREND_DOWN` | candidate | persistent signed local drift | drift | rolling mean t-statistic |
| `VOLATILITY_CLUSTER` | candidate | elevated local dispersion relative to past baseline | stochastic scale | relative log volatility |
| `MEAN_REVERSION` | candidate | deviation followed by return toward a reference | autoregressive state | reversion shape |
| `MARKET_FACTOR` | candidate | common variation explained by a declared factor | factor model | rolling regression |

## Detector discipline

Thresholds are fit by `fit_quantile_threshold` on a development prefix and then passed into the detector. The detector functions never fit a threshold on the full path implicitly. Known-world sensitivity and specificity are separate tests. A detector agreement score is evidence about reproducibility of an operational definition, not evidence of an external cause.

The initial implementation uses transparent rolling statistics and a finite interval contract. It intentionally avoids pandas and external data access so the numerical semantics are testable in isolation. Later parts may add calendar-indexed event tables and richer detectors while preserving this contract.
