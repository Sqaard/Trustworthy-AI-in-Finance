# Trustworthy AI in Finance

An auditable research repository for **Financial XAI-Units**. The project builds a controlled bank of financially interpretable time-series primitives, composes them with a typed grammar, and evaluates whether feature-attribution methods recover the known structure of a fixed financial model.

The repository is developed in 13 frozen parts. Each part has a separate commit and a reproducibility record. The first part establishes the research protocol, mathematical representation layer, and audit of the pre-existing experiments.

## Research question

Can empirically validated and economically interpretable financial primitives, together with their admissible compositions, provide reliable unit tests for explanations of financial time-series models?

The benchmark keeps four objects separate:

1. **Representation** of an observed return path.
2. **Primitive** as a parameterised, testable generator mechanism.
3. **Composition** of mechanisms under explicit operators.
4. **Explanation** of a fixed model under a stated intervention game.

## Current status

| Part | Scope | Status |
|---|---|---|
| 1 | Protocol, literature map, audit, representation API | **Complete** |
| 2 | Primitive registry and detector contracts | Planned |
| 3 | Controlled Financial Pattern Bank | Planned |
| 4 | Typed composition grammar | Planned |
| 5 | Exact model oracles and XAI-Units | Planned |
| 6 | Attribution adapters | Planned |
| 7 | 44-ETF calibration and event uncertainty | Planned |
| 8 | Synthetic validation and negative controls | Planned |
| 9 | Full benchmark experiments | Planned |
| 10 | Error decomposition and sensitivity | Planned |
| 11 | Statistical analysis and robustness | Planned |
| 12 | Reproducible reports and figures | Planned |
| 13 | Release package and paper artifacts | **Complete** |

The first main empirical pass is documented in [`reports/MAIN_EXPERIMENT_REPORT_2026-12-26.md`](reports/MAIN_EXPERIMENT_REPORT_2026-12-26.md). The frozen protocol is [`docs/EXPERIMENT_PROTOCOL_V1.md`](docs/EXPERIMENT_PROTOCOL_V1.md). It covers the data contract, multi-view detector screen, dependence-aware composition nulls, stability, exploratory GARCH calibration, factor control, calibrated XAI units, and boundary-error decomposition.

The corrected audit and reruns are documented in [`reports/AUDIT_CORRECTIONS_2026-12-27.md`](reports/AUDIT_CORRECTIONS_2026-12-27.md). Corrected reports supersede the original preliminary Shock agreement, negative-control, and low-resolution composition-null results.

## Quick start

Requires Python 3.10 or later.

```powershell
python -m pip install -e .
python -m pytest -q
python -m financial_xai.represent --seed 7 --length 256 --levels 5
```

The first command installs only the lightweight foundation. Heavy experiments remain separate and can be submitted to `tsinghua-quant` when that host is available.

## Repository layout

```text
docs/                 research protocol, literature map, audit and roadmap
src/financial_xai/    representation layer introduced in Part 1
tests/                deterministic contract tests
legacy/               provenance pointers to earlier local projects
```

## Scope and claims

The current repository does not claim that every detected pattern is an economic mechanism. An event enters the validated alphabet only after detector agreement, known-world specificity checks, temporal stability, an appropriate surrogate null, and an explicit economic interpretation. The 44-ETF results available in the working directory remain exploratory and are documented as such.

## Data and provenance

No private price data are committed. Existing local experiments are referenced by their original paths in `legacy/EXISTING_WORK_AUDIT.md`. Future public data snapshots will be stored with source URLs, access dates, hashes, adjustment policy, and a license record.

## License

The repository code is released under the MIT License. Third-party papers and datasets remain under their original terms.
