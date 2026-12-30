# Trustworthy AI in Finance

**Multi-Level Financial XAI-Units** tests how accurately attribution methods explain financial models. The central question is how the answer changes when we explain a risk feature, a time scale or a source of a composite return path.

[Latest experiment](reports/profile_attribution/) · [Research protocol](docs/EXPERIMENT_PROTOCOL_V1.md) · [Corrected results](reports/AUDIT_CORRECTIONS_2026-12-27.md) · [Citation](CITATION.cff)

## Which method best explains each financial profile?

We tested seven methods on 166 synthetic mixtures of three ETF-derived sources. Integrated Gradients had the lowest observed relative error for five profiles. For the high-dispersion profile P2, Shapley Value Sampling had the lowest error for both model types.

| Lowest observed error (%) | P0 | P1 | P2 | P3 | P4 | P5 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed risk rule | 14.43 | 7.20 | 30.14 | 9.47 | 14.21 | 12.08 |
| Trained networks | 14.42 | 7.21 | 30.13 | 9.59 | 14.43 | 12.16 |

These are descriptive minima for a particular intervention and model family. [See all 84 estimates and conditional 95% intervals](reports/profile_attribution/scores.csv).

## Run the examples

Python 3.10 or newer and NumPy are sufficient for both commands below. Run them from the repository root.

~~~bash
python -m pip install numpy
python scripts/profile_errors.py
python scripts/check_vd_alignment.py
~~~

The first script prints both tables from published scores. The second independently computes an attribution example in which shifting event boundaries reverses the ranking of two methods. Neither command downloads market data.

For development, install the package and run the tests.

~~~bash
python -m pip install -e ".[dev]"
python -m pytest -q
~~~

## Navigate the research

| Question | Code | Evidence |
|---|---|---|
| How do we represent returns? | [Representation](src/financial_xai/representation.py) | [Mathematical representations](reports/STAGE_1_MATHEMATICAL_REPRESENTATION.md) |
| Which events can we detect? | [Detectors](src/financial_xai/detectors.py) | [Discovery](reports/STAGE_2_PRIMITIVE_DISCOVERY.md) |
| How are controlled paths generated? | [Pattern bank](src/financial_xai/pattern_bank.py) | [Generator checks](reports/STAGE_3_PATTERN_BANK.md) |
| How can events interact? | [Grammar](src/financial_xai/grammar.py) | [Composition tests](reports/STAGE_4_COMPOSITION_GRAMMAR.md) |
| How do we define a correct explanation? | [Oracles](src/financial_xai/oracles.py) | [XAI units](reports/STAGE_5_FINANCIAL_XAI_UNITS.md) |
| How robust are the findings? | [Evaluation](src/financial_xai/evaluation.py) | [Experimental evaluation](reports/STAGE_6_EXPERIMENTAL_EVALUATION.md) |

## Interpreting the evidence

A generator records which sources appear in a path. To measure how a model uses them, we intervene on each source and recompute the model output. The resulting reference depends on the chosen baseline and player definition. Empirical profiles are candidate patterns. Their economic causes remain open.

Read the [audit corrections](reports/AUDIT_CORRECTIONS_2026-12-27.md) before using the [initial empirical report](reports/MAIN_EXPERIMENT_REPORT_2026-12-26.md). The corrections supersede preliminary shock agreement, negative controls and low-resolution composition tests. The [literature map](docs/LITERATURE_MAP.md) provides context.

Code is available under the [MIT license](LICENSE). Third-party data and publications retain their original terms. Raw market data and trained weights are excluded.
