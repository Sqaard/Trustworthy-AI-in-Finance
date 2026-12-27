# Stage 4 — Financial Composition Grammar

## Results

The typed grammar implements `ADD`, `SCALE`, `GATE`, `LAG`, `THEN`, `TRIGGER`, `SWITCH`, `FACTOR` and `OBSERVE`. Composition gates now check mathematical validity, economic interpretation, statistical realism and counterfactual identifiability.

The development screen mined ordered pairs and triples over 752 events. Under block-preserving and circular-shift nulls, zero sequences survived FDR. The iid sensitivity null produced 14 apparent discoveries.

![Composition null comparison](figures/stage4_composition_nulls.svg)

## Reproducible artifacts

- Code `src/financial_xai/grammar.py`, `grammar_validation.py`, `compositions.py`, `stability.py`
- Reports `reports/E4_COMPOSITION_DISCOVERY.md`, `reports/E4_CIRCULAR_NULL.md`, `reports/E5_STABILITY.md`
- Tests `tests/test_grammar.py`, `tests/test_grammar_validation.py`, `tests/test_compositions.py`, `tests/test_stability.py`

## Limitations

- No accepted financial grammar rule exists yet.
- Duration models and Hawkes/HSMM alternatives are not implemented as primary estimators.
- Economic interpretation remains a declared claim plus falsification rule.
- Sequence mining is limited to pairs and triples with a fixed gap.

## Negative results

The iid null produces false discoveries. Dependence-aware nulls eliminate them. This is a central result, not a failed software run.
