import numpy as np

from financial_xai.grammar import SignalKind, const, op, ref
from financial_xai.grammar_validation import assess_composition


def test_composition_assessment_requires_all_gates():
    expression = op("SCALE", ref("x", SignalKind.RETURN, "log-return"), const(2.0))
    assessment = assess_composition(
        expression,
        economic_claim="amplitude scaling",
        observed_stats={"std": 1.0},
        reference_stats={"std": 1.05},
        tolerance=0.10,
        counterfactual_outputs=(np.array([0.0, 1.0]), np.array([0.0, 0.0])),
    )
    assert assessment.accepted


def test_composition_assessment_rejects_missing_economic_claim_and_toggle():
    expression = op("ADD", ref("x", SignalKind.RETURN, "log-return"), ref("m", SignalKind.MASK, "dimensionless"))
    assessment = assess_composition(expression, observed_stats={"std": 1.0}, reference_stats={"std": 1.0}, counterfactual_outputs=(np.zeros(2), np.zeros(2)))
    assert not assessment.accepted
    assert not assessment.mathematical_valid
    assert not assessment.identifiable
