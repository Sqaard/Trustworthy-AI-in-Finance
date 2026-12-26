import numpy as np
import pytest

from financial_xai.grammar import SignalKind, const, op, ref


def _context():
    return {
        "drift": np.ones(8),
        "shock": np.arange(8, dtype=float),
        "mask": np.array([0, 1, 0, 1, 1, 0, 0, 1], dtype=float),
        "regime": np.array([-1, -1, 1, 1, 1, -1, 1, -1], dtype=float),
    }


def test_add_and_scale_have_typed_evaluation():
    expression = op("ADD", ref("drift", SignalKind.RETURN, "log-return"), op("SCALE", ref("shock", SignalKind.RETURN, "log-return"), const(0.5)))
    assert expression.validate() == ()
    np.testing.assert_allclose(expression.evaluate(_context()), 1 + 0.5 * np.arange(8))


def test_gate_and_trigger_are_explicitly_typed():
    gated = op("GATE", ref("shock", SignalKind.RETURN, "log-return"), ref("mask", SignalKind.MASK, "dimensionless"))
    assert gated.validate() == ()
    np.testing.assert_allclose(gated.evaluate(_context()), np.arange(8) * _context()["mask"])
    triggered = op("TRIGGER", ref("shock", SignalKind.RETURN, "log-return"), ref("regime", SignalKind.STATE, "dimensionless"), threshold=0.0)
    np.testing.assert_allclose(triggered.evaluate(_context()), np.arange(8) * (_context()["regime"] > 0))


def test_lag_and_then_keep_signal_type():
    shock = ref("shock", SignalKind.RETURN, "log-return")
    lagged = op("LAG", shock, lag=2)
    assert lagged.infer_type().kind == SignalKind.RETURN
    np.testing.assert_allclose(lagged.evaluate(_context()), [0, 0, 0, 1, 2, 3, 4, 5])
    then = op("THEN", shock, shock, delay=2)
    np.testing.assert_allclose(then.evaluate(_context()), np.arange(8) + np.array([0, 0, 0, 1, 2, 3, 4, 5]))


def test_switch_requires_matching_types_and_declared_selector():
    expr = op("SWITCH", const(2), const(-1), selector="regime", threshold=0)
    # constants are scalar and therefore type-compatible
    np.testing.assert_allclose(expr.evaluate(_context()), np.array([-1, -1, 2, 2, 2, -1, 2, -1]))
    invalid = op("ADD", ref("shock", SignalKind.RETURN, "log-return"), ref("mask", SignalKind.MASK, "dimensionless"))
    assert invalid.validate()


def test_factor_requires_factor_and_scalar():
    factor = ref("shock", SignalKind.FACTOR, "factor")
    expression = op("FACTOR", factor, const(2.0))
    assert expression.infer_type().units == "log-return"
    np.testing.assert_allclose(expression.evaluate(_context()), 2 * np.arange(8))


def test_unknown_operator_is_rejected():
    with pytest.raises(TypeError):
        op("UNKNOWN", const(1)).infer_type()
