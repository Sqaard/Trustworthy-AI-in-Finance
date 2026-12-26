"""Typed Financial Composition Grammar.

The grammar validates an expression before evaluating it on a Pattern Bank
state log. Operators carry a small type system so that, for example, a return
signal cannot be added to a binary mask without an explicit conversion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import numpy as np


class SignalKind(str, Enum):
    RETURN = "return"
    STATE = "state"
    MASK = "mask"
    FACTOR = "factor"
    SCALAR = "scalar"


@dataclass(frozen=True)
class SignalType:
    kind: SignalKind
    units: str


@dataclass(frozen=True)
class Node:
    """A typed grammar node."""

    operator: str
    args: tuple["Node", ...] = ()
    name: str | None = None
    signal_type: SignalType | None = None
    value: float | int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def infer_type(self) -> SignalType:
        op = self.operator.upper()
        if op == "REF":
            if self.signal_type is None or not self.name:
                raise TypeError("REF requires name and signal_type")
            return self.signal_type
        if op == "CONST":
            return SignalType(SignalKind.SCALAR, "dimensionless")
        if op in {"SCALE", "FACTOR"}:
            if len(self.args) != 2:
                raise TypeError(f"{op} requires two arguments")
            left, right = self.args[0].infer_type(), self.args[1].infer_type()
            if op == "FACTOR":
                if left.kind != SignalKind.FACTOR or right.kind != SignalKind.SCALAR:
                    raise TypeError("FACTOR requires FACTOR and SCALAR")
                return SignalType(SignalKind.RETURN, "log-return")
            if left.kind != SignalKind.SCALAR and right.kind == SignalKind.SCALAR:
                return left
            if left.kind == SignalKind.SCALAR and right.kind != SignalKind.SCALAR:
                return right
            raise TypeError("SCALE requires one scalar and one signal")
        if op in {"ADD", "THEN", "SWITCH"}:
            if len(self.args) != 2:
                raise TypeError(f"{op} requires two arguments")
            left, right = self.args[0].infer_type(), self.args[1].infer_type()
            if left != right:
                raise TypeError(f"{op} requires matching types, got {left} and {right}")
            return left
        if op in {"GATE", "TRIGGER"}:
            if len(self.args) != 2:
                raise TypeError(f"{op} requires signal and mask/state")
            signal, control = self.args[0].infer_type(), self.args[1].infer_type()
            if signal.kind not in {SignalKind.RETURN, SignalKind.FACTOR}:
                raise TypeError(f"{op} signal must be RETURN or FACTOR")
            if control.kind not in {SignalKind.MASK, SignalKind.STATE}:
                raise TypeError(f"{op} control must be MASK or STATE")
            return signal
        if op == "LAG":
            if len(self.args) != 1 or "lag" not in self.metadata:
                raise TypeError("LAG requires one signal and integer metadata lag")
            if int(self.metadata["lag"]) != self.metadata["lag"] or int(self.metadata["lag"]) < 0:
                raise TypeError("lag must be a non-negative integer")
            return self.args[0].infer_type()
        if op == "OBSERVE":
            if len(self.args) != 1:
                raise TypeError("OBSERVE requires one state or mask")
            source = self.args[0].infer_type()
            if source.kind not in {SignalKind.STATE, SignalKind.MASK}:
                raise TypeError("OBSERVE requires STATE or MASK")
            return source
        raise TypeError(f"unknown operator: {self.operator}")

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        try:
            self.infer_type()
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
        for arg in self.args:
            errors.extend(arg.validate())
        return tuple(errors)

    def evaluate(self, context: Mapping[str, np.ndarray | float | int]) -> np.ndarray | float:
        inferred = self.infer_type()
        op = self.operator.upper()
        if op == "CONST":
            if self.value is None:
                raise ValueError("CONST requires value")
            return float(self.value)
        if op == "REF":
            if self.name not in context:
                raise KeyError(f"missing context signal: {self.name}")
            return np.asarray(context[self.name], dtype=float).copy()
        if op == "OBSERVE":
            return self.args[0].evaluate(context)
        if op == "ADD":
            return np.asarray(self.args[0].evaluate(context)) + np.asarray(self.args[1].evaluate(context))
        if op == "SCALE":
            left, right = self.args[0].evaluate(context), self.args[1].evaluate(context)
            if np.isscalar(left):
                return float(left) * np.asarray(right)
            if np.isscalar(right):
                return np.asarray(left) * float(right)
            raise TypeError("SCALE requires one scalar at evaluation")
        if op == "FACTOR":
            factor = np.asarray(self.args[0].evaluate(context))
            beta = float(self.args[1].evaluate(context))
            return beta * factor
        if op == "GATE":
            signal = np.asarray(self.args[0].evaluate(context))
            control = np.asarray(self.args[1].evaluate(context))
            return signal * (control > 0).astype(float)
        if op == "TRIGGER":
            signal = np.asarray(self.args[0].evaluate(context))
            control = np.asarray(self.args[1].evaluate(context))
            threshold = float(self.metadata.get("threshold", 0.0))
            return signal * (control > threshold).astype(float)
        if op == "LAG":
            signal = np.asarray(self.args[0].evaluate(context))
            lag = int(self.metadata["lag"])
            out = np.zeros_like(signal)
            if lag == 0:
                return signal
            out[lag:] = signal[:-lag]
            return out
        if op == "THEN":
            left = np.asarray(self.args[0].evaluate(context))
            right = np.asarray(self.args[1].evaluate(context))
            delay = int(self.metadata.get("delay", 0))
            out = left.copy()
            if delay >= out.size:
                return out
            out[delay:] += right[:-delay] if delay else right
            return out
        if op == "SWITCH":
            left = np.asarray(self.args[0].evaluate(context))
            right = np.asarray(self.args[1].evaluate(context))
            selector_name = self.metadata.get("selector")
            if selector_name is None:
                raise ValueError("SWITCH requires selector metadata")
            selector = np.asarray(context[selector_name], dtype=float)
            return np.where(selector > float(self.metadata.get("threshold", 0.0)), left, right)
        raise TypeError(f"unknown operator: {self.operator}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "name": self.name,
            "signal_type": None if self.signal_type is None else {"kind": self.signal_type.kind.value, "units": self.signal_type.units},
            "value": self.value,
            "metadata": dict(self.metadata),
            "args": [arg.to_dict() for arg in self.args],
        }


def ref(name: str, kind: SignalKind, units: str) -> Node:
    return Node("REF", name=name, signal_type=SignalType(kind, units))


def const(value: float | int) -> Node:
    return Node("CONST", value=value)


def op(operator: str, *args: Node, **metadata: Any) -> Node:
    return Node(operator.upper(), tuple(args), metadata=metadata)
