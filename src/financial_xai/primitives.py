"""Primitive registry and event contracts.

The registry is intentionally descriptive. A registered candidate is not
automatically a validated financial mechanism. The ``status`` field and the
acceptance gates make that distinction machine-readable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np


ACCEPTANCE_GATES = (
    "occurrence",
    "detector_agreement",
    "known_world_specificity",
    "temporal_stability",
    "null_control",
    "economic_interpretation",
    "generative_validity",
)


@dataclass(frozen=True)
class PrimitiveSpec:
    """Machine-readable passport for one candidate primitive."""

    name: str
    version: str
    status: str
    units: str
    observation: str
    generator_family: str
    detector_family: str
    parameters: tuple[str, ...] = ()
    acceptance_gates: tuple[str, ...] = ACCEPTANCE_GATES
    falsification: str = ""
    economic_claim: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.version:
            raise ValueError("primitive name and version are required")
        if self.status not in {"candidate", "provisional", "validated", "rejected"}:
            raise ValueError("status must be candidate, provisional, validated, or rejected")
        unknown = set(self.acceptance_gates).difference(ACCEPTANCE_GATES)
        if unknown:
            raise ValueError(f"unknown acceptance gates: {sorted(unknown)}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PrimitiveRegistry:
    """Unique-name registry with explicit replacement semantics."""

    def __init__(self, specs: Iterable[PrimitiveSpec] = ()) -> None:
        self._specs: dict[str, PrimitiveSpec] = {}
        for spec in specs:
            self.add(spec)

    def add(self, spec: PrimitiveSpec, *, replace: bool = False) -> None:
        if spec.name in self._specs and not replace:
            raise ValueError(f"primitive already registered: {spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> PrimitiveSpec:
        try:
            return self._specs[name]
        except KeyError as exc:
            raise KeyError(f"unknown primitive: {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {name: self._specs[name].to_dict() for name in self.names()}


def default_registry() -> PrimitiveRegistry:
    """Return the Part 2 candidate alphabet.

    SHOCK and DRAWDOWN_DEPTH are marked provisional because the previous local
    44-ETF analysis found stronger detector consistency for them. The other
    entries remain candidates until their detector ontology is resolved.
    """

    common = {
        "version": "0.1",
        "units": "log-return per session",
        "acceptance_gates": ACCEPTANCE_GATES,
    }
    return PrimitiveRegistry(
        [
            PrimitiveSpec(name="SHOCK", status="provisional", observation="isolated unusually large return", generator_family="jump", detector_family="robust_magnitude", parameters=("threshold", "df", "scale"), falsification="Fails if known jumps are missed or false positives remain dominant in a pre-event fit.", economic_claim="Observed discontinuity candidate; no external news cause is asserted.", **common),
            PrimitiveSpec(name="DRAWDOWN_DEPTH", status="provisional", observation="price below a rolling high by a specified depth", generator_family="path_state", detector_family="underwater_depth", parameters=("lookback", "depth", "min_duration"), falsification="Fails if the episode is unstable under peak definition, lookback, or held-out assets.", economic_claim="Path-dependent loss from a selected peak; not a claim about investor intent.", **common),
            PrimitiveSpec(name="TREND_UP", status="candidate", observation="persistent positive local drift", generator_family="drift", detector_family="slope_family", parameters=("window", "threshold", "min_duration"), falsification="Fails if slope detectors disagree or the sign does not persist out of sample.", economic_claim="Local directional persistence, without a causal macro interpretation.", **common),
            PrimitiveSpec(name="TREND_DOWN", status="candidate", observation="persistent negative local drift", generator_family="drift", detector_family="slope_family", parameters=("window", "threshold", "min_duration"), falsification="Fails if slope detectors disagree or the sign does not persist out of sample.", economic_claim="Local directional persistence, without a causal macro interpretation.", **common),
            PrimitiveSpec(name="VOLATILITY_CLUSTER", status="candidate", observation="local dispersion elevated relative to a past baseline", generator_family="stochastic_scale", detector_family="relative_log_volatility", parameters=("window", "baseline", "threshold"), falsification="Fails if the label is only a volatility-level artifact or is not stable under baseline changes.", economic_claim="Conditional variability state, not an identified source of uncertainty.", **common),
            PrimitiveSpec(name="MEAN_REVERSION", status="candidate", observation="deviation followed by a return toward a local reference", generator_family="autoregressive_state", detector_family="reversion_shape", parameters=("window", "half_life", "tolerance"), falsification="Fails if reversal is no more frequent than a dependence-preserving surrogate.", economic_claim="A path-shape candidate; no claim that a fundamental value exists.", **common),
            PrimitiveSpec(name="MARKET_FACTOR", status="candidate", observation="common component explained by an external or leave-one-out factor", generator_family="factor_model", detector_family="rolling_regression", parameters=("window", "factor_source"), falsification="Fails if factor coefficients are unstable or residual dependence remains unexplained.", economic_claim="Model-based common exposure, not a causal market shock.", **common),
        ]
    )


@dataclass(frozen=True)
class EventInterval:
    """Closed integer interval returned by a detector."""

    primitive: str
    start: int
    end: int
    score: float
    confidence: float
    uncertainty: float
    detector: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError("event interval must satisfy 0 <= start <= end")
        for value, name in ((self.score, "score"), (self.confidence, "confidence"), (self.uncertainty, "uncertainty")):
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.uncertainty < 0.0:
            raise ValueError("uncertainty must be non-negative")

    @property
    def duration(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class DetectorOutput:
    """Soft detector state and hard intervals for one series."""

    primitive: str
    detector: str
    scores: np.ndarray
    active: np.ndarray
    threshold: float
    intervals: tuple[EventInterval, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        scores = np.asarray(self.scores, dtype=float)
        active = np.asarray(self.active, dtype=bool)
        if scores.ndim != 1 or active.ndim != 1 or scores.shape != active.shape:
            raise ValueError("scores and active must be same-length vectors")
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores contain non-finite values")
        object.__setattr__(self, "scores", scores.copy())
        object.__setattr__(self, "active", active.copy())

    def soft_intensity(self) -> np.ndarray:
        scale = max(abs(float(self.threshold)), 1e-12)
        return np.clip(self.scores / scale, 0.0, 1.0)
