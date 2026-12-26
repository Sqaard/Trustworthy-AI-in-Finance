"""Controlled financial Pattern Bank with reproducible counterfactuals.

The bank generates one observed return series while retaining hidden states and
component contributions for evaluation. A background stream is created once
per seed. Turning a mechanism on or off reuses that stream, so differences
between paired paths are attributable to the requested intervention rather than
to a newly sampled noise realization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np


MECHANISMS = (
    "DRIFT",
    "MEAN_REVERSION",
    "VOLATILITY_CLUSTER",
    "SHOCK",
    "SEASONALITY",
    "REGIME_SWITCH",
)


@dataclass(frozen=True)
class PatternParameters:
    drift: float = 0.00025
    mean_reversion_rho: float = 0.93
    mean_reversion_scale: float = 0.45
    mean_reversion_innovation: float = 0.003
    base_sigma: float = 0.01
    volatility_phi: float = 0.97
    volatility_noise: float = 0.12
    shock_probability: float = 0.012
    shock_scale: float = 0.06
    shock_df: float = 4.0
    seasonality_amplitude: float = 0.0025
    seasonality_period: float = 21.0
    seasonality_phase: float = 0.0
    regime_persistence: float = 0.985
    regime_amplitude: float = 0.0015

    def validate(self) -> None:
        if self.base_sigma <= 0 or self.shock_df <= 2 or self.seasonality_period <= 1:
            raise ValueError("scale, degrees of freedom, and period are invalid")
        if not 0 <= self.shock_probability <= 1:
            raise ValueError("shock_probability must be in [0, 1]")
        if not 0 <= self.mean_reversion_rho < 1 or not 0 <= self.volatility_phi < 1 or not 0 <= self.regime_persistence < 1:
            raise ValueError("persistence parameters must be in [0, 1)")


@dataclass(frozen=True)
class BackgroundStreams:
    """Random streams shared by paired mechanism interventions."""

    gaussian: np.ndarray
    mean_reversion_noise: np.ndarray
    volatility_noise: np.ndarray
    shock_uniform: np.ndarray
    shock_t: np.ndarray
    regime_uniform: np.ndarray

    @classmethod
    def sample(cls, length: int, seed: int, *, shock_df: float) -> "BackgroundStreams":
        if length < 16:
            raise ValueError("length must be at least 16")
        rng = np.random.default_rng(seed)
        return cls(
            gaussian=rng.standard_normal(length),
            mean_reversion_noise=rng.standard_normal(length),
            volatility_noise=rng.standard_normal(length),
            shock_uniform=rng.random(length),
            shock_t=rng.standard_t(shock_df, size=length),
            regime_uniform=rng.random(length),
        )


@dataclass(frozen=True)
class GeneratedWorld:
    returns: np.ndarray
    components: Mapping[str, np.ndarray]
    states: Mapping[str, np.ndarray]
    active: tuple[str, ...]
    parameters: PatternParameters
    seed: int
    path_id: str
    background_seed: int

    def __post_init__(self) -> None:
        returns = np.asarray(self.returns, dtype=float)
        if returns.ndim != 1 or not np.all(np.isfinite(returns)):
            raise ValueError("returns must be a finite vector")
        if not self.active:
            raise ValueError("at least one mechanism must be active")
        for name, values in self.components.items():
            arr = np.asarray(values, dtype=float)
            if arr.shape != returns.shape or not np.all(np.isfinite(arr)):
                raise ValueError(f"component has invalid shape or values: {name}")
        for name, values in self.states.items():
            arr = np.asarray(values, dtype=float)
            if arr.shape != returns.shape or not np.all(np.isfinite(arr)):
                raise ValueError(f"state has invalid shape or values: {name}")
        total = np.sum(np.stack(list(self.components.values())), axis=0)
        if not np.allclose(total, returns, atol=1e-12):
            raise ValueError("returns do not equal the sum of component contributions")
        object.__setattr__(self, "returns", returns.copy())

    def metadata(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "seed": int(self.seed),
            "background_seed": int(self.background_seed),
            "length": int(self.returns.size),
            "active": list(self.active),
            "parameters": asdict(self.parameters),
            "component_names": list(self.components),
            "component_std": {k: float(np.std(v)) for k, v in self.components.items()},
            "state_names": list(self.states),
        }


class PatternBank:
    """Generate controlled financial worlds and paired mechanism toggles."""

    def __init__(self, parameters: PatternParameters | None = None) -> None:
        self.parameters = parameters or PatternParameters()
        self.parameters.validate()

    @staticmethod
    def _validate_active(active: Iterable[str]) -> tuple[str, ...]:
        unique = tuple(dict.fromkeys(str(x).upper() for x in active))
        unknown = set(unique).difference(MECHANISMS)
        if unknown:
            raise ValueError(f"unknown mechanisms: {sorted(unknown)}")
        if not unique:
            raise ValueError("at least one mechanism is required")
        return unique

    def generate(self, active: Iterable[str], *, seed: int, length: int = 512, path_id: str | None = None, background_seed: int | None = None) -> GeneratedWorld:
        names = self._validate_active(active)
        if length < 16:
            raise ValueError("length must be at least 16")
        p = self.parameters
        bg_seed = int(seed if background_seed is None else background_seed)
        stream = BackgroundStreams.sample(length, bg_seed, shock_df=p.shock_df)
        t = np.arange(length, dtype=float)
        components: dict[str, np.ndarray] = {}
        states: dict[str, np.ndarray] = {}

        components["DRIFT"] = np.full(length, p.drift if "DRIFT" in names else 0.0)

        mr_state = np.zeros(length)
        if "MEAN_REVERSION" in names:
            innovation = p.mean_reversion_innovation * stream.mean_reversion_noise
            for i in range(1, length):
                mr_state[i] = p.mean_reversion_rho * mr_state[i - 1] + innovation[i]
            components["MEAN_REVERSION"] = -p.mean_reversion_scale * mr_state
        else:
            components["MEAN_REVERSION"] = np.zeros(length)
        states["MEAN_REVERSION_STATE"] = mr_state

        log_sigma = np.full(length, np.log(p.base_sigma))
        if "VOLATILITY_CLUSTER" in names:
            for i in range(1, length):
                log_sigma[i] = (1.0 - p.volatility_phi) * np.log(p.base_sigma) + p.volatility_phi * log_sigma[i - 1] + p.volatility_noise * stream.volatility_noise[i]
        sigma = np.exp(log_sigma)
        components["VOLATILITY_CLUSTER"] = sigma * stream.gaussian if "VOLATILITY_CLUSTER" in names else p.base_sigma * stream.gaussian
        states["CONDITIONAL_SIGMA"] = sigma

        shock = np.zeros(length)
        if "SHOCK" in names:
            mask = stream.shock_uniform < p.shock_probability
            shock[mask] = p.shock_scale * stream.shock_t[mask]
        components["SHOCK"] = shock
        states["SHOCK_EVENT"] = (shock != 0).astype(float)

        components["SEASONALITY"] = p.seasonality_amplitude * np.sin(2 * np.pi * t / p.seasonality_period + p.seasonality_phase) if "SEASONALITY" in names else np.zeros(length)

        regime_state = np.ones(length)
        if "REGIME_SWITCH" in names:
            for i in range(1, length):
                regime_state[i] = -regime_state[i - 1] if stream.regime_uniform[i] > p.regime_persistence else regime_state[i - 1]
        components["REGIME_SWITCH"] = p.regime_amplitude * regime_state if "REGIME_SWITCH" in names else np.zeros(length)
        states["REGIME_STATE"] = regime_state

        returns = np.sum(np.stack(list(components.values())), axis=0)
        return GeneratedWorld(returns, components, states, names, p, int(seed), path_id or f"world-{seed}", bg_seed)

    def counterfactual_pair(self, active: Iterable[str], *, toggle: str, seed: int, length: int = 512, path_id: str = "pair") -> tuple[GeneratedWorld, GeneratedWorld]:
        names = self._validate_active(active)
        toggle = str(toggle).upper()
        if toggle not in MECHANISMS:
            raise ValueError(f"unknown toggle mechanism: {toggle}")
        on = tuple(dict.fromkeys((*names, toggle)))
        off = tuple(x for x in names if x != toggle) or ("DRIFT",)
        left = self.generate(on, seed=seed, length=length, path_id=f"{path_id}-on", background_seed=seed)
        right = self.generate(off, seed=seed, length=length, path_id=f"{path_id}-off", background_seed=seed)
        return left, right
