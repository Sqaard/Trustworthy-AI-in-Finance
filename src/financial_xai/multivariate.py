"""Multivariate Pattern Bank with explicit common-factor parentage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .pattern_bank import GeneratedWorld, PatternBank


@dataclass(frozen=True)
class GeneratedPanel:
    returns: np.ndarray
    factor: np.ndarray
    betas: np.ndarray
    residual_worlds: tuple[GeneratedWorld, ...]
    factor_world: GeneratedWorld
    seed: int

    def __post_init__(self) -> None:
        values = np.asarray(self.returns, dtype=float)
        factor = np.asarray(self.factor, dtype=float)
        betas = np.asarray(self.betas, dtype=float)
        if values.ndim != 2 or factor.ndim != 1 or betas.ndim != 1 or values.shape != (betas.size, factor.size):
            raise ValueError("panel dimensions are inconsistent")
        if not np.all(np.isfinite(values)):
            raise ValueError("panel contains non-finite values")
        object.__setattr__(self, "returns", values.copy())
        object.__setattr__(self, "factor", factor.copy())
        object.__setattr__(self, "betas", betas.copy())

    def metadata(self) -> dict[str, Any]:
        return {
            "n_assets": int(self.returns.shape[0]),
            "length": int(self.returns.shape[1]),
            "seed": int(self.seed),
            "betas": self.betas.tolist(),
            "factor_active": list(self.factor_world.active),
            "residual_active": [list(world.active) for world in self.residual_worlds],
        }


class FactorPatternBank:
    """Generate a factor path and residual paths with recorded parentage."""

    def __init__(self, bank: PatternBank | None = None) -> None:
        self.bank = bank or PatternBank()

    def generate(self, betas: Any, *, seed: int, length: int = 512, factor_active: tuple[str, ...] = ("DRIFT", "VOLATILITY_CLUSTER", "SHOCK", "LEVERAGE"), residual_active: tuple[str, ...] = ("VOLATILITY_CLUSTER", "LEVERAGE")) -> GeneratedPanel:
        coefficients = np.asarray(betas, dtype=float)
        if coefficients.ndim != 1 or coefficients.size < 2 or not np.all(np.isfinite(coefficients)):
            raise ValueError("betas must be a finite vector with at least two assets")
        factor = self.bank.generate(factor_active, seed=seed, length=length, path_id="factor")
        worlds = tuple(self.bank.generate(residual_active, seed=seed + 1000 + i, length=length, path_id=f"residual-{i}") for i in range(coefficients.size))
        residuals = np.stack([world.returns for world in worlds])
        panel = coefficients[:, None] * factor.returns[None, :] + residuals
        return GeneratedPanel(panel, factor.returns, coefficients, worlds, factor, seed)
