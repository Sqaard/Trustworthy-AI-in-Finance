"""Small-sample statistical utilities for paired benchmark comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BootstrapInterval:
    estimate: float
    lower: float
    upper: float
    level: float
    n_resamples: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "level": self.level,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
        }


def paired_bootstrap(values_a: Any, values_b: Any, *, n_resamples: int = 10_000, level: float = 0.95, seed: int = 7) -> BootstrapInterval:
    a, b = np.asarray(values_a, dtype=float), np.asarray(values_b, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or a.size < 2:
        raise ValueError("paired vectors must be equal-length one-dimensional arrays with at least two values")
    if not 0.0 < level < 1.0 or n_resamples < 1:
        raise ValueError("invalid confidence level or resample count")
    differences = a - b
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, differences.size, size=(n_resamples, differences.size))
    samples = np.mean(differences[indices], axis=1)
    alpha = (1.0 - level) / 2.0
    return BootstrapInterval(float(np.mean(differences)), float(np.quantile(samples, alpha)), float(np.quantile(samples, 1.0 - alpha)), level, n_resamples, seed)


def paired_randomization_pvalue(values_a: Any, values_b: Any, *, n_resamples: int = 10_000, seed: int = 7) -> float:
    a, b = np.asarray(values_a, dtype=float), np.asarray(values_b, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or a.size < 2:
        raise ValueError("paired vectors must be equal-length one-dimensional arrays with at least two values")
    rng = np.random.default_rng(seed)
    observed = abs(float(np.mean(a - b)))
    differences = a - b
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, differences.size))
    null = np.abs(np.mean(signs * differences, axis=1))
    return float((1 + np.sum(null >= observed)) / (1 + n_resamples))


def benjamini_hochberg(pvalues: Any, *, q: float = 0.05) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("pvalues must be finite and in [0, 1]")
    if not 0 < q < 1:
        raise ValueError("q must be in (0, 1)")
    order = np.argsort(p)
    thresholds = q * (np.arange(1, p.size + 1) / p.size)
    passed = p[order] <= thresholds
    reject = np.zeros(p.size, dtype=bool)
    if np.any(passed):
        reject[order[: np.where(passed)[0].max() + 1]] = True
    return reject


def paired_summary(values_a: Any, values_b: Any, *, seed: int = 7) -> dict[str, Any]:
    interval = paired_bootstrap(values_a, values_b, seed=seed)
    return {"bootstrap": interval.to_dict(), "randomization_p": paired_randomization_pvalue(values_a, values_b, seed=seed)}
