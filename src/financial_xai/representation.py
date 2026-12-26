"""Mathematical representations used by the Financial Pattern Bank.

Part 1 deliberately contains deterministic, dependency-light representations.
They describe an observed series and do not assign an economic cause to any
component. Later parts will add detector and generator contracts on top of this
layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _as_float_vector(values: Any) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("expected a one-dimensional series")
    if x.size < 2:
        raise ValueError("at least two observations are required")
    if not np.all(np.isfinite(x)):
        raise ValueError("series contains non-finite values")
    return x


@dataclass(frozen=True)
class LogReturnSeries:
    """A price path and its log-return representation.

    Prices must be strictly positive. The object keeps the original price
    vector because a return-only representation cannot reconstruct the initial
    level or distinguish price adjustment conventions.
    """

    prices: np.ndarray
    returns: np.ndarray

    @classmethod
    def from_prices(cls, prices: Any) -> "LogReturnSeries":
        p = _as_float_vector(prices)
        if np.any(p <= 0):
            raise ValueError("prices must be strictly positive")
        r = np.diff(np.log(p))
        return cls(prices=p.copy(), returns=r)

    @classmethod
    def from_returns(cls, returns: Any, initial_price: float = 1.0) -> "LogReturnSeries":
        r = _as_float_vector(returns)
        if not np.isfinite(initial_price) or initial_price <= 0:
            raise ValueError("initial_price must be strictly positive")
        p = initial_price * np.exp(np.r_[0.0, np.cumsum(r)])
        return cls(prices=p, returns=r.copy())

    def reconstruct_prices(self) -> np.ndarray:
        return self.prices[0] * np.exp(np.r_[0.0, np.cumsum(self.returns)])


def robust_scale(x: Any, *, consistency: float = 1.482602218505602) -> float:
    """Return a robust scale estimate based on the median absolute deviation."""

    v = _as_float_vector(x)
    median = float(np.median(v))
    mad = float(np.median(np.abs(v - median)))
    scale = consistency * mad
    # A constant sequence has a well-defined zero scale. Callers can decide
    # whether to add a regulariser for a detector threshold.
    return scale


def haar_mra(values: Any, levels: int | None = None) -> tuple[list[np.ndarray], np.ndarray]:
    """Compute an orthonormal Haar multiresolution decomposition.

    The input is padded by reflection to the next multiple of ``2**levels``.
    Details are returned from the finest to the coarsest requested level and
    the final approximation is returned separately. The reconstruction is
    exact on the padded signal up to floating-point precision.

    This is a finite-sample Haar MRA rather than a full MODWT. The distinction
    is explicit so that a later implementation can add a redundant MODWT
    representation without silently changing the meaning of a detail level.
    """

    x = _as_float_vector(values)
    max_levels = int(np.floor(np.log2(x.size)))
    if levels is None:
        levels = max_levels
    if levels < 1 or levels > max_levels:
        raise ValueError(f"levels must be between 1 and {max_levels}")

    block = 2**levels
    padded_size = int(np.ceil(x.size / block) * block)
    if padded_size > x.size:
        pad = padded_size - x.size
        x = np.pad(x, (0, pad), mode="reflect")

    current = x.copy()
    details: list[np.ndarray] = []
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for _ in range(levels):
        even = current[::2]
        odd = current[1::2]
        details.append((even - odd) * inv_sqrt2)
        current = (even + odd) * inv_sqrt2
    return details, current


def reconstruct_haar(details: list[np.ndarray], approximation: np.ndarray) -> np.ndarray:
    """Reconstruct a signal returned by :func:`haar_mra`."""

    current = np.asarray(approximation, dtype=float)
    if current.ndim != 1 or not details:
        raise ValueError("details and approximation must be non-empty vectors")
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for detail in reversed(details):
        d = np.asarray(detail, dtype=float)
        if d.shape != current.shape:
            raise ValueError("detail and approximation shapes are inconsistent")
        even = (current + d) * inv_sqrt2
        odd = (current - d) * inv_sqrt2
        out = np.empty(current.size * 2, dtype=float)
        out[::2] = even
        out[1::2] = odd
        current = out
    return current


def stylized_facts(returns: Any) -> dict[str, float]:
    """Compute transparent diagnostics used for generator validation.

    These are descriptive statistics. They are not evidence that an economic
    mechanism generated the path.
    """

    r = _as_float_vector(returns)
    centered = r - np.mean(r)
    scale = float(np.std(centered, ddof=1))
    if scale == 0:
        skew = 0.0
        excess_kurtosis = 0.0
    else:
        z = centered / scale
        skew = float(np.mean(z**3))
        excess_kurtosis = float(np.mean(z**4) - 3.0)

    def autocorrelation(values: np.ndarray, lag: int) -> float:
        if lag >= values.size:
            return float("nan")
        a, b = values[:-lag], values[lag:]
        a = a - np.mean(a)
        b = b - np.mean(b)
        denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
        return float(np.sum(a * b) / denom) if denom else 0.0

    return {
        "mean": float(np.mean(r)),
        "std": scale,
        "skew": skew,
        "excess_kurtosis": excess_kurtosis,
        "acf_return_lag1": autocorrelation(r, 1),
        "acf_abs_return_lag1": autocorrelation(np.abs(r), 1),
        "acf_sq_return_lag1": autocorrelation(r**2, 1),
        "negative_semivariance": float(np.mean(np.minimum(r, 0.0) ** 2)),
        "positive_semivariance": float(np.mean(np.maximum(r, 0.0) ** 2)),
    }


@dataclass(frozen=True)
class RepresentationBundle:
    """A named collection of representations for one return path."""

    returns: np.ndarray
    facts: dict[str, float]
    haar_details: tuple[np.ndarray, ...]
    haar_approximation: np.ndarray

    @classmethod
    def from_returns(cls, returns: Any, *, levels: int = 5) -> "RepresentationBundle":
        r = _as_float_vector(returns)
        details, approximation = haar_mra(r, levels=levels)
        return cls(
            returns=r.copy(),
            facts=stylized_facts(r),
            haar_details=tuple(d.copy() for d in details),
            haar_approximation=approximation.copy(),
        )

