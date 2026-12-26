"""Exact decomposition of representation and attribution errors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ErrorDecomposition:
    estimate: np.ndarray
    reference_recovered_representation: np.ndarray
    reference_original_representation: np.ndarray
    attribution_error: np.ndarray
    representation_error: np.ndarray
    total_error: np.ndarray

    def __post_init__(self) -> None:
        arrays = [np.asarray(value, dtype=float) for value in (self.estimate, self.reference_recovered_representation, self.reference_original_representation, self.attribution_error, self.representation_error, self.total_error)]
        if any(array.ndim != 1 for array in arrays) or any(array.shape != arrays[0].shape for array in arrays):
            raise ValueError("all error vectors must be equal-length one-dimensional arrays")
        if any(not np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("error vectors must be finite")
        for field_name, array in zip(("estimate", "reference_recovered_representation", "reference_original_representation", "attribution_error", "representation_error", "total_error"), arrays):
            object.__setattr__(self, field_name, array.copy())

    @property
    def identity_residual(self) -> float:
        return float(np.max(np.abs(self.total_error - (self.attribution_error + self.representation_error))))

    def norms(self) -> dict[str, float]:
        return {
            "attribution_l2": float(np.linalg.norm(self.attribution_error)),
            "representation_l2": float(np.linalg.norm(self.representation_error)),
            "total_l2": float(np.linalg.norm(self.total_error)),
            "attribution_mae": float(np.mean(np.abs(self.attribution_error))),
            "representation_mae": float(np.mean(np.abs(self.representation_error))),
            "total_mae": float(np.mean(np.abs(self.total_error))),
            "identity_residual": self.identity_residual,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"norms": self.norms(), "estimate": self.estimate.tolist(), "reference_recovered_representation": self.reference_recovered_representation.tolist(), "reference_original_representation": self.reference_original_representation.tolist(), "attribution_error": self.attribution_error.tolist(), "representation_error": self.representation_error.tolist(), "total_error": self.total_error.tolist()}


def decompose_attribution_error(estimate: Any, reference_recovered_representation: Any, reference_original_representation: Any) -> ErrorDecomposition:
    """Return the exact vector identity used by the error experiment.

    ``reference_recovered_representation`` and ``reference_original_representation``
    must be computed under the same model and attribution game. The function
    does not assume that their norms add because vector errors can cancel.
    """

    a = np.asarray(estimate, dtype=float)
    recovered = np.asarray(reference_recovered_representation, dtype=float)
    original = np.asarray(reference_original_representation, dtype=float)
    if a.ndim != 1 or recovered.shape != a.shape or original.shape != a.shape:
        raise ValueError("all inputs must be equal-length vectors")
    attribution_error = a - recovered
    representation_error = recovered - original
    total_error = a - original
    return ErrorDecomposition(a, recovered, original, attribution_error, representation_error, total_error)
