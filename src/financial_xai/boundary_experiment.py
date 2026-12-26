"""Boundary perturbation experiment for representation-error attribution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .error_decomposition import decompose_attribution_error
from .oracles import LinearWindowModel, exact_linear_attribution
from .validation import make_known_world


@dataclass(frozen=True)
class BoundaryRow:
    shift: int
    interval_iou: float
    representation_l2: float
    representation_mae: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_boundary_experiment(*, length: int = 256) -> list[BoundaryRow]:
    midpoint = length // 2
    world = make_known_world(
        length=length,
        shock_indices=(length // 4, length // 2, min(length - 1, (3 * length) // 4)),
        drawdown_start=max(1, midpoint - 15),
        drawdown_end=min(length - 2, midpoint + 15),
    )
    model = LinearWindowModel(np.linspace(-0.5, 0.8, length))
    baseline = np.zeros(length)
    original_start, original_end = world.metadata["drawdown_start"], world.metadata["drawdown_end"]
    original_mask = np.zeros(length, dtype=bool)
    original_mask[original_start : original_end + 1] = True
    original_reference = exact_linear_attribution(model, np.where(original_mask, world.returns, 0.0), baseline)
    rows: list[BoundaryRow] = []
    for shift in (-3, -2, -1, 0, 1, 2, 3):
        recovered_start = max(0, original_start + shift)
        recovered_end = min(length - 1, original_end + shift)
        recovered_mask = np.zeros(length, dtype=bool)
        recovered_mask[recovered_start : recovered_end + 1] = True
        recovered_reference = exact_linear_attribution(model, np.where(recovered_mask, world.returns, 0.0), baseline)
        decomposition = decompose_attribution_error(recovered_reference, recovered_reference, original_reference)
        intersection = np.sum(original_mask & recovered_mask)
        union = np.sum(original_mask | recovered_mask)
        rows.append(BoundaryRow(shift, float(intersection / union), float(np.linalg.norm(decomposition.representation_error)), float(np.mean(np.abs(decomposition.representation_error)))))
    return rows
