"""Leave-one-out cross-asset factor and residual control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .discovery import AssetSeries
from .representation import stylized_facts


@dataclass(frozen=True)
class FactorResidual:
    asset: str
    dates: tuple[str, ...]
    factor: np.ndarray
    returns: np.ndarray
    residual: np.ndarray
    beta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset": self.asset,
            "start": self.dates[0],
            "end": self.dates[-1],
            "observations": len(self.dates),
            "beta": self.beta,
            "return_facts": stylized_facts(self.returns),
            "residual_facts": stylized_facts(self.residual),
        }


def leave_one_out_factor(series: dict[str, AssetSeries], *, train_end: str) -> dict[str, FactorResidual]:
    date_map = {name: dict(zip(item.dates, item.returns)) for name, item in series.items()}
    result: dict[str, FactorResidual] = {}
    for name, item in series.items():
        dates = []
        returns = []
        factor_values = []
        for date, value in zip(item.dates, item.returns):
            peers = [mapping[date] for peer, mapping in date_map.items() if peer != name and date in mapping]
            if len(peers) < 3:
                continue
            dates.append(date)
            returns.append(value)
            factor_values.append(float(np.median(peers)))
        r = np.asarray(returns, dtype=float)
        f = np.asarray(factor_values, dtype=float)
        train = np.array([date <= train_end for date in dates], dtype=bool)
        if np.sum(train) < 10:
            continue
        centered_r = r[train] - np.mean(r[train])
        centered_f = f[train] - np.mean(f[train])
        denominator = float(np.dot(centered_f, centered_f))
        beta = float(np.dot(centered_r, centered_f) / denominator) if denominator else 0.0
        residual = r - beta * f
        result[name] = FactorResidual(name, tuple(dates), f, r, residual, beta)
    return result
