"""Exploratory calibration of Pattern Bank parameters from development returns."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .discovery import AssetSeries
from .pattern_bank import PatternBank, PatternParameters
from .representation import stylized_facts


@dataclass(frozen=True)
class CalibrationResult:
    parameters: PatternParameters
    assets: tuple[str, ...]
    observations: int
    real_facts: dict[str, float]
    synthetic_facts: dict[str, float]
    status: str = "exploratory"

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameters": asdict(self.parameters),
            "assets": list(self.assets),
            "observations": self.observations,
            "real_facts": self.real_facts,
            "synthetic_facts": self.synthetic_facts,
            "status": self.status,
        }


def _mean_facts(vectors: list[dict[str, float]]) -> dict[str, float]:
    keys = vectors[0].keys()
    return {key: float(np.mean([item[key] for item in vectors])) for key in keys}


def fit_pattern_parameters(series: dict[str, AssetSeries], *, train_end: str) -> CalibrationResult:
    development: dict[str, np.ndarray] = {}
    for name, item in series.items():
        mask = np.array([date <= train_end for date in item.dates], dtype=bool)
        values = item.returns[mask]
        if values.size >= 32:
            development[name] = values
    if not development:
        raise ValueError("no development returns")
    vectors = [stylized_facts(values) for values in development.values()]
    facts = _mean_facts(vectors)
    pooled = np.concatenate(list(development.values()))
    scale = float(np.median([np.std(values, ddof=1) for values in development.values()]))
    mean_return = float(np.median([np.mean(values) for values in development.values()]))
    abs_values = np.abs(pooled - np.median(pooled))
    robust = 1.4826022185 * np.median(np.abs(pooled - np.median(pooled)))
    shock_mask = abs_values > 8.0 * max(robust, 1e-12)
    shock_probability = float(np.mean(shock_mask))
    shock_scale = float(np.median(abs_values[shock_mask])) if np.any(shock_mask) else 0.06
    length = max(512, min(len(next(iter(development.values()))), 2048))
    best: tuple[float, PatternParameters, dict[str, float]] | None = None
    for volatility_model in ("log_ar", "garch"):
        volatility_configs = (
            [(phi, noise, 0.08, 0.90) for phi in (0.85, 0.90, 0.95, 0.98) for noise in (0.02, 0.04, 0.06, 0.08)]
            if volatility_model == "log_ar"
            else [(0.98, 0.06, alpha, beta) for alpha, beta in ((0.05, 0.90), (0.08, 0.90), (0.12, 0.84), (0.08, 0.88))]
        )
        for phi, vol_noise, garch_alpha, garch_beta in volatility_configs:
            for probability in (max(shock_probability / 2, 0.001), max(shock_probability, 0.001), min(shock_probability * 2, 0.05)):
                for jump_scale in (max(scale * 3, 0.03), max(scale * 5, 0.05), max(shock_scale, scale * 7)):
                    for negative_bias in (0.50, 0.60, 0.70, 0.80):
                        for shock_df in (4.0, 6.0, 8.0, 12.0):
                            for leverage_strength in (0.10, 0.20, 0.30):
                                params = PatternParameters(
                                    drift=mean_return,
                                    base_sigma=max(scale, 1e-5),
                                    volatility_phi=phi,
                                    volatility_noise=vol_noise,
                                    volatility_model=volatility_model,
                                    vol_garch_alpha=garch_alpha,
                                    vol_garch_beta=garch_beta,
                                    shock_probability=probability,
                                    shock_scale=jump_scale,
                                    shock_negative_bias=negative_bias,
                                    shock_df=shock_df,
                                    leverage_strength=leverage_strength,
                                )
                                trial_facts = []
                                for seed in (7, 11):
                                    trial = PatternBank(params).generate(["DRIFT", "VOLATILITY_CLUSTER", "SHOCK", "LEVERAGE"], seed=seed, length=length)
                                    trial_facts.append(stylized_facts(trial.returns))
                                candidate = _mean_facts(trial_facts)
                                objective = (
                                    abs(candidate["std"] - facts["std"]) / max(facts["std"], 1e-8)
                                    + abs(candidate["acf_abs_return_lag1"] - facts["acf_abs_return_lag1"])
                                    + abs(candidate["acf_sq_return_lag1"] - facts["acf_sq_return_lag1"])
                                    + min(abs(candidate["excess_kurtosis"] - facts["excess_kurtosis"]) / 10.0, 10.0)
                                    + abs(candidate["skew"] - facts["skew"]) / 3.0
                                )
                                if best is None or objective < best[0]:
                                    best = (objective, params, candidate)
    assert best is not None
    _, params, _ = best
    bank = PatternBank(params)
    synthetic_facts = _mean_facts([
        stylized_facts(bank.generate(["DRIFT", "VOLATILITY_CLUSTER", "SHOCK", "LEVERAGE"], seed=seed, length=length).returns)
        for seed in (7, 11, 19)
    ])
    return CalibrationResult(params, tuple(sorted(development)), int(sum(values.size for values in development.values())), facts, synthetic_facts)
