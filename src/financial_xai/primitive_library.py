"""Full primitive passports separating mechanisms, observations, and causes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PrimitivePassport:
    symbol: str
    mathematical_definition: str
    observation: str
    generator_mechanism: str
    economic_interpretation: str
    detector: str
    parameters: tuple[str, ...]
    boundary_rule: str
    uncertainty: str
    null_model: str
    falsification: str
    current_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def primitive_library() -> dict[str, PrimitivePassport]:
    entries = [
        PrimitivePassport("SHOCK", "r_t is an isolated robust outlier or jump term J_t", "large return discontinuity", "sparse heavy-tailed jump", "observed jump shape, without asserting external news", "robust magnitude plus median jump", ("threshold", "sign", "magnitude", "isolation"), "one-point onset with configurable merge gap", "detector disagreement and threshold sensitivity", "block and circular event-label surrogates", "fails if known jumps are missed or false positives dominate", "provisional"),
        PrimitivePassport("DRAWDOWN_DEPTH", "D_t=max_{u in window} p_u-p_t", "price below a selected rolling high", "path-dependent loss state", "underwater path geometry, not investor intent", "rolling peak depth", ("lookback", "depth", "minimum duration"), "start at threshold crossing and end after recovery", "peak-definition and boundary uncertainty", "duration-preserving surrogate", "fails under peak/lookback changes or held-out instability", "provisional"),
        PrimitivePassport("TREND_UP", "positive local slope with persistence", "directional episode", "drift or persistent order flow", "local directional persistence, not a causal macro claim", "short/long slope agreement", ("window", "slope", "duration", "efficiency"), "hysteresis around slope threshold", "slope detector disagreement", "block-preserving event labels", "fails if sign persistence does not transfer", "candidate"),
        PrimitivePassport("TREND_DOWN", "negative local slope with persistence", "downward directional episode", "negative drift or persistent order flow", "local directional persistence, not a causal macro claim", "short/long slope agreement", ("window", "slope", "duration", "efficiency"), "hysteresis around slope threshold", "slope detector disagreement", "block-preserving event labels", "fails if sign persistence does not transfer", "candidate"),
        PrimitivePassport("VOLATILITY_CLUSTER", "sigma_t is persistent or depends on past innovations", "elevated conditional variability", "GARCH, HARCH, or long-memory scale state", "conditional risk state, not a cause", "relative log-volatility plus absolute-return ACF", ("window", "persistence", "level", "duration"), "onset at level crossing, end after hysteresis", "view disagreement and scale uncertainty", "volatility-preserving phase surrogate", "fails if only level, not dependence, is reproduced", "candidate"),
        PrimitivePassport("MEAN_REVERSION", "negative local AR coefficient or return toward reference", "reversal after deviation", "autoregressive state or restoring force", "path-shape reversion, without asserting fundamental value", "negative rolling AR1", ("half-life", "amplitude", "tolerance"), "deviation onset and recovery crossing", "reference and half-life uncertainty", "dependence-preserving reversal null", "fails if reversal is no more frequent than null", "candidate"),
        PrimitivePassport("LEVERAGE", "Corr(-r_{t-1}, sigma_t^2)>0", "negative return followed by higher variance", "asymmetric volatility response", "conditional asymmetry, not a causal balance-sheet claim", "negative-return/future-variance correlation", ("lag", "window", "asymmetry"), "lagged response window", "lag and sign uncertainty", "sign-preserving volatility surrogate", "fails if asymmetry vanishes out of sample", "candidate"),
        PrimitivePassport("REGIME_TRANSITION", "short and long conditional mean/variance shift", "joint state change", "switching state or structural break", "observable distributional change, not a named macro regime", "rolling mean/volatility shift", ("short window", "long window", "threshold"), "change-point confidence interval", "change-point and duration uncertainty", "stationary bootstrap null", "fails if change points are unstable under bandwidths", "candidate"),
        PrimitivePassport("MARKET_FACTOR", "r_i,t=alpha_i+beta_i m_-i,t+u_i,t", "common cross-asset movement", "factor exposure", "model-based common exposure, not causal market news", "leave-one-out rolling regression", ("factor source", "beta", "window"), "factor availability interval", "beta and factor estimation error", "cross-sectional block surrogate", "fails if beta is unstable or residual dependence dominates", "candidate"),
    ]
    return {entry.symbol: entry for entry in entries}
