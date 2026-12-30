"""Horizon-specific probabilistic & return scoring and relative reward engine.

Supports completely independent reward calibration for 15-minute and 60-minute
forecast learners. Strictly computes losses only after the actual market outcome
has matured (no look-ahead).
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

HorizonLabel = Literal["15m", "60m", "1d", "5d", "20d"]


class PredictionOutcomeRecord(BaseModel):
    """Permanent immutable record of a single forecast and (once matured) its outcome."""

    prediction_id: str
    prediction_ts: datetime
    matured_at_ts: datetime
    horizon: HorizonLabel
    horizon_bars: int

    # Context at prediction time (strictly causal)
    features: dict[str, float]
    regime: str
    context_vector: list[float] = Field(default_factory=list)

    # Model identity & config
    model_name: str
    model_version: str
    param_config: dict[str, Any] = Field(default_factory=dict)

    # Forecast outputs
    pred_prob_up: float  # P(actual_return > 0)
    pred_return: float  # Expected cumulative log return over horizon
    pred_quantiles: dict[str, float] = Field(default_factory=dict)  # e.g. {"0.1": ..., "0.5": ..., "0.9": ...}

    # Baseline reference forecast at the same timestamp (for relative reward)
    baseline_model_name: str = "climatology_null"
    baseline_prob_up: float = 0.5
    baseline_return: float = 0.0

    # Realized outcome (populated only when current_ts >= matured_at_ts)
    matured: bool = False
    outcome_ts: datetime | None = None
    actual_return: float | None = None
    actual_up: int | None = None

    # Forecast errors & scoring metrics
    return_error: float | None = None  # actual - predicted
    brier_score: float | None = None
    log_loss: float | None = None
    huber_loss: float | None = None
    pinball_loss_mean: float | None = None

    # Baseline scores at same timestamp
    baseline_brier_score: float | None = None
    baseline_log_loss: float | None = None
    baseline_huber_loss: float | None = None

    # Relative reward vs baseline (positive = outperformed baseline)
    reward_direction: float | None = None
    reward_return: float | None = None
    reward: float | None = None


class HorizonRewardConfig(BaseModel):
    """Independent reward scaling and loss parameters per forecast horizon."""

    horizon: HorizonLabel
    horizon_bars: int
    huber_delta_bps: float = 15.0  # Scale in basis points (60m naturally wider)
    quantile_levels: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])
    weight_brier_skill: float = 0.45
    weight_logloss_skill: float = 0.20
    weight_huber_skill: float = 0.35
    reward_clip: float = 2.0
    eps_prob: float = 1e-6


DEFAULT_REWARD_CONFIGS: dict[HorizonLabel, HorizonRewardConfig] = {
    "15m": HorizonRewardConfig(
        horizon="15m",
        horizon_bars=15,
        huber_delta_bps=12.0,
        weight_brier_skill=0.45,
        weight_logloss_skill=0.20,
        weight_huber_skill=0.35,
    ),
    "60m": HorizonRewardConfig(
        horizon="60m",
        horizon_bars=60,
        huber_delta_bps=24.0,
        weight_brier_skill=0.40,
        weight_logloss_skill=0.20,
        weight_huber_skill=0.40,
    ),
}


def compute_brier(prob_up: float, actual_up: int) -> float:
    """Single-observation Brier score: (p - y)^2."""
    p = float(np.clip(prob_up, 0.0, 1.0))
    return (p - float(actual_up)) ** 2


def compute_log_loss(prob_up: float, actual_up: int, eps: float = 1e-6) -> float:
    """Single-observation binary cross-entropy loss."""
    p = float(np.clip(prob_up, eps, 1.0 - eps))
    y = float(actual_up)
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def compute_huber(pred_ret: float, actual_ret: float, delta: float) -> float:
    """Huber loss on log returns with threshold `delta` (in log-return units)."""
    err = abs(actual_ret - pred_ret)
    if err <= delta:
        return 0.5 * err * err
    return delta * (err - 0.5 * delta)


def compute_pinball_loss(
    pred_quantiles: dict[str, float],
    actual_ret: float,
    quantile_levels: list[float],
) -> float | None:
    """Mean pinball (quantile) loss across provided quantile levels."""
    losses: list[float] = []
    for q in quantile_levels:
        key = str(q)
        if key not in pred_quantiles:
            continue
        q_val = float(pred_quantiles[key])
        diff = actual_ret - q_val
        loss = max(q * diff, (q - 1.0) * diff)
        losses.append(loss)
    if not losses:
        return None
    return float(np.mean(losses))


def compute_ece(
    probs: np.ndarray,
    actuals: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) over equal-width probability bins."""
    if len(probs) == 0:
        return 0.0
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    y = np.asarray(actuals, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


class RewardEngine:
    """Computes proper scoring rules and baseline-relative rewards for one horizon."""

    def __init__(self, config: HorizonRewardConfig) -> None:
        self.config = config
        self._delta = config.huber_delta_bps * 1e-4

    @classmethod
    def for_horizon(cls, horizon: HorizonLabel) -> RewardEngine:
        return cls(DEFAULT_REWARD_CONFIGS[horizon])

    def score_record(
        self,
        record: PredictionOutcomeRecord,
        outcome_ts: datetime,
        actual_return: float,
    ) -> PredictionOutcomeRecord:
        """Score a pending prediction against its realized outcome.

        Raises ValueError if called before `record.matured_at_ts` (anti-leakage guard).
        """
        if record.horizon != self.config.horizon:
            raise ValueError(
                f"Horizon mismatch: engine={self.config.horizon}, record={record.horizon}"
            )
        if outcome_ts < record.matured_at_ts:
            raise ValueError(
                f"Look-ahead violation: outcome_ts={outcome_ts.isoformat()} "
                f"< matured_at_ts={record.matured_at_ts.isoformat()}"
            )

        actual_up = 1 if actual_return > 0.0 else 0
        brier = compute_brier(record.pred_prob_up, actual_up)
        ll = compute_log_loss(record.pred_prob_up, actual_up, eps=self.config.eps_prob)
        huber = compute_huber(record.pred_return, actual_return, delta=self._delta)
        pinball = compute_pinball_loss(
            record.pred_quantiles, actual_return, self.config.quantile_levels
        )

        # Baseline losses at the exact same prediction timestamp
        base_brier = compute_brier(record.baseline_prob_up, actual_up)
        base_ll = compute_log_loss(
            record.baseline_prob_up, actual_up, eps=self.config.eps_prob
        )
        base_huber = compute_huber(
            record.baseline_return, actual_return, delta=self._delta
        )

        # Normalized relative skill rewards (positive = better than baseline)
        brier_skill = (base_brier - brier) / max(base_brier, 1e-6)
        ll_skill = (base_ll - ll) / max(base_ll, 1e-6)
        huber_skill = (base_huber - huber) / max(base_huber, 1e-8)

        # Clip individual terms to guard against extreme single-bar outliers
        clip_val = self.config.reward_clip
        brier_term = float(np.clip(brier_skill, -clip_val, clip_val))
        ll_term = float(np.clip(ll_skill, -clip_val, clip_val))
        huber_term = float(np.clip(huber_skill, -clip_val, clip_val))

        w_dir = self.config.weight_brier_skill + self.config.weight_logloss_skill
        reward_dir = (
            self.config.weight_brier_skill * brier_term
            + self.config.weight_logloss_skill * ll_term
        ) / max(w_dir, 1e-6)
        reward_ret = huber_term
        total_reward = (
            self.config.weight_brier_skill * brier_term
            + self.config.weight_logloss_skill * ll_term
            + self.config.weight_huber_skill * huber_term
        )

        return record.model_copy(
            update={
                "matured": True,
                "outcome_ts": outcome_ts,
                "actual_return": float(actual_return),
                "actual_up": int(actual_up),
                "return_error": float(actual_return - record.pred_return),
                "brier_score": float(brier),
                "log_loss": float(ll),
                "huber_loss": float(huber),
                "pinball_loss_mean": pinball,
                "baseline_brier_score": float(base_brier),
                "baseline_log_loss": float(base_ll),
                "baseline_huber_loss": float(base_huber),
                "reward_direction": float(reward_dir),
                "reward_return": float(reward_ret),
                "reward": float(np.clip(total_reward, -clip_val, clip_val)),
            }
        )

    def summarize_matured(self, records: list[PredictionOutcomeRecord]) -> dict[str, Any]:
        """Compute aggregate calibration and scoring summary over matured records."""
        matured = [r for r in records if r.matured and r.actual_up is not None]
        if not matured:
            return {"n_obs": 0}

        probs = np.array([r.pred_prob_up for r in matured], dtype=float)
        actuals = np.array([r.actual_up for r in matured], dtype=int)
        briers = np.array([r.brier_score for r in matured], dtype=float)
        base_briers = np.array([r.baseline_brier_score for r in matured], dtype=float)
        lls = np.array([r.log_loss for r in matured], dtype=float)
        base_lls = np.array([r.baseline_log_loss for r in matured], dtype=float)
        hubers = np.array([r.huber_loss for r in matured], dtype=float)
        base_hubers = np.array([r.baseline_huber_loss for r in matured], dtype=float)
        rewards = np.array([r.reward for r in matured], dtype=float)

        pinballs = [r.pinball_loss_mean for r in matured if r.pinball_loss_mean is not None]

        mean_brier = float(np.mean(briers))
        mean_base_brier = float(np.mean(base_briers))
        brier_skill = 1.0 - (mean_brier / max(mean_base_brier, 1e-12))

        mean_huber = float(np.mean(hubers))
        mean_base_huber = float(np.mean(base_hubers))
        huber_skill = 1.0 - (mean_huber / max(mean_base_huber, 1e-12))

        return {
            "horizon": self.config.horizon,
            "n_obs": len(matured),
            "base_rate_up": float(np.mean(actuals)),
            "brier_score": mean_brier,
            "baseline_brier_score": mean_base_brier,
            "brier_skill_vs_baseline": brier_skill,
            "log_loss": float(np.mean(lls)),
            "baseline_log_loss": float(np.mean(base_lls)),
            "huber_loss": mean_huber,
            "baseline_huber_loss": mean_base_huber,
            "huber_skill_vs_baseline": huber_skill,
            "pinball_loss_mean": float(np.mean(pinballs)) if pinballs else None,
            "ece_10bin": compute_ece(probs, actuals, n_bins=10),
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards, ddof=1)) if len(rewards) > 1 else 0.0,
            "win_rate_vs_baseline": float(np.mean(rewards > 0.0)),
        }
