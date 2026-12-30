"""Horizon-isolated LinUCB contextual bandit for regime-aware model selection.

Learns which forecasting model/configuration performs best under observed causal
market conditions, updating strictly on matured relative rewards (never before t + h).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from pydantic import BaseModel

from feedback.reward_engine import HorizonLabel


class BanditSelection(BaseModel):
    """Audit record of a single bandit arm selection."""

    timestamp: datetime
    horizon: HorizonLabel
    regime: str
    selected_arm: str
    ucb_score: float
    mean_estimate: float
    exploration_bonus: float
    all_arm_scores: dict[str, float]


class LinUCBBandit:
    """Disjoint LinUCB contextual bandit with full state serialization to GCS."""

    def __init__(
        self,
        horizon: HorizonLabel,
        arms: list[str],
        context_dim: int,
        alpha: float = 0.5,
        l2_lambda: float = 1.0,
    ) -> None:
        if not arms:
            raise ValueError("LinUCBBandit requires at least one arm.")
        self.horizon = horizon
        self.arms = list(arms)
        self.context_dim = context_dim
        self.alpha = float(alpha)
        self.l2_lambda = float(l2_lambda)

        self._A: dict[str, np.ndarray] = {
            arm: self.l2_lambda * np.eye(context_dim, dtype=float) for arm in self.arms
        }
        self._b: dict[str, np.ndarray] = {
            arm: np.zeros(context_dim, dtype=float) for arm in self.arms
        }
        self.arm_pulls: dict[str, int] = {arm: 0 for arm in self.arms}
        self.arm_reward_sum: dict[str, float] = {arm: 0.0 for arm in self.arms}
        self.selection_history: list[BanditSelection] = []

    def add_arm(self, arm: str) -> None:
        """Register a new challenger configuration arm without losing existing state."""
        if arm in self._A:
            return
        self.arms.append(arm)
        self._A[arm] = self.l2_lambda * np.eye(self.context_dim, dtype=float)
        self._b[arm] = np.zeros(self.context_dim, dtype=float)
        self.arm_pulls[arm] = 0
        self.arm_reward_sum[arm] = 0.0

    def select(
        self,
        ts: datetime,
        regime: str,
        context: np.ndarray,
        available_arms: list[str] | None = None,
    ) -> BanditSelection:
        """Select the arm maximizing Upper Confidence Bound for the given context."""
        x = np.asarray(context, dtype=float).reshape(-1)
        if x.shape[0] != self.context_dim:
            raise ValueError(f"Expected context_dim={self.context_dim}, got {x.shape[0]}")

        candidates = available_arms if available_arms is not None else self.arms
        scores: dict[str, float] = {}
        means: dict[str, float] = {}
        bonuses: dict[str, float] = {}

        for arm in candidates:
            A_inv = np.linalg.inv(self._A[arm])
            theta = A_inv @ self._b[arm]
            mean_est = float(theta @ x)
            bonus = self.alpha * float(np.sqrt(max(float(x @ A_inv @ x), 0.0)))
            scores[arm] = mean_est + bonus
            means[arm] = mean_est
            bonuses[arm] = bonus

        best_arm = max(candidates, key=lambda a: scores[a])
        rec = BanditSelection(
            timestamp=ts,
            horizon=self.horizon,
            regime=regime,
            selected_arm=best_arm,
            ucb_score=float(scores[best_arm]),
            mean_estimate=float(means[best_arm]),
            exploration_bonus=float(bonuses[best_arm]),
            all_arm_scores={k: round(float(v), 6) for k, v in scores.items()},
        )
        self.selection_history.append(rec)
        return rec

    def update(self, arm: str, context: np.ndarray, reward: float) -> None:
        """Update arm parameters with a strictly matured reward observation."""
        if arm not in self._A:
            raise KeyError(f"Unknown bandit arm: {arm}")
        x = np.asarray(context, dtype=float).reshape(-1)
        self._A[arm] += np.outer(x, x)
        self._b[arm] += float(reward) * x
        self.arm_pulls[arm] += 1
        self.arm_reward_sum[arm] += float(reward)

    def summarize(self) -> dict[str, Any]:
        """Summarize per-arm pull counts and average matured rewards."""
        return {
            "horizon": self.horizon,
            "alpha": self.alpha,
            "l2_lambda": self.l2_lambda,
            "arms": {
                arm: {
                    "pulls": self.arm_pulls[arm],
                    "mean_reward": (
                        self.arm_reward_sum[arm] / self.arm_pulls[arm]
                        if self.arm_pulls[arm] > 0
                        else 0.0
                    ),
                }
                for arm in self.arms
            },
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete bandit state for GCS persistence."""
        return {
            "horizon": self.horizon,
            "arms": self.arms,
            "context_dim": self.context_dim,
            "alpha": self.alpha,
            "l2_lambda": self.l2_lambda,
            "A": {k: v.tolist() for k, v in self._A.items()},
            "b": {k: v.tolist() for k, v in self._b.items()},
            "arm_pulls": self.arm_pulls,
            "arm_reward_sum": self.arm_reward_sum,
            "selection_count": len(self.selection_history),
        }

    def save_to_gcs(self, gcs_store: Any, run_tag: str) -> str:
        """Persist bandit state and summary JSON to GCS."""
        uri = gcs_store.experiment_uri(self.horizon, f"bandit_{run_tag}.json")
        gcs_store.write_json(uri, self.to_dict())
        return uri
