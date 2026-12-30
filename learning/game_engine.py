"""Game-engine style reward/penalty scorer for outcome-driven forecasting agents.

Rules:
- Zero free points: missed predictions or forecasts that fail to beat the naive
  baseline / survive execution costs receive 0 or NEGATIVE points.
- Tracks score, XP, win/loss streaks, peak-to-trough point drawdown, and penalties.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class AgentScoreboard:
    """Cumulative game-engine state for one forecasting agent / strategy."""

    agent_name: str
    points: float = 0.0
    peak_points: float = 0.0
    max_drawdown_points: float = 0.0
    n_predictions: int = 0
    n_hits: int = 0
    n_misses: int = 0
    n_abstained: int = 0
    current_streak: int = 0
    best_streak: int = 0
    worst_streak: int = 0
    total_penalty: float = 0.0
    total_bonus: float = 0.0

    def record_outcome(
        self,
        pred_prob_up: float,
        actual_ret: float,
        baseline_prob_up: float = 0.5,
        cost_bps_roundtrip: float = 2.0,
        action_threshold: float = 0.02,
    ) -> float:
        """Score one strictly matured out-of-sample prediction.

        Returns the point delta applied to this agent's scoreboard.
        """
        self.n_predictions += 1
        actual_up = 1 if actual_ret > 0.0 else 0
        p = float(np.clip(pred_prob_up, 1e-6, 1.0 - 1e-6))
        bp = float(np.clip(baseline_prob_up, 1e-6, 1.0 - 1e-6))

        # Brier skill vs baseline (positive = better than baseline)
        brier_model = (p - actual_up) ** 2
        brier_base = (bp - actual_up) ** 2
        brier_delta = brier_base - brier_model  # in [-1, +1]

        # Directional decision gate (agent may abstain when uncertain -> 0 penalty, 0 bonus)
        if p > 0.5 + action_threshold:
            pos = 1.0
        elif p < 0.5 - action_threshold:
            pos = -1.0
        else:
            self.n_abstained += 1
            # Still reward/penalize probabilistic calibration skill slightly (no free points!)
            delta = float(np.clip(brier_delta * 10.0, -5.0, 5.0))
            if delta < 0:
                self.total_penalty += abs(delta)
            else:
                self.total_bonus += delta
            self.points += delta
            self._update_dd()
            return delta

        gross_bps = pos * (actual_ret * 1e4)
        net_bps = gross_bps - cost_bps_roundtrip
        direction_correct = (pos > 0 and actual_ret > 0) or (pos < 0 and actual_ret < 0)

        if direction_correct and net_bps > 0.0 and brier_delta >= 0.0:
            # Earned hit: base +10 pts + scaled skill bonus
            delta = 10.0 + float(np.clip(brier_delta * 20.0, 0.0, 10.0))
            self.n_hits += 1
            self.current_streak = self.current_streak + 1 if self.current_streak > 0 else 1
            self.best_streak = max(self.best_streak, self.current_streak)
            self.total_bonus += delta
        elif direction_correct and net_bps <= 0.0:
            # Right direction but eaten by costs -> 0 free points, tiny fee penalty
            delta = -2.0
            self.n_misses += 1
            self.current_streak = self.current_streak - 1 if self.current_streak < 0 else -1
            self.worst_streak = min(self.worst_streak, self.current_streak)
            self.total_penalty += abs(delta)
        else:
            # Missed prediction: NO points awarded, explicit penalty scaled by overconfidence!
            overconf = abs(p - 0.5) * 2.0  # [0, 1]
            delta = -(10.0 + 10.0 * overconf)
            self.n_misses += 1
            self.current_streak = self.current_streak - 1 if self.current_streak < 0 else -1
            self.worst_streak = min(self.worst_streak, self.current_streak)
            self.total_penalty += abs(delta)

        self.points += delta
        self._update_dd()
        return delta

    def _update_dd(self) -> None:
        self.peak_points = max(self.peak_points, self.points)
        dd = self.peak_points - self.points
        self.max_drawdown_points = max(self.max_drawdown_points, dd)

    def to_dict(self) -> dict[str, Any]:
        active = self.n_hits + self.n_misses
        return {
            "agent_name": self.agent_name,
            "points": round(self.points, 2),
            "peak_points": round(self.peak_points, 2),
            "max_drawdown_points": round(self.max_drawdown_points, 2),
            "n_predictions": self.n_predictions,
            "n_hits": self.n_hits,
            "n_misses": self.n_misses,
            "n_abstained": self.n_abstained,
            "hit_rate_active": round(self.n_hits / active, 4) if active > 0 else None,
            "best_streak": self.best_streak,
            "worst_streak": self.worst_streak,
            "total_bonus": round(self.total_bonus, 2),
            "total_penalty": round(self.total_penalty, 2),
        }
