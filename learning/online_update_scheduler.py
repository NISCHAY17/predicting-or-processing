"""Controlled batch update scheduler for independent 15m and 60m learners.

Prevents noisy per-tick retraining by requiring BOTH a minimum count of newly
matured observations AND a minimum bar interval before triggering replay-buffer
fine-tuning, failure diagnosis, hypothesis generation, and challenger evaluation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from feedback.replay_buffer import ExperienceReplayBuffer
from feedback.reward_engine import HorizonLabel
from learning.champion_challenger import ChampionChallengerManager, PromotionDecision
from learning.failure_diagnosis import (
    RegimeFailureStats,
    ResearchHypothesis,
    diagnose_matured_failures,
)


class UpdateScheduleConfig(BaseModel):
    """Gating rules ensuring controlled, batched model adaptation."""

    horizon: HorizonLabel
    horizon_bars: int
    min_new_matured_for_update: int = 250  # Never retrain on every single outcome
    min_bars_between_updates: int = 240  # Minimum wall-clock bars between updates
    replay_batch_size: int = 1024
    recency_half_life: float = 1500.0
    failure_boost: float = 1.5
    eval_tail_fraction: float = 0.25  # Chronological tail of newly matured batch used for OOS gate


DEFAULT_SCHEDULE_CONFIGS: dict[HorizonLabel, UpdateScheduleConfig] = {
    "15m": UpdateScheduleConfig(
        horizon="15m",
        horizon_bars=15,
        min_new_matured_for_update=300,
        min_bars_between_updates=300,
        replay_batch_size=1200,
    ),
    "60m": UpdateScheduleConfig(
        horizon="60m",
        horizon_bars=60,
        min_new_matured_for_update=600,
        min_bars_between_updates=600,
        replay_batch_size=1500,
    ),
}


class ScheduledUpdateEvent(BaseModel):
    """Audit record emitted whenever the scheduler fires a controlled batch update."""

    update_id: int
    horizon: HorizonLabel
    triggered_at_ts: datetime
    bar_index: int
    n_matured_total: int
    n_new_matured_since_last: int
    n_replay_sampled: int
    top_failure_regimes: list[RegimeFailureStats] = Field(default_factory=list)
    hypotheses_generated: list[ResearchHypothesis] = Field(default_factory=list)
    promotion_decision: PromotionDecision | None = None
    notes: str = ""


class OnlineUpdateScheduler:
    """Horizon-specific gatekeeper orchestrating replay-driven challenger updates."""

    def __init__(
        self,
        config: UpdateScheduleConfig,
        replay_buffer: ExperienceReplayBuffer,
        governance: ChampionChallengerManager,
    ) -> None:
        if replay_buffer.horizon != config.horizon or governance.horizon != config.horizon:
            raise ValueError("Horizon mismatch across scheduler, replay buffer, and governance.")
        self.config = config
        self.replay_buffer = replay_buffer
        self.governance = governance

        self._last_update_bar: int = -config.min_bars_between_updates
        self._last_matured_count: int = 0
        self.update_events: list[ScheduledUpdateEvent] = []

    def should_update(self, current_bar_index: int) -> bool:
        """Return True only when both matured-count and cooldown gates are satisfied."""
        new_matured = self.replay_buffer.n_matured - self._last_matured_count
        elapsed_bars = current_bar_index - self._last_update_bar
        return (
            new_matured >= self.config.min_new_matured_for_update
            and elapsed_bars >= self.config.min_bars_between_updates
        )

    def prepare_update_cycle(
        self,
        current_ts: datetime,
        current_bar_index: int,
    ) -> tuple[ScheduledUpdateEvent, list[Any]]:
        """Diagnose failures, generate hypotheses, and sample a replay batch.

        Returns the draft ScheduledUpdateEvent and the sampled replay batch containing
        BOTH successful and unsuccessful matured predictions.
        """
        new_matured = self.replay_buffer.n_matured - self._last_matured_count
        pool = self.replay_buffer.get_active_pool()
        failure_stats, hypotheses = diagnose_matured_failures(self.config.horizon, pool)
        batch = self.replay_buffer.sample_batch(
            batch_size=self.config.replay_batch_size,
            recency_half_life=self.config.recency_half_life,
            failure_boost=self.config.failure_boost,
        )

        event = ScheduledUpdateEvent(
            update_id=len(self.update_events) + 1,
            horizon=self.config.horizon,
            triggered_at_ts=current_ts,
            bar_index=current_bar_index,
            n_matured_total=self.replay_buffer.n_matured,
            n_new_matured_since_last=new_matured,
            n_replay_sampled=len(batch),
            top_failure_regimes=failure_stats[:5],
            hypotheses_generated=hypotheses,
        )
        self._last_update_bar = current_bar_index
        self._last_matured_count = self.replay_buffer.n_matured
        self.update_events.append(event)
        return event, batch

    def attach_decision(
        self,
        event: ScheduledUpdateEvent,
        decision: PromotionDecision,
        notes: str = "",
    ) -> None:
        """Attach the champion-challenger decision outcome to a fired update event."""
        event.promotion_decision = decision
        if notes:
            event.notes = notes

    def save_log_to_gcs(self, gcs_store: Any, run_tag: str) -> str:
        """Persist complete update schedule & hypothesis log to GCS."""
        uri = gcs_store.experiment_uri(self.config.horizon, f"update_schedule_{run_tag}.json")
        gcs_store.write_json(
            uri,
            {
                "config": self.config.model_dump(mode="json"),
                "events": [e.model_dump(mode="json") for e in self.update_events],
            },
        )
        return uri
