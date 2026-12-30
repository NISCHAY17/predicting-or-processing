"""Permanent horizon-isolated experience replay buffer backed by GCS.

Prevents look-ahead bias by holding pending forecasts until their exact
maturity timestamp (`prediction_ts + horizon`) before scoring and inserting
both successful and unsuccessful outcomes into the replay buffer.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np

from feedback.reward_engine import (
    HorizonLabel,
    PredictionOutcomeRecord,
    RewardEngine,
)


class ExperienceReplayBuffer:
    """Append-only replay buffer storing pending and matured prediction records."""

    def __init__(
        self,
        horizon: HorizonLabel,
        reward_engine: RewardEngine | None = None,
        max_active_window: int | None = None,
        seed: int = 42,
    ) -> None:
        self.horizon = horizon
        self.reward_engine = reward_engine or RewardEngine.for_horizon(horizon)
        self.max_active_window = max_active_window
        self._rng = np.random.default_rng(seed)

        # Immature predictions awaiting outcome arrival
        self._pending: dict[str, PredictionOutcomeRecord] = {}
        # Full immutable matured history (never drops failures!)
        self._matured: list[PredictionOutcomeRecord] = []
        # Audit counter for outcomes dropped as unavailable/non-finite
        self.n_dropped_unavailable: int = 0

    @property
    def n_pending(self) -> int:
        return len(self._pending)

    @property
    def n_matured(self) -> int:
        return len(self._matured)

    @property
    def matured_records(self) -> list[PredictionOutcomeRecord]:
        return list(self._matured)

    def add_pending(self, record: PredictionOutcomeRecord) -> None:
        """Register a newly issued forecast; cannot be trained on until matured."""
        if record.horizon != self.horizon:
            raise ValueError(
                f"Buffer horizon is {self.horizon}, got record horizon {record.horizon}"
            )
        if record.matured:
            raise ValueError("Use replay buffer maturation rather than inserting pre-matured rows.")
        if record.prediction_id in self._pending:
            raise ValueError(f"Duplicate prediction_id: {record.prediction_id}")
        self._pending[record.prediction_id] = record

    def mature_due(
        self,
        current_ts: datetime,
        actual_return_lookup: Callable[[PredictionOutcomeRecord], float | None],
    ) -> list[PredictionOutcomeRecord]:
        """Score and promote every pending forecast with matured_at_ts <= current_ts."""
        newly_matured: list[PredictionOutcomeRecord] = []
        to_remove: list[str] = []

        for pid, rec in self._pending.items():
            if rec.matured_at_ts > current_ts:
                continue
            actual_ret = actual_return_lookup(rec)
            if actual_ret is None or not np.isfinite(actual_ret):
                # Track dropped count explicitly rather than silently discarding
                self.n_dropped_unavailable += 1
                to_remove.append(pid)
                continue
            # Pass actual `current_ts` so RewardEngine anti-leakage guard is genuinely exercised
            scored = self.reward_engine.score_record(
                rec, outcome_ts=current_ts, actual_return=float(actual_ret)
            )
            self._matured.append(scored)
            newly_matured.append(scored)
            to_remove.append(pid)

        for pid in to_remove:
            del self._pending[pid]

        return newly_matured

    def get_active_pool(self) -> list[PredictionOutcomeRecord]:
        """Return matured records eligible for replay sampling (both wins and losses)."""
        if self.max_active_window is not None and len(self._matured) > self.max_active_window:
            return self._matured[-self.max_active_window :]
        return self._matured

    def sample_batch(
        self,
        batch_size: int,
        recency_half_life: float | None = None,
        failure_boost: float = 1.0,
    ) -> list[PredictionOutcomeRecord]:
        """Sample a balanced replay batch containing BOTH successes and failures.

        Args:
            batch_size: Number of matured records to sample.
            recency_half_life: Optional exponential decay half-life (in records)
                giving higher weight to recent market regimes.
            failure_boost: Multiplicative weight (>= 1.0) on negative-reward records
                so hard examples receive adequate attention without discarding wins.
        """
        pool = self.get_active_pool()
        n = len(pool)
        if n == 0:
            return []
        if batch_size >= n:
            return list(pool)

        weights = np.ones(n, dtype=float)
        if recency_half_life is not None and recency_half_life > 0:
            ages = np.arange(n - 1, -1, -1, dtype=float)
            weights *= np.exp(-np.log(2.0) * ages / recency_half_life)

        if failure_boost > 1.0:
            for i, rec in enumerate(pool):
                if rec.reward is not None and rec.reward < 0.0:
                    weights[i] *= failure_boost

        total = float(np.sum(weights))
        probs = weights / total if total > 0 else np.full(n, 1.0 / n)
        indices = self._rng.choice(n, size=batch_size, replace=False, p=probs)
        return [pool[int(i)] for i in sorted(indices)]

    def get_failures(
        self,
        max_reward_threshold: float = 0.0,
        limit: int | None = None,
    ) -> list[PredictionOutcomeRecord]:
        """Return unsuccessful matured forecasts ordered worst-first for diagnosis."""
        failures = [
            r
            for r in self.get_active_pool()
            if r.reward is not None and r.reward < max_reward_threshold
        ]
        failures.sort(key=lambda r: r.reward if r.reward is not None else 0.0)
        if limit is not None:
            return failures[:limit]
        return failures

    def to_jsonl_bytes(self) -> bytes:
        """Serialize full matured history to JSONL bytes for GCS persistence."""
        lines = [rec.model_dump_json() for rec in self._matured]
        return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")

    def save_to_gcs(self, gcs_store: Any, run_tag: str) -> str:
        """Persist full replay buffer (pending excluded, all matured preserved) to GCS."""
        uri = gcs_store.replay_buffer_uri(self.horizon, f"{run_tag}_matured.jsonl")
        gcs_store.write_bytes(uri, self.to_jsonl_bytes(), content_type="application/x-ndjson")
        summary_uri = gcs_store.replay_buffer_uri(self.horizon, f"{run_tag}_summary.json")
        summary = self.reward_engine.summarize_matured(self._matured)
        summary["n_pending"] = self.n_pending
        summary["n_matured_total"] = self.n_matured
        summary["n_dropped_unavailable"] = self.n_dropped_unavailable
        gcs_store.write_json(summary_uri, summary)
        return uri

    @classmethod
    def load_from_gcs(
        cls,
        gcs_store: Any,
        uri: str,
        horizon: HorizonLabel,
    ) -> ExperienceReplayBuffer:
        """Restore a replay buffer snapshot from GCS JSONL."""
        raw = gcs_store.read_bytes(uri).decode("utf-8")
        buf = cls(horizon=horizon)
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            rec = PredictionOutcomeRecord.model_validate(json.loads(line))
            buf._matured.append(rec)
        return buf
