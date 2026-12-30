"""Controlled champion-vs-challenger evaluation, promotion, and rollback governance.

Every model version is permanently preserved. Challengers must demonstrate
statistically meaningful, calibrated out-of-sample improvement on purged,
non-overlapping matured windows before replacing the active champion.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats

from feedback.reward_engine import (
    HorizonLabel,
    compute_brier,
    compute_ece,
    compute_huber,
    compute_log_loss,
)

DecisionAction = Literal["PROMOTE", "REJECT", "ROLLBACK", "INIT_CHAMPION"]


class PromotionPolicy(BaseModel):
    """Strict promotion gates to prevent noisy or unrestricted model replacement."""

    min_non_overlapping_obs: int = 30
    min_mean_reward_delta: float = 0.005  # Must beat champion average reward
    min_brier_skill_delta: float = 0.0  # Must not regress Brier score
    max_ece_degradation: float = 0.02  # Calibration guard (max +0.02 ECE)
    max_absolute_ece: float = 0.08  # Hard absolute calibration ceiling (prevents ratchet drift)
    alpha_significance: float = 0.05  # One-sided paired test significance
    bootstrap_iters: int = 2000
    block_length: int = 4  # Moving-block length for autocorrelated residuals
    seed: int = 42


class ModelRegistryEntry(BaseModel):
    """Metadata record for an archived model version."""

    model_name: str
    version: str
    horizon: HorizonLabel
    artifact_uri: str | None = None
    param_config: dict[str, Any] = Field(default_factory=dict)
    registered_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PromotionDecision(BaseModel):
    """Immutable audit log entry for every promotion / rejection / rollback decision."""

    decision_id: str
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    horizon: HorizonLabel
    action: DecisionAction
    champion_before: str
    challenger_version: str
    champion_after: str
    n_obs_raw: int
    n_obs_non_overlapping: int
    champion_brier: float | None = None
    challenger_brier: float | None = None
    champion_logloss: float | None = None
    challenger_logloss: float | None = None
    champion_huber: float | None = None
    challenger_huber: float | None = None
    champion_ece: float | None = None
    challenger_ece: float | None = None
    mean_brier_improvement: float | None = None
    paired_p_value: float | None = None
    reasons: list[str] = Field(default_factory=list)


def _paired_block_bootstrap_p_value(
    diffs: np.ndarray,
    n_iters: int,
    seed: int,
    block_length: int = 4,
) -> float:
    """One-sided circular moving-block bootstrap p-value with +1 smoothing.

    Tests H0: E[diff] <= 0 where diff > 0 means challenger is better than champion.
    """
    n = len(diffs)
    if n < 5 or float(np.std(diffs)) < 1e-12:
        return 1.0
    rng = np.random.default_rng(seed)
    centered = diffs - float(np.mean(diffs))
    observed = float(np.mean(diffs))
    bl = max(1, min(int(block_length), n))
    n_blocks = int(np.ceil(n / bl))

    # Circular index wraparound
    wrapped = np.concatenate([centered, centered[: bl - 1]])
    boot_means = np.empty(n_iters, dtype=float)
    for b in range(n_iters):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n]
        boot_means[b] = float(np.mean(wrapped[idx]))

    # +1 Monte Carlo smoothing avoids exact p=0.0
    return float((np.sum(boot_means >= observed) + 1) / (n_iters + 1))


class ChampionChallengerManager:
    """Manages immutable champion lineage, evaluation gates, and rollback per horizon."""

    def __init__(
        self,
        horizon: HorizonLabel,
        horizon_bars: int,
        policy: PromotionPolicy | None = None,
        huber_delta_bps: float = 15.0,
    ) -> None:
        self.horizon = horizon
        self.horizon_bars = horizon_bars
        self.policy = policy or PromotionPolicy()
        self._huber_delta = huber_delta_bps * 1e-4

        self.active_champion: ModelRegistryEntry | None = None
        self.champion_history: list[ModelRegistryEntry] = []
        self.all_versions: dict[str, ModelRegistryEntry] = {}
        self.decisions: list[PromotionDecision] = []

    def register_initial_champion(self, entry: ModelRegistryEntry) -> PromotionDecision:
        """Set the first champion version and record it immutably."""
        if entry.horizon != self.horizon:
            raise ValueError(f"Expected horizon={self.horizon}, got {entry.horizon}")
        self.all_versions[entry.version] = entry
        self.active_champion = entry
        self.champion_history.append(entry)
        decision = PromotionDecision(
            decision_id=f"{self.horizon}_init_{len(self.decisions):04d}",
            horizon=self.horizon,
            action="INIT_CHAMPION",
            champion_before="NONE",
            challenger_version=entry.version,
            champion_after=entry.version,
            n_obs_raw=0,
            n_obs_non_overlapping=0,
            reasons=["Initial validated baseline champion registered."],
        )
        self.decisions.append(decision)
        return decision

    def evaluate_and_decide(
        self,
        challenger: ModelRegistryEntry,
        champion_probs: np.ndarray,
        champion_rets: np.ndarray,
        challenger_probs: np.ndarray,
        challenger_rets: np.ndarray,
        actual_rets: np.ndarray,
    ) -> PromotionDecision:
        """Compare challenger vs active champion on identical non-overlapping OOS windows."""
        if challenger.horizon != self.horizon:
            raise ValueError(
                f"Horizon mismatch: manager={self.horizon}, challenger={challenger.horizon}"
            )
        if self.active_champion is None:
            return self.register_initial_champion(challenger)

        self.all_versions[challenger.version] = challenger
        n_raw = len(actual_rets)
        # Subsample every horizon_bars to eliminate overlapping-horizon autocorrelation
        step = max(1, self.horizon_bars)
        idx = np.arange(0, n_raw, step)

        c_p = np.asarray(champion_probs[idx], dtype=float)
        c_r = np.asarray(champion_rets[idx], dtype=float)
        ch_p = np.asarray(challenger_probs[idx], dtype=float)
        ch_r = np.asarray(challenger_rets[idx], dtype=float)
        y_r = np.asarray(actual_rets[idx], dtype=float)
        y_u = (y_r > 0.0).astype(int)
        n_eff = len(y_r)

        c_briers = np.array([compute_brier(c_p[i], int(y_u[i])) for i in range(n_eff)])
        ch_briers = np.array([compute_brier(ch_p[i], int(y_u[i])) for i in range(n_eff)])
        c_lls = np.array([compute_log_loss(c_p[i], int(y_u[i])) for i in range(n_eff)])
        ch_lls = np.array([compute_log_loss(ch_p[i], int(y_u[i])) for i in range(n_eff)])
        c_hubers = np.array(
            [compute_huber(c_r[i], y_r[i], self._huber_delta) for i in range(n_eff)]
        )
        ch_hubers = np.array(
            [compute_huber(ch_r[i], y_r[i], self._huber_delta) for i in range(n_eff)]
        )

        c_ece = compute_ece(c_p, y_u, n_bins=10)
        ch_ece = compute_ece(ch_p, y_u, n_bins=10)

        # Positive diff = challenger achieved lower Brier error than champion
        brier_diff = c_briers - ch_briers
        mean_brier_imp = float(np.mean(brier_diff)) if n_eff > 0 else 0.0
        # Normalized combined improvement score
        huber_diff_rel = (c_hubers - ch_hubers) / max(float(np.mean(c_hubers)), 1e-8)
        combined_diff = 0.6 * (brier_diff / max(float(np.mean(c_briers)), 1e-6)) + 0.4 * huber_diff_rel

        p_boot = _paired_block_bootstrap_p_value(
            combined_diff,
            self.policy.bootstrap_iters,
            self.policy.seed + len(self.decisions),
            block_length=self.policy.block_length,
        )
        if n_eff >= 10 and float(np.std(combined_diff, ddof=1)) > 1e-12:
            t_stat, p_two = stats.ttest_1samp(combined_diff, 0.0)
            p_ttest = float(p_two / 2.0) if t_stat > 0 else float(1.0 - p_two / 2.0)
            p_val = max(p_boot, p_ttest)
        else:
            p_val = p_boot

        reasons: list[str] = []
        passed = True

        if n_eff < self.policy.min_non_overlapping_obs:
            passed = False
            reasons.append(
                f"Insufficient non-overlapping OOS obs: {n_eff} < {self.policy.min_non_overlapping_obs}."
            )
        if mean_brier_imp <= self.policy.min_brier_skill_delta:
            passed = False
            reasons.append(
                f"No Brier improvement vs champion: delta={mean_brier_imp:.6f}."
            )
        if float(np.mean(combined_diff)) < self.policy.min_mean_reward_delta:
            passed = False
            reasons.append(
                f"Combined skill gain {float(np.mean(combined_diff)):.5f} "
                f"< min {self.policy.min_mean_reward_delta:.5f}."
            )
        if (ch_ece - c_ece) > self.policy.max_ece_degradation:
            passed = False
            reasons.append(
                f"Calibration degraded: ECE {c_ece:.4f} -> {ch_ece:.4f}."
            )
        if ch_ece > self.policy.max_absolute_ece:
            passed = False
            reasons.append(
                f"Calibration exceeded absolute ceiling: ECE {ch_ece:.4f} > {self.policy.max_absolute_ece:.4f}."
            )
        if p_val >= self.policy.alpha_significance:
            passed = False
            reasons.append(
                f"Improvement not statistically significant: p={p_val:.4f} "
                f">= alpha={self.policy.alpha_significance:.4f}."
            )

        champ_before = self.active_champion.version
        if passed:
            action: DecisionAction = "PROMOTE"
            self.active_champion = challenger
            self.champion_history.append(challenger)
            champ_after = challenger.version
            reasons.append("All promotion gates passed; prior champion preserved in history.")
        else:
            action = "REJECT"
            champ_after = champ_before

        decision = PromotionDecision(
            decision_id=f"{self.horizon}_eval_{len(self.decisions):04d}",
            horizon=self.horizon,
            action=action,
            champion_before=champ_before,
            challenger_version=challenger.version,
            champion_after=champ_after,
            n_obs_raw=n_raw,
            n_obs_non_overlapping=n_eff,
            champion_brier=float(np.mean(c_briers)) if n_eff else None,
            challenger_brier=float(np.mean(ch_briers)) if n_eff else None,
            champion_logloss=float(np.mean(c_lls)) if n_eff else None,
            challenger_logloss=float(np.mean(ch_lls)) if n_eff else None,
            champion_huber=float(np.mean(c_hubers)) if n_eff else None,
            challenger_huber=float(np.mean(ch_hubers)) if n_eff else None,
            champion_ece=c_ece,
            challenger_ece=ch_ece,
            mean_brier_improvement=mean_brier_imp,
            paired_p_value=p_val,
            reasons=reasons,
        )
        self.decisions.append(decision)
        return decision

    def rollback_to_previous(self, reason: str = "Manual or drift-triggered rollback") -> PromotionDecision:
        """Roll back strictly backwards through prior distinct champion versions (no ping-pong)."""
        if self.active_champion is None:
            raise RuntimeError("No active champion available for rollback.")
        # Walk backwards skipping duplicates of the current version
        distinct_lineage = []
        for entry in self.champion_history:
            if not distinct_lineage or distinct_lineage[-1].version != entry.version:
                distinct_lineage.append(entry)
        if len(distinct_lineage) < 2:
            raise RuntimeError("No previous distinct champion version available for rollback.")
        champ_before = self.active_champion.version
        # Pop current tip so repeated rollbacks keep moving further back in lineage
        self.champion_history = distinct_lineage[:-1]
        target = self.champion_history[-1]
        self.active_champion = target
        decision = PromotionDecision(
            decision_id=f"{self.horizon}_rollback_{len(self.decisions):04d}",
            horizon=self.horizon,
            action="ROLLBACK",
            champion_before=champ_before,
            challenger_version=target.version,
            champion_after=target.version,
            n_obs_raw=0,
            n_obs_non_overlapping=0,
            reasons=[reason],
        )
        self.decisions.append(decision)
        return decision

    def save_audit_to_gcs(self, gcs_store: Any, run_tag: str) -> str:
        """Persist complete version lineage and decision ledger to GCS."""
        uri = gcs_store.experiment_uri(self.horizon, f"governance_{run_tag}.json")
        gcs_store.write_json(
            uri,
            {
                "horizon": self.horizon,
                "policy": self.policy.model_dump(mode="json"),
                "active_champion": (
                    self.active_champion.model_dump(mode="json")
                    if self.active_champion is not None
                    else None
                ),
                "champion_history": [e.model_dump(mode="json") for e in self.champion_history],
                "decisions": [d.model_dump(mode="json") for d in self.decisions],
            },
        )
        return uri
