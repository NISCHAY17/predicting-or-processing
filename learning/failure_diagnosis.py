"""Failure diagnosis and structured hypothesis generation from matured replay errors.

Operates strictly on matured replay records (never the final holdout test set).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from feedback.reward_engine import HorizonLabel, PredictionOutcomeRecord, compute_ece


class RegimeFailureStats(BaseModel):
    """Error breakdown for one market regime slice."""

    regime: str
    n_obs: int
    mean_reward: float
    mean_brier: float
    mean_abs_error_bps: float
    ece_10bin: float
    failure_rate: float


class ResearchHypothesis(BaseModel):
    """Testable challenger hypothesis generated from diagnosed failures."""

    hypothesis_id: str
    horizon: HorizonLabel
    target_regime: str
    diagnosis: str
    proposed_change: dict[str, Any] = Field(default_factory=dict)
    rationale: str


def diagnose_matured_failures(
    horizon: HorizonLabel,
    matured_records: list[PredictionOutcomeRecord],
    min_regime_obs: int = 10,
) -> tuple[list[RegimeFailureStats], list[ResearchHypothesis]]:
    """Identify underperforming regimes and emit concrete challenger hypotheses."""
    by_regime: dict[str, list[PredictionOutcomeRecord]] = defaultdict(list)
    for rec in matured_records:
        if rec.matured and rec.reward is not None and rec.brier_score is not None:
            by_regime[rec.regime].append(rec)

    stats_list: list[RegimeFailureStats] = []
    for regime, recs in by_regime.items():
        if len(recs) < min_regime_obs:
            continue
        rewards = np.array([r.reward for r in recs], dtype=float)
        briers = np.array([r.brier_score for r in recs], dtype=float)
        errs_bps = np.array([abs(r.return_error or 0.0) * 1e4 for r in recs], dtype=float)
        probs = np.array([r.pred_prob_up for r in recs], dtype=float)
        actuals = np.array([r.actual_up or 0 for r in recs], dtype=int)
        stats_list.append(
            RegimeFailureStats(
                regime=regime,
                n_obs=len(recs),
                mean_reward=float(np.mean(rewards)),
                mean_brier=float(np.mean(briers)),
                mean_abs_error_bps=float(np.mean(errs_bps)),
                ece_10bin=compute_ece(probs, actuals, n_bins=10),
                failure_rate=float(np.mean(rewards < 0.0)),
            )
        )

    stats_list.sort(key=lambda s: s.mean_reward)
    hypotheses: list[ResearchHypothesis] = []
    for i, st in enumerate(stats_list[:3]):
        if st.mean_reward >= 0.0 and st.ece_10bin < 0.08:
            continue
        if "high_vol" in st.regime:
            hypotheses.append(
                ResearchHypothesis(
                    hypothesis_id=f"{horizon}_hyp_{i:02d}_highvol_reg",
                    horizon=horizon,
                    target_regime=st.regime,
                    diagnosis=(
                        f"Negative reward ({st.mean_reward:.4f}) & ECE={st.ece_10bin:.4f} "
                        f"in high-volatility regime {st.regime} (n={st.n_obs})."
                    ),
                    proposed_change={
                        "model_family": "xgboost",
                        "reg_lambda": 15.0,
                        "max_depth": 2,
                        "failure_boost": 1.5,
                    },
                    rationale=(
                        "Stronger regularization and shallower trees reduce overconfidence "
                        "during volatility spikes."
                    ),
                )
            )
        elif st.ece_10bin >= 0.08:
            hypotheses.append(
                ResearchHypothesis(
                    hypothesis_id=f"{horizon}_hyp_{i:02d}_calib",
                    horizon=horizon,
                    target_regime=st.regime,
                    diagnosis=(
                        f"Miscalibration (ECE={st.ece_10bin:.4f}) in regime {st.regime} "
                        f"(n={st.n_obs})."
                    ),
                    proposed_change={
                        "model_family": "ttm_r2",
                        "freeze_backbone": True,
                        "learning_rate": 5e-5,
                        "failure_boost": 1.25,
                    },
                    rationale=(
                        "Lower-LR head fine-tuning on failure-weighted replay windows "
                        "corrects probability sharpness without forgetting pretrained priors."
                    ),
                )
            )
        else:
            hypotheses.append(
                ResearchHypothesis(
                    hypothesis_id=f"{horizon}_hyp_{i:02d}_recency",
                    horizon=horizon,
                    target_regime=st.regime,
                    diagnosis=(
                        f"Underperformance vs baseline (reward={st.mean_reward:.4f}) "
                        f"in {st.regime} (n={st.n_obs})."
                    ),
                    proposed_change={
                        "model_family": "xgboost",
                        "recency_half_life": 500.0,
                        "learning_rate": 0.03,
                        "n_estimators": 160,
                    },
                    rationale=(
                        "Recency-weighted replay retraining emphasizes the active session "
                        "dynamics and reduces drift lag."
                    ),
                )
            )

    return stats_list, hypotheses
