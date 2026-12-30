"""Game Engine v2 — Strictly proper baseline-relative reward engine & per-horizon ledgers.

Fixes every audit finding from Agents 02 & 05:
- Strictly proper linear scaling: divides by ex-ante trailing benchmark loss L_bar (independent
  of realized outcome y_t), NEVER by single-bar realized loss.
- Zero-free-points identity: reward(drift_climatology_null) == 0.0 on every bar.
- Eliminates discontinuous +10/-10 full-miss cliff bugs.
- Separate immutable ledgers per forecasting horizon (`1d`, `5d`, `20d`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

HORIZON_WEIGHTS: dict[str, dict[str, float]] = {
    "1d": {"bs": 0.35, "ll": 0.25, "huber": 0.20, "pinball": 0.20},
    "5d": {"bs": 0.30, "ll": 0.25, "huber": 0.20, "pinball": 0.25},
    "20d": {"bs": 0.25, "ll": 0.20, "huber": 0.25, "pinball": 0.30},
}

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def multiclass_brier(probs_3: np.ndarray, y_cls: int) -> float:
    """3-class Brier score: sum_c (p_c - 1[c==y])^2."""
    p = np.clip(np.asarray(probs_3, dtype=float), 0.0, 1.0)
    p_sum = float(p.sum())
    if not math.isfinite(p_sum) or p_sum <= 1e-12:
        p = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
    else:
        p = p / p_sum
    target = np.zeros(3, dtype=float)
    target[int(y_cls)] = 1.0
    return float(np.sum((p - target) ** 2))


def multiclass_log_loss(probs_3: np.ndarray, y_cls: int, eps: float = 1e-6) -> float:
    """3-class cross-entropy loss."""
    p = np.clip(np.asarray(probs_3, dtype=float), eps, 1.0 - eps)
    p_sum = float(p.sum())
    if not math.isfinite(p_sum) or p_sum <= 1e-12:
        p = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
    else:
        p = p / p_sum
    pv = float(p[int(y_cls)])
    return float(-math.log(pv if (math.isfinite(pv) and pv > eps) else eps))


def vol_norm_huber(pred_z: float, actual_z: float, delta: float = 1.5) -> float:
    """Huber loss on volatility-normalized excess returns."""
    err = abs(float(actual_z) - float(pred_z))
    if err <= delta:
        return 0.5 * err * err
    return float(delta * (err - 0.5 * delta))


def mean_pinball_z(pred_q_z: np.ndarray, actual_z: float) -> float:
    """Mean pinball loss across Q = (0.10, 0.25, 0.50, 0.75, 0.90) on standardized returns."""
    losses = []
    for q_val, tau in zip(pred_q_z, QUANTILES, strict=True):
        diff = float(actual_z) - float(q_val)
        losses.append(max(tau * diff, (tau - 1.0) * diff))
    return float(np.mean(losses))


def adaptive_ece_3class(probs: np.ndarray, y_cls: np.ndarray) -> float:
    """Adaptive equal-mass ECE on max-class confidence to eliminate 10-bin small-sample bias."""
    n = len(y_cls)
    if n == 0:
        return 0.0
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    conf = np.max(p, axis=1)
    pred_c = np.argmax(p, axis=1)
    acc = (pred_c == y_cls).astype(float)
    n_bins = max(3, min(10, n // 25))
    order = np.argsort(conf)
    splits = np.array_split(order, n_bins)
    ece = 0.0
    for idx in splits:
        if len(idx) == 0:
            continue
        ece += (len(idx) / n) * abs(float(np.mean(acc[idx])) - float(np.mean(conf[idx])))
    return float(ece)


@dataclass
class HorizonLedgerV2:
    """Independent Game Engine v2 ledger for one (model, horizon) pair."""

    agent_name: str
    horizon: str
    # Cold-start ex-ante benchmark expected loss anchors (updated causally after maturity!)
    ex_ante_bs: float = 0.661
    ex_ante_ll: float = 1.090
    ex_ante_huber: float = 0.477
    ex_ante_pinball: float = 0.277

    # Running primary proper-scoring accumulators
    n_obs: int = 0
    cum_xp: float = 0.0
    peak_xp: float = 0.0
    max_dd_xp: float = 0.0
    sum_bs_m: float = 0.0
    sum_bs_b: float = 0.0
    sum_ll_m: float = 0.0
    sum_ll_b: float = 0.0
    sum_huber_m: float = 0.0
    sum_huber_b: float = 0.0
    sum_pin_m: float = 0.0
    sum_pin_b: float = 0.0
    wins_vs_null: int = 0

    # Secondary execution-reality track (kept strictly separate from proper reward!)
    n_active: int = 0
    n_abstain_flat: int = 0
    sum_net_excess_bps: float = 0.0
    sum_gross_excess_bps: float = 0.0
    prev_pos: float = 0.0
    total_turnover: float = 0.0
    xp_history: list[float] = field(default_factory=list)

    def record_step(
        self,
        model_probs_3: np.ndarray,
        model_ret_excess: float,
        model_q_excess: np.ndarray,
        bench_probs_3: np.ndarray,
        bench_ret_excess: float,
        bench_q_excess: np.ndarray,
        actual_ret_excess: float,
        actual_cls: int,
        ex_ante_sigma: float,
        cost_bps_one_way: float = 1.0,
    ) -> float:
        """Score one strictly matured non-overlapping observation."""
        raw_sig = float(ex_ante_sigma)
        sig = max(raw_sig, 1e-4) if math.isfinite(raw_sig) else 1e-2
        z_act = float(actual_ret_excess) / sig
        z_m = float(model_ret_excess) / sig
        z_b = float(bench_ret_excess) / sig
        q_m = np.asarray(model_q_excess, dtype=float) / sig
        q_b = np.asarray(bench_q_excess, dtype=float) / sig

        bs_m = multiclass_brier(model_probs_3, actual_cls)
        bs_b = multiclass_brier(bench_probs_3, actual_cls)
        ll_m = multiclass_log_loss(model_probs_3, actual_cls)
        ll_b = multiclass_log_loss(bench_probs_3, actual_cls)
        hu_m = vol_norm_huber(z_m, z_act)
        hu_b = vol_norm_huber(z_b, z_act)
        pi_m = mean_pinball_z(q_m, z_act)
        pi_b = mean_pinball_z(q_b, z_act)

        w = HORIZON_WEIGHTS[self.horizon]
        # Strictly proper linear reward (ex-ante scaling independent of realized outcome!)
        r_t = (
            w["bs"] * (bs_b - bs_m) / max(self.ex_ante_bs, 1e-4)
            + w["ll"] * (ll_b - ll_m) / max(self.ex_ante_ll, 1e-4)
            + w["huber"] * (hu_b - hu_m) / max(self.ex_ante_huber, 1e-4)
            + w["pinball"] * (pi_b - pi_m) / max(self.ex_ante_pinball, 1e-4)
        )
        xp_delta = 100.0 * float(r_t)

        # Update causal ex-ante benchmark loss EMA AFTER scoring step t
        ema = 0.02
        self.ex_ante_bs = (1.0 - ema) * self.ex_ante_bs + ema * bs_b
        self.ex_ante_ll = (1.0 - ema) * self.ex_ante_ll + ema * ll_b
        self.ex_ante_huber = (1.0 - ema) * self.ex_ante_huber + ema * hu_b
        self.ex_ante_pinball = (1.0 - ema) * self.ex_ante_pinball + ema * pi_b

        self.n_obs += 1
        self.cum_xp += xp_delta
        self.peak_xp = max(self.peak_xp, self.cum_xp)
        self.max_dd_xp = max(self.max_dd_xp, self.peak_xp - self.cum_xp)
        self.xp_history.append(xp_delta)
        self.sum_bs_m += bs_m
        self.sum_bs_b += bs_b
        self.sum_ll_m += ll_m
        self.sum_ll_b += ll_b
        self.sum_huber_m += hu_m
        self.sum_huber_b += hu_b
        self.sum_pin_m += pi_m
        self.sum_pin_b += pi_b
        if r_t > 0.0:
            self.wins_vs_null += 1

        # Secondary execution-reality track (abstain on argmax == flat=1)
        pred_cls = int(np.argmax(model_probs_3))
        pos = 1.0 if pred_cls == 2 else (-1.0 if pred_cls == 0 else 0.0)
        if pos == 0.0:
            self.n_abstain_flat += 1
        else:
            self.n_active += 1
        turnover = abs(pos - self.prev_pos)
        gross_bps = pos * actual_ret_excess * 1e4
        self.sum_gross_excess_bps += gross_bps
        self.sum_net_excess_bps += gross_bps - turnover * cost_bps_one_way
        self.total_turnover += turnover
        self.prev_pos = pos
        return xp_delta

    def summary(self) -> dict[str, Any]:
        if self.n_obs == 0:
            return {"agent_name": self.agent_name, "horizon": self.horizon, "n_obs": 0}
        return {
            "agent_name": self.agent_name,
            "horizon": self.horizon,
            "n_obs": self.n_obs,
            "cum_xp": round(self.cum_xp, 2),
            "mean_xp_per_step": round(self.cum_xp / self.n_obs, 4),
            "xp_max_dd": round(self.max_dd_xp, 2),
            "brier_skill": round(1.0 - self.sum_bs_m / max(self.sum_bs_b, 1e-12), 6),
            "logloss_skill": round(1.0 - self.sum_ll_m / max(self.sum_ll_b, 1e-12), 6),
            "huber_skill": round(1.0 - self.sum_huber_m / max(self.sum_huber_b, 1e-12), 6),
            "pinball_skill": round(1.0 - self.sum_pin_m / max(self.sum_pin_b, 1e-12), 6),
            "win_rate_vs_null": round(self.wins_vs_null / self.n_obs, 4),
            "n_active": self.n_active,
            "n_abstain_flat": self.n_abstain_flat,
            "net_excess_bps_total": round(self.sum_net_excess_bps, 2),
            "total_turnover": round(self.total_turnover, 1),
        }
