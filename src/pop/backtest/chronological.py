"""Strict chronological train/validation/test splitting and backtest evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from pop.config import BacktestConfig, SplitConfig


@dataclass(frozen=True)
class ChronologicalSplits:
    """Non-overlapping chronological splits with embargo gaps."""

    train: pl.DataFrame
    val: pl.DataFrame
    test: pl.DataFrame
    train_range: tuple[datetime, datetime]
    val_range: tuple[datetime, datetime]
    test_range: tuple[datetime, datetime]
    embargo_bars: int


class EvaluationMetrics(BaseModel):
    """Out-of-sample probabilistic and economic diagnostic metrics."""

    split_name: str
    n_obs: int
    base_rate_up: float
    brier_score: float
    brier_skill_score: float
    log_loss_val: float
    roc_auc: float | None
    pearson_ic: float | None
    spearman_ic: float | None
    rmse_bps: float | None
    n_non_overlapping_trades: int
    gross_mean_bps_per_trade: float
    net_mean_bps_per_trade: float
    net_total_bps: float
    net_sharpe_ann: float
    max_drawdown_bps: float
    hit_rate: float | None


def split_chronological(
    df: pl.DataFrame,
    split_config: SplitConfig | None = None,
) -> ChronologicalSplits:
    """Split DataFrame strictly by time with embargo gaps between partitions."""
    cfg = split_config or SplitConfig()
    cfg.validate_fractions()

    ordered = df.sort("timestamp")
    n = ordered.height
    emb = cfg.embargo_bars
    if n < 3 * (emb + 10):
        raise ValueError(f"Insufficient rows ({n}) for chronological split with embargo={emb}.")

    train_end = int(n * cfg.train_frac)
    val_start = train_end + emb
    val_end = val_start + int(n * cfg.val_frac)
    test_start = val_end + emb

    if test_start >= n:
        raise ValueError("Embargo and split fractions leave no rows for test set.")

    train = ordered.slice(0, train_end)
    val = ordered.slice(val_start, val_end - val_start)
    test = ordered.slice(test_start, n - test_start)

    # Strict temporal ordering invariant
    if train["timestamp"].max() >= val["timestamp"].min():
        raise AssertionError("Temporal leakage detected between train and val.")
    if val["timestamp"].max() >= test["timestamp"].min():
        raise AssertionError("Temporal leakage detected between val and test.")

    return ChronologicalSplits(
        train=train,
        val=val,
        test=test,
        train_range=(train["timestamp"].min(), train["timestamp"].max()),
        val_range=(val["timestamp"].min(), val["timestamp"].max()),
        test_range=(test["timestamp"].min(), test["timestamp"].max()),
        embargo_bars=emb,
    )


def evaluate_predictions(
    split_name: str,
    y_true_ret: np.ndarray,
    y_true_up: np.ndarray,
    pred_prob_up: np.ndarray,
    pred_ret: np.ndarray | None = None,
    backtest_config: BacktestConfig | None = None,
    prob_threshold: float = 0.02,
) -> EvaluationMetrics:
    """Evaluate probabilistic forecasts and non-overlapping cost-adjusted returns."""
    cfg = backtest_config or BacktestConfig()
    n = len(y_true_up)
    if n == 0:
        raise ValueError("Cannot evaluate on empty array.")

    probs = np.clip(pred_prob_up.astype(float), 1e-6, 1.0 - 1e-6)
    y_up = y_true_up.astype(int)
    y_ret_bps = y_true_ret.astype(float) * 1e4

    base_rate = float(np.mean(y_up))
    brier = float(brier_score_loss(y_up, probs))
    brier_clim = base_rate * (1.0 - base_rate)
    bss = 1.0 - (brier / brier_clim) if brier_clim > 1e-12 else 0.0
    ll = float(log_loss(y_up, probs, labels=[0, 1]))

    auc: float | None = None
    if len(np.unique(y_up)) == 2:
        auc = float(roc_auc_score(y_up, probs))

    # Information coefficient
    signal = pred_ret if pred_ret is not None else (probs - 0.5)
    p_ic: float | None = None
    s_ic: float | None = None
    if np.std(signal) > 1e-12 and np.std(y_ret_bps) > 1e-12:
        p_ic = float(pearsonr(signal, y_ret_bps).statistic)
        s_ic = float(spearmanr(signal, y_ret_bps).statistic)

    rmse_bps: float | None = None
    if pred_ret is not None:
        rmse_bps = float(np.sqrt(np.mean((pred_ret * 1e4 - y_ret_bps) ** 2)))

    # Non-overlapping horizon evaluation (every horizon_bars) to avoid overlapping return inflation
    step = max(1, cfg.horizon_bars)
    idx = np.arange(0, n, step)
    sub_probs = probs[idx]
    sub_ret_bps = y_ret_bps[idx]

    positions = np.where(
        sub_probs > 0.5 + prob_threshold,
        1.0,
        np.where(sub_probs < 0.5 - prob_threshold, -1.0, 0.0),
    )

    gross_bps = positions * sub_ret_bps
    prev_pos = np.concatenate([[0.0], positions[:-1]])
    turnover = np.abs(positions - prev_pos)
    # Slippage in bps approximated using a conservative 1 bp + cost_bps_one_way
    cost_bps = turnover * cfg.cost_bps_one_way
    net_bps = gross_bps - cost_bps

    active_mask = positions != 0.0
    n_trades = int(np.sum(active_mask))
    hit_rate: float | None = None
    if n_trades > 0:
        hit_rate = float(np.mean(gross_bps[active_mask] > 0.0))

    gross_mean = float(np.mean(gross_bps)) if len(gross_bps) > 0 else 0.0
    net_mean = float(np.mean(net_bps)) if len(net_bps) > 0 else 0.0
    net_total = float(np.sum(net_bps))

    # Annualized Sharpe over non-overlapping horizon steps
    periods_per_year = cfg.annualization_bars / step
    net_std = float(np.std(net_bps, ddof=1)) if len(net_bps) > 1 else 0.0
    sharpe = (net_mean / net_std) * math.sqrt(periods_per_year) if net_std > 1e-12 else 0.0

    cum_net = np.cumsum(net_bps)
    running_max = np.maximum.accumulate(np.concatenate([[0.0], cum_net]))[1:]
    max_dd = float(np.max(running_max - cum_net)) if len(cum_net) > 0 else 0.0

    return EvaluationMetrics(
        split_name=split_name,
        n_obs=n,
        base_rate_up=round(base_rate, 6),
        brier_score=round(brier, 6),
        brier_skill_score=round(bss, 6),
        log_loss_val=round(ll, 6),
        roc_auc=round(auc, 6) if auc is not None else None,
        pearson_ic=round(p_ic, 6) if p_ic is not None else None,
        spearman_ic=round(s_ic, 6) if s_ic is not None else None,
        rmse_bps=round(rmse_bps, 4) if rmse_bps is not None else None,
        n_non_overlapping_trades=n_trades,
        gross_mean_bps_per_trade=round(gross_mean, 4),
        net_mean_bps_per_trade=round(net_mean, 4),
        net_total_bps=round(net_total, 4),
        net_sharpe_ann=round(sharpe, 4),
        max_drawdown_bps=round(max_dd, 4),
        hit_rate=round(hit_rate, 6) if hit_rate is not None else None,
    )
