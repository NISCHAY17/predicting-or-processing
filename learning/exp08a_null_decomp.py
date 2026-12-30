"""Exp 08a — Strict Null Decomposition (HAR+CQR Null vs Trailing-Vol Null) + 4-Policy Audit + Live Briefing.

Directly answers the #1 referee question on Exp 06 (`+1,794 XP` on `1d`, `+295 XP` on `5d`):
How much of the proper-scoring gain came from causal `HAR-RV + CQR` volatility forecasting
versus genuine ML directional/feature skill?

Computes BOTH:
1. `vs_trail_null`: exact apples-to-apples comparison to Exp 04/05/06 (`HistoricalDriftNull`
   with constant empirical quantiles & trailing simple volatility).
2. `vs_har_cqr_null`: `HistoricalDriftNull` equipped with the EXACT same causal in-fold
   `HAR-RV` volatility scaling and Split-Conformalized Quantile Regression (`CQR`) offsets!

Also decomposes Game Engine v2 XP into `(xp_bs, xp_ll, xp_huber, xp_pinball)` summing
exactly to `cum_xp`, records year-by-year (`2015–2026`) and regime metrics, produces
publication-grade charts in GCS, and emits live unmatured forward-looking briefings as of
the very last available row in Feature Store v3.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from cloud.gcs_store import GCSStore
from learning.champion_challenger import _paired_block_bootstrap_p_value
from learning.exp05_smarter_runner import _impute_fit_transform, _rf
from learning.exp06_models import (
    CatBoostMultiHead,
    DiscountedPrequentialHedge,
    HARVolForecaster,
    TwoRegimeSoftMoE,
    apply_cqr_calibration,
    apply_dirichlet_diagonal_cal,
    fit_cqr_offsets,
    fit_dirichlet_diagonal_cal,
    fit_return_shrinkage_alpha,
    train_and_predict_patchtst,
)
from learning.exp06_runner import _calibrate_member, _prepare_v3_features
from learning.game_engine_v2 import (
    HORIZON_WEIGHTS,
    QUANTILES,
    adaptive_ece_3class,
    mean_pinball_z,
    multiclass_brier,
    multiclass_log_loss,
    vol_norm_huber,
)
from learning.multi_horizon_models import (
    HistoricalDriftNull,
    MultiHorizonOutput,
    ensure_non_crossing,
    log_return_to_price_scenarios,
)
from learning.smarter_models import (
    LGBMMultiHeadV2,
    XGBMultiHeadV2,
    fit_simplex_ensemble_weights,
    make_exp_decay_weights,
    train_and_predict_resmlp_v2,
)

FULL_POLICIES: tuple[str, ...] = ("rolling_15y", "exp_decay_5y")
FAST_POLICIES: tuple[str, ...] = ("expanding", "rolling_10y")
ALL_POLICIES: tuple[str, ...] = ("expanding", "rolling_10y", "rolling_15y", "exp_decay_5y")


@dataclass
class DecompLedger:
    """Strictly proper Game Engine v2 ledger tracking exact per-component XP decomposition."""

    agent_name: str
    horizon: str
    bench_name: str
    ex_ante_bs: float = 0.661
    ex_ante_ll: float = 1.090
    ex_ante_huber: float = 0.477
    ex_ante_pinball: float = 0.277

    n_obs: int = 0
    cum_xp: float = 0.0
    xp_bs: float = 0.0
    xp_ll: float = 0.0
    xp_huber: float = 0.0
    xp_pinball: float = 0.0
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
    wins_vs_bench: int = 0
    n_active: int = 0
    n_abstain_flat: int = 0
    sum_net_excess_bps: float = 0.0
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
        d_bs = 100.0 * w["bs"] * (bs_b - bs_m) / max(self.ex_ante_bs, 1e-4)
        d_ll = 100.0 * w["ll"] * (ll_b - ll_m) / max(self.ex_ante_ll, 1e-4)
        d_hu = 100.0 * w["huber"] * (hu_b - hu_m) / max(self.ex_ante_huber, 1e-4)
        d_pi = 100.0 * w["pinball"] * (pi_b - pi_m) / max(self.ex_ante_pinball, 1e-4)
        xp_delta = float(d_bs + d_ll + d_hu + d_pi)

        ema = 0.02
        self.ex_ante_bs = (1.0 - ema) * self.ex_ante_bs + ema * bs_b
        self.ex_ante_ll = (1.0 - ema) * self.ex_ante_ll + ema * ll_b
        self.ex_ante_huber = (1.0 - ema) * self.ex_ante_huber + ema * hu_b
        self.ex_ante_pinball = (1.0 - ema) * self.ex_ante_pinball + ema * pi_b

        self.n_obs += 1
        self.xp_bs += float(d_bs)
        self.xp_ll += float(d_ll)
        self.xp_huber += float(d_hu)
        self.xp_pinball += float(d_pi)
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
        if xp_delta > 0.0:
            self.wins_vs_bench += 1

        pred_cls = int(np.argmax(model_probs_3))
        pos = 1.0 if pred_cls == 2 else (-1.0 if pred_cls == 0 else 0.0)
        if pos == 0.0:
            self.n_abstain_flat += 1
        else:
            self.n_active += 1
        turnover = abs(pos - self.prev_pos)
        self.sum_net_excess_bps += pos * actual_ret_excess * 1e4 - turnover * cost_bps_one_way
        self.total_turnover += turnover
        self.prev_pos = pos
        return xp_delta

    def summary(self) -> dict[str, Any]:
        if self.n_obs == 0:
            return {"agent_name": self.agent_name, "horizon": self.horizon, "bench": self.bench_name, "n_obs": 0}
        return {
            "agent_name": self.agent_name,
            "horizon": self.horizon,
            "bench": self.bench_name,
            "n_obs": self.n_obs,
            "cum_xp": round(self.cum_xp, 2),
            "xp_bs": round(self.xp_bs, 2),
            "xp_ll": round(self.xp_ll, 2),
            "xp_huber": round(self.xp_huber, 2),
            "xp_pinball": round(self.xp_pinball, 2),
            "xp_max_dd": round(self.max_dd_xp, 2),
            "brier_skill": round(1.0 - self.sum_bs_m / max(self.sum_bs_b, 1e-12), 6),
            "logloss_skill": round(1.0 - self.sum_ll_m / max(self.sum_ll_b, 1e-12), 6),
            "huber_skill": round(1.0 - self.sum_huber_m / max(self.sum_huber_b, 1e-12), 6),
            "pinball_skill": round(1.0 - self.sum_pin_m / max(self.sum_pin_b, 1e-12), 6),
            "win_rate": round(self.wins_vs_bench / self.n_obs, 4),
            "n_active": self.n_active,
            "n_abstain_flat": self.n_abstain_flat,
            "net_excess_bps_total": round(self.sum_net_excess_bps, 2),
            "total_turnover": round(self.total_turnover, 1),
        }


def build_har_cqr_drift_null(
    drift: HistoricalDriftNull,
    ye_fit: np.ndarray,
    s_fit: np.ndarray,
    ye_val: np.ndarray,
    s_val: np.ndarray,
    s_te: np.ndarray,
    s_val_led: np.ndarray,
    s_te_led: np.ndarray,
) -> tuple[MultiHorizonOutput, MultiHorizonOutput]:
    """Equip `HistoricalDriftNull` with the EXACT same causal HAR-RV + CQR intervals."""
    sf_c = np.maximum(np.nan_to_num(s_fit, nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4)
    sv_c = np.maximum(np.nan_to_num(s_val, nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4)
    st_c = np.maximum(np.nan_to_num(s_te, nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4)

    z_fit = np.clip(np.nan_to_num(ye_fit, nan=0.0) / sf_c, -6.0, 6.0)
    z_fit = z_fit[np.isfinite(z_fit)]
    q_z_emp = np.quantile(z_fit, QUANTILES).astype(float) if len(z_fit) >= 10 else np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816])

    raw_qv = np.outer(sv_c, q_z_emp)
    raw_qt = np.outer(st_c, q_z_emp)
    offs = fit_cqr_offsets(raw_qv, ye_val, sv_c)
    qv_cal = apply_cqr_calibration(raw_qv, sv_c, offs)
    qt_cal = apply_cqr_calibration(raw_qt, st_c, offs)

    base_v = drift.predict(len(s_val), s_val_led)
    base_t = drift.predict(len(s_te), s_te_led)
    return (
        MultiHorizonOutput(base_v.probs_3, base_v.pred_ret_excess, qv_cal, sv_c),
        MultiHorizonOutput(base_t.probs_3, base_t.pred_ret_excess, qt_cal, st_c),
    )


def _save_fig_gcs(fig: plt.Figure, gcs: GCSStore, filename: str) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    uri = gcs.report_uri(f"figures/{filename}")
    gcs.write_bytes(uri, buf.getvalue(), content_type="image/png")
    return uri


def _fit_live_briefing(
    work: pd.DataFrame,
    feat_cols: list[str],
    har_cols: list[str],
    h: int,
) -> dict[str, Any]:
    """Fit ensemble on ALL matured purged rows and emit true forward-looking live forecast."""
    mat_idx = np.where(
        work["_r_exc_h"].notna()
        & work["_y_cls_h"].notna()
        & work["_sig_h"].notna()
        & work["rvol_10d_bps"].notna()
    )[0]
    if len(mat_idx) < 500 or len(work) == 0:
        return {}
    live_idx = np.array([len(work) - 1], dtype=int)
    tr_purged = mat_idx[:-h] if len(mat_idx) > h else mat_idx
    # Use rolling 15y (~3,780 trading days) to match top-performing Exp 06 policy
    tr_win = tr_purged[-3780:]
    sp = int(len(tr_win) * 0.80)
    fit_idx = tr_win[: max(1, sp - h)]
    val_idx = tr_win[sp:]
    if len(fit_idx) < 250 or len(val_idx) < 40:
        return {}

    X_all_raw = work[feat_cols].to_numpy(dtype=float)
    X_har_all = work[har_cols].to_numpy(dtype=float) if har_cols else np.zeros((len(work), 1), dtype=float)
    y_har_all = work["_target_har_log_rv"].to_numpy(dtype=float)

    Xf, Xv = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[val_idx])
    _, Xl = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[live_idx])
    ycf = work.iloc[fit_idx]["_y_cls_h"].to_numpy(dtype=int)
    ycv = work.iloc[val_idx]["_y_cls_h"].to_numpy(dtype=int)
    yef = work.iloc[fit_idx]["_r_exc_h"].to_numpy(dtype=float)
    yev = work.iloc[val_idx]["_r_exc_h"].to_numpy(dtype=float)
    sv_led = work.iloc[val_idx]["_sig_h"].to_numpy(dtype=float)
    sl_led = np.array([float(work.iloc[live_idx[0]]["_sig_h"]) if np.isfinite(work.iloc[live_idx[0]]["_sig_h"]) else float(sv_led[-1])])

    har = HARVolForecaster(alpha=20.0).fit(X_har_all[fit_idx], y_har_all[fit_idx])
    sf = har.predict_sigma(X_har_all[fit_idx], h)
    sv = har.predict_sigma(X_har_all[val_idx], h)
    sl = har.predict_sigma(X_har_all[live_idx], h)
    hs = max(float(np.nanmedian(sf)) if np.any(np.isfinite(sf)) else 1e-2, 1e-4)

    drift = HistoricalDriftNull().fit(np.concatenate([ycf, ycv]), np.concatenate([yef, yev]))
    nv, nl = drift.predict(len(val_idx), sv_led), drift.predict(1, sl_led)

    xm = XGBMultiHeadV2(hs, 4200 + h, 2).fit(Xf, ycf, yef, Xv, ycv, yev)
    xpv, _, _, xpl, xml, xql = _calibrate_member(xm.predict(Xv), xm.predict(Xl), nv, nl, ycv, yev, sv, sl)
    gm = LGBMMultiHeadV2(hs, 4200 + h, 2).fit(Xf, ycf, yef)
    lpv, _, _, lpl, lml, lql = _calibrate_member(gm.predict(Xv), gm.predict(Xl), nv, nl, ycv, yev, sv, sl)
    cm = CatBoostMultiHead(hs, 4200 + h, 2).fit(Xf, ycf, yef)
    cpv, _, _, cpl, cml, cql = _calibrate_member(cm.predict(Xv), cm.predict(Xl), nv, nl, ycv, yev, sv, sl)

    w = fit_simplex_ensemble_weights([nv.probs_3, xpv, lpv, cpv], ycv, l2_to_uniform=0.02)
    ep = np.tensordot(w, np.stack([nl.probs_3, xpl, lpl, cpl], 0), (0, 0))[0]
    em = float(np.dot(w, [float(nl.pred_ret_excess[0]), float(xml[0]), float(lml[0]), float(cml[0])]))
    eq = ensure_non_crossing(np.tensordot(w, np.stack([nl.quantiles_excess, xql, lql, cql], 0), (0, 0)))[0]

    lr = work.iloc[int(live_idx[0])]
    p_ref = float(lr["close"])
    mu_trail = float(lr["_mu_trail_h"]) if np.isfinite(lr["_mu_trail_h"]) else 0.0
    mu_tot = mu_trail + em
    q_tot = eq + mu_trail
    return {
        "horizon": f"{h}d",
        "as_of_date": str(lr["date"].date()),
        "last_matured_date": str(work.iloc[int(mat_idx[-1])]["date"].date()),
        "status": "LIVE_UNMATURED_FORECAST",
        "model_source": "rolling_15y_live_gbdt_ensemble_cqr",
        "weights": {"null": _rf(float(w[0]), 4), "xgb": _rf(float(w[1]), 4), "lgb": _rf(float(w[2]), 4), "cat": _rf(float(w[3]), 4)},
        "probs": {"down": _rf(float(ep[0]), 4), "flat": _rf(float(ep[1]), 4), "up": _rf(float(ep[2]), 4)},
        "expected_log_return": _rf(mu_tot, 6),
        "har_sigma_h": _rf(float(sl[0]), 6),
        "price_scenarios": {k: _rf(v, 2) for k, v in log_return_to_price_scenarios(p_ref, mu_tot, float(sl[0]), q_tot).items()},
    }


def _run_horizon_exp08a(
    df: pd.DataFrame,
    h: int,
    gcs: GCSStore,
    run_tag: str,
) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, list[str]], dict[str, dict[int, float]]]:
    work, feat_cols = _prepare_v3_features(df, h)
    valid = work.dropna(subset=["_r_exc_h", "_y_cls_h", "_sig_h", "rvol_10d_bps"]).reset_index(drop=True)
    years = sorted(int(y) for y in valid["year"].unique())
    eval_years = [y for y in years if y >= 2015]
    h_label = f"{h}d"
    X_all_raw = valid[feat_cols].to_numpy(dtype=float)

    har_cols = [c for c in ("har_log_bv_d", "har_log_bv_w", "har_log_bv_m", "m5j_log_jump", "fred_gvz") if c in valid.columns]
    X_har_all = valid[har_cols].to_numpy(dtype=float) if har_cols else np.zeros((len(valid), 1), dtype=float)
    y_har_all = valid["_target_har_log_rv"].to_numpy(dtype=float)

    trail_led: dict[str, DecompLedger] = {}
    har_led: dict[str, DecompLedger] = {}
    xp_har_ser: dict[str, list[float]] = {}
    xp_trail_ser: dict[str, list[float]] = {}
    dt_ser: dict[str, list[str]] = {}
    p_cache: dict[str, list[np.ndarray]] = {}
    y_cache: dict[str, list[int]] = {}
    picp80: dict[str, list[float]] = {}
    picp50: dict[str, list[float]] = {}
    yr_har_xp: dict[str, dict[int, float]] = {}
    reg_stats: dict[str, dict[str, dict[str, float]]] = {}
    neural_changed, neural_total = 0, 0

    for pol in ALL_POLICIES:
        is_full = pol in FULL_POLICIES
        m_names = (
            ("historical_drift_null", "har_cqr_drift_null", "xgb_v2_cal_cqr", "lgbm_v2_cal_cqr", "catboost_cal_cqr", "resmlp_v2_dir_cqr", "patchtst_dir_cqr", "val_stacked_ensemble", "two_regime_soft_moe", "discounted_hedge_meta")
            if is_full
            else ("historical_drift_null", "har_cqr_drift_null", "xgb_v2_cal_cqr", "lgbm_v2_cal_cqr", "catboost_cal_cqr", "val_stacked_ensemble", "two_regime_soft_moe", "discounted_hedge_meta")
        )
        n_mem = 6 if is_full else 4
        for m in m_names:
            k = f"{pol}__{m}"
            trail_led[k] = DecompLedger(k, h_label, "trail_null")
            har_led[k] = DecompLedger(k, h_label, "har_cqr_null")
            xp_har_ser[k], xp_trail_ser[k], dt_ser[k] = [], [], []
            p_cache[k], y_cache[k], picp80[k], picp50[k] = [], [], [], []
            yr_har_xp[k] = {}

        hedge = DiscountedPrequentialHedge(n_models=n_mem, eta=0.35, zeta=0.985)
        reg_vol: dict[str, list[float]] = {"low": [], "mid": [], "high": []}
        reg_ry: dict[str, list[float]] = {"falling_ry": [], "rising_ry": []}

        for ty in eval_years:
            yr_arr = valid["year"].to_numpy()
            if pol in ("expanding", "exp_decay_5y"):
                tr_full_idx = np.where(yr_arr < ty)[0]
            elif pol == "rolling_10y":
                tr_full_idx = np.where((yr_arr >= ty - 10) & (yr_arr < ty))[0]
            else:
                tr_full_idx = np.where((yr_arr >= ty - 15) & (yr_arr < ty))[0]
            te_idx = np.where(yr_arr == ty)[0]
            if len(tr_full_idx) < 400 or len(te_idx) < h:
                continue

            tr_purged = tr_full_idx[:-h]
            sp = int(len(tr_purged) * 0.80)
            fit_idx, val_idx, step_te = tr_purged[: sp - h], tr_purged[sp:], te_idx[::h]
            if len(fit_idx) < 250 or len(val_idx) < 40 or len(step_te) < 1:
                continue

            X_fit, X_val = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[val_idx])
            _, X_te = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[step_te])
            yc_fit = valid.iloc[fit_idx]["_y_cls_h"].to_numpy(dtype=int)
            yc_val = valid.iloc[val_idx]["_y_cls_h"].to_numpy(dtype=int)
            yc_te = valid.iloc[step_te]["_y_cls_h"].to_numpy(dtype=int)
            ye_fit = valid.iloc[fit_idx]["_r_exc_h"].to_numpy(dtype=float)
            ye_val = valid.iloc[val_idx]["_r_exc_h"].to_numpy(dtype=float)
            ye_te = valid.iloc[step_te]["_r_exc_h"].to_numpy(dtype=float)
            s_val_led = valid.iloc[val_idx]["_sig_h"].to_numpy(dtype=float)
            s_te_led = valid.iloc[step_te]["_sig_h"].to_numpy(dtype=float)

            har = HARVolForecaster(alpha=20.0).fit(X_har_all[fit_idx], y_har_all[fit_idx])
            s_fit = har.predict_sigma(X_har_all[fit_idx], h)
            s_val = har.predict_sigma(X_har_all[val_idx], h)
            s_te = har.predict_sigma(X_har_all[step_te], h)
            h_scale = max(float(np.nanmedian(s_fit)) if np.any(np.isfinite(s_fit)) else 1e-2, 1e-4)
            sw_fit = make_exp_decay_weights(len(fit_idx), 1260.0 if pol == "exp_decay_5y" else None)

            drift = HistoricalDriftNull().fit(np.concatenate([yc_fit, yc_val]), np.concatenate([ye_fit, ye_val]))
            n_val = drift.predict(len(val_idx), s_val_led)
            n_te = drift.predict(len(step_te), s_te_led)
            hn_val, hn_te = build_har_cqr_drift_null(drift, ye_fit, s_fit, ye_val, s_val, s_te, s_val_led, s_te_led)

            xgb_m = XGBMultiHeadV2(horizon_scale=h_scale, seed=42 + ty, n_seeds=2).fit(X_fit, yc_fit, ye_fit, X_val, yc_val, ye_val, sample_weight=sw_fit)
            xp_v, _, _, xp_t, xm_t, xq_t = _calibrate_member(xgb_m.predict(X_val), xgb_m.predict(X_te), n_val, n_te, yc_val, ye_val, s_val, s_te)

            lgb_m = LGBMMultiHeadV2(horizon_scale=h_scale, seed=42 + ty, n_seeds=2).fit(X_fit, yc_fit, ye_fit, sample_weight=sw_fit)
            lp_v, _, _, lp_t, lm_t, lq_t = _calibrate_member(lgb_m.predict(X_val), lgb_m.predict(X_te), n_val, n_te, yc_val, ye_val, s_val, s_te)

            cat_m = CatBoostMultiHead(horizon_scale=h_scale, seed=42 + ty, n_seeds=2).fit(X_fit, yc_fit, ye_fit, sample_weight=sw_fit)
            cp_v, _, _, cp_t, cm_t, cq_t = _calibrate_member(cat_m.predict(X_val), cat_m.predict(X_te), n_val, n_te, yc_val, ye_val, s_val, s_te)

            mem_val_p = [hn_val.probs_3, xp_v, lp_v, cp_v]
            mem_te_p = [hn_te.probs_3, xp_t, lp_t, cp_t]
            mem_te_m = [hn_te.pred_ret_excess, xm_t, lm_t, cm_t]
            mem_te_q = [hn_te.quantiles_excess, xq_t, lq_t, cq_t]

            pack: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
                "historical_drift_null": (n_te.probs_3, n_te.pred_ret_excess, n_te.quantiles_excess),
                "har_cqr_drift_null": (hn_te.probs_3, hn_te.pred_ret_excess, hn_te.quantiles_excess),
                "xgb_v2_cal_cqr": (xp_t, xm_t, xq_t),
                "lgbm_v2_cal_cqr": (lp_t, lm_t, lq_t),
                "catboost_cal_cqr": (cp_t, cm_t, cq_t),
            }

            if is_full:
                _, X_all_imp = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw)
                mv_o, mt_o, m_info = train_and_predict_resmlp_v2(
                    X_fit, yc_fit, ye_fit, s_fit, X_val, yc_val, ye_val, s_val, X_te, s_te,
                    sample_weight=sw_fit, epochs=16, seed=42 + ty, n_seeds=2,
                )
                neural_total += 1
                neural_changed += int(bool(m_info["weights_changed"]))
                mp_v, _, _, mp_t, mm_t, mq_t = _calibrate_member(mv_o, mt_o, n_val, n_te, yc_val, ye_val, s_val, s_te, use_dirichlet=True)

                tv_raw, tt_raw, vp_va, vp_te, t_info = train_and_predict_patchtst(
                    X_all_imp, fit_idx, yc_fit, ye_fit, s_fit, val_idx, yc_val, ye_val, s_val, step_te, s_te,
                    sample_weight=sw_fit, seq_len=30, epochs=14, seed=42 + ty,
                )
                neural_total += 1
                neural_changed += int(bool(t_info["weights_changed"]))
                tp_v, tp_t, tm_t, tq_t = n_val.probs_3.copy(), n_te.probs_3.copy(), n_te.pred_ret_excess.copy(), n_te.quantiles_excess.copy()
                if len(vp_va) > 0 and len(tv_raw.probs_3) > 0:
                    dp_t = fit_dirichlet_diagonal_cal(tv_raw.probs_3, n_val.probs_3[vp_va], yc_val[vp_va], l2_penalty=0.08)
                    a_t = fit_return_shrinkage_alpha(tv_raw.pred_ret_excess, n_val.pred_ret_excess[vp_va], ye_val[vp_va], s_val[vp_va])
                    off_t = fit_cqr_offsets(tv_raw.quantiles_excess, ye_val[vp_va], s_val[vp_va])
                    tp_v[vp_va] = apply_dirichlet_diagonal_cal(tv_raw.probs_3, n_val.probs_3[vp_va], dp_t)
                    if len(vp_te) > 0:
                        tp_t[vp_te] = apply_dirichlet_diagonal_cal(tt_raw.probs_3, n_te.probs_3[vp_te], dp_t)
                        tm_t[vp_te] = n_te.pred_ret_excess[vp_te] + a_t * (tt_raw.pred_ret_excess - n_te.pred_ret_excess[vp_te])
                        tq_t[vp_te] = apply_cqr_calibration(tt_raw.quantiles_excess, s_te[vp_te], off_t)

                mem_val_p.extend([mp_v, tp_v])
                mem_te_p.extend([mp_t, tp_t])
                mem_te_m.extend([mm_t, tm_t])
                mem_te_q.extend([mq_t, tq_t])
                pack["resmlp_v2_dir_cqr"] = (mp_t, mm_t, mq_t)
                pack["patchtst_dir_cqr"] = (tp_t, tm_t, tq_t)

            w_ens = fit_simplex_ensemble_weights(mem_val_p, yc_val, l2_to_uniform=0.02)
            ens_p = np.tensordot(w_ens, np.stack(mem_te_p, 0), (0, 0))
            ens_m = np.tensordot(w_ens, np.stack(mem_te_m, 0), (0, 0))
            ens_q = ensure_non_crossing(np.tensordot(w_ens, np.stack(mem_te_q, 0), (0, 0)))

            ac_v = valid.iloc[val_idx]["abs_corr_au_ry_60"].fillna(0.0).to_numpy(float) if "abs_corr_au_ry_60" in valid.columns else np.zeros(len(val_idx))
            ac_t = valid.iloc[step_te]["abs_corr_au_ry_60"].fillna(0.0).to_numpy(float) if "abs_corr_au_ry_60" in valid.columns else np.zeros(len(step_te))
            moe = TwoRegimeSoftMoE(0.10).fit(mem_val_p, np.column_stack([np.log(np.maximum(s_val, 1e-4)), ac_v]), yc_val, w_ens)
            moe_p = moe.predict(mem_te_p, np.column_stack([np.log(np.maximum(s_te, 1e-4)), ac_t]))
            moe_m = moe.predict_scalar(mem_te_m, np.column_stack([np.log(np.maximum(s_te, 1e-4)), ac_t]))
            moe_q = ensure_non_crossing(moe.predict_scalar(mem_te_q, np.column_stack([np.log(np.maximum(s_te, 1e-4)), ac_t])))

            hpl, hml, hql = [], [], []
            for j in range(len(step_te)):
                rp = [a[j] for a in mem_te_p]
                hpl.append(hedge.combine(rp))
                hml.append(float(np.dot(hedge.weights, [a[j] for a in mem_te_m])))
                hql.append(np.tensordot(hedge.weights, np.stack([a[j] for a in mem_te_q], 0), (0, 0)))
                hedge.update(rp, int(yc_te[j]))
            pack["val_stacked_ensemble"] = (ens_p, ens_m, ens_q)
            pack["two_regime_soft_moe"] = (moe_p, moe_m, moe_q)
            pack["discounted_hedge_meta"] = (np.asarray(hpl), np.asarray(hml), ensure_non_crossing(np.asarray(hql)))

            # Trailing causal vol terciles (strictly from fit_idx!) for regime breakdown
            rv_fit = valid.iloc[fit_idx]["rvol_10d_bps"].to_numpy(float)
            rv_q33, rv_q67 = np.nanquantile(rv_fit, [1 / 3, 2 / 3])

            for m_name, (pm, mm, qm) in pack.items():
                key = f"{pol}__{m_name}"
                mm_s = np.nan_to_num(mm, nan=0.0, posinf=0.0, neginf=0.0)
                qm_s = ensure_non_crossing(np.nan_to_num(qm, nan=0.0, posinf=0.0, neginf=0.0))
                b_har = har_led[key].cum_xp
                for j in range(len(step_te)):
                    xt = trail_led[key].record_step(
                        pm[j], float(mm_s[j]), qm_s[j],
                        n_te.probs_3[j], float(n_te.pred_ret_excess[j]), n_te.quantiles_excess[j],
                        float(ye_te[j]), int(yc_te[j]), float(s_te_led[j]),
                    )
                    xh = har_led[key].record_step(
                        pm[j], float(mm_s[j]), qm_s[j],
                        hn_te.probs_3[j], float(hn_te.pred_ret_excess[j]), hn_te.quantiles_excess[j],
                        float(ye_te[j]), int(yc_te[j]), float(s_te_led[j]),
                    )
                    xp_trail_ser[key].append(float(xt))
                    xp_har_ser[key].append(float(xh))
                    dt_ser[key].append(str(valid.iloc[step_te[j]]["date"].date()))
                    p_cache[key].append(pm[j])
                    y_cache[key].append(int(yc_te[j]))
                    picp80[key].append(float(qm_s[j, 0] <= ye_te[j] <= qm_s[j, 4]))
                    picp50[key].append(float(qm_s[j, 1] <= ye_te[j] <= qm_s[j, 3]))
                    if m_name == "discounted_hedge_meta":
                        rvj = float(valid.iloc[step_te[j]]["rvol_10d_bps"])
                        vb = "low" if rvj <= rv_q33 else ("high" if rvj >= rv_q67 else "mid")
                        reg_vol[vb].append(float(xh))
                        ry_chg = valid.iloc[step_te[j]].get("real_yield_chg_20d", np.nan)
                        if pd.notna(ry_chg):
                            reg_ry["rising_ry" if float(ry_chg) > 0 else "falling_ry"].append(float(xh))
                yr_har_xp[key][ty] = round(har_led[key].cum_xp - b_har, 2)

            hk = f"{pol}__discounted_hedge_meta"
            print(
                f"[EXP08A | {h_label} | {pol} | {ty}] "
                f"har_null_vs_trail={yr_har_xp[f'{pol}__har_cqr_drift_null'][ty]:+.1f} | "
                f"hedge_vs_har={yr_har_xp[hk][ty]:+.1f}",
                flush=True,
            )

        reg_stats[pol] = {
            "vol_regime": {k: {"n": len(v), "sum_xp_vs_har": round(sum(v), 2)} for k, v in reg_vol.items()},
            "ry_regime": {k: {"n": len(v), "sum_xp_vs_har": round(sum(v), 2)} for k, v in reg_ry.items()},
        }
        gcs.write_json(
            gcs.report_uri(f"exp08a_partial_{run_tag}_{h_label}_{pol}.json"),
            {
                k: {"vs_trail": trail_led[k].summary(), "vs_har_cqr": har_led[k].summary()}
                for k in trail_led
                if k.startswith(f"{pol}__")
            },
        )

    out_led: dict[str, Any] = {}
    for key in trail_led:
        st = trail_led[key].summary()
        sh = har_led[key].summary()
        at = np.asarray(xp_trail_ser[key], dtype=float)
        ah = np.asarray(xp_har_ser[key], dtype=float)
        bl = max(5, 20 // h)
        pt = _paired_block_bootstrap_p_value(at, 1500, 42 + h, bl) if (len(at) >= 20 and np.std(at) > 1e-12) else 1.0
        ph = _paired_block_bootstrap_p_value(ah, 1500, 42 + h, bl) if (len(ah) >= 20 and np.std(ah) > 1e-12) else 1.0
        ece = adaptive_ece_3class(np.asarray(p_cache[key]), np.asarray(y_cache[key])) if p_cache[key] else 1.0
        sh["p_boot_xp_gt_0"] = _rf(ph, 4)
        sh["ece_adapt"] = _rf(ece, 4)
        sh["picp_80"] = _rf(float(np.mean(picp80[key])), 4) if picp80[key] else None
        sh["picp_50"] = _rf(float(np.mean(picp50[key])), 4) if picp50[key] else None
        sh["strict_gate_vs_har_cqr"] = bool(
            (sh.get("brier_skill", -1.0) > 0.0)
            and (sh.get("pinball_skill", -1.0) > 0.0)
            and (sh.get("huber_skill", -1.0) >= 0.0)
            and (ph < 0.05)
            and (ece <= 0.08)
        )
        st["p_boot_xp_gt_0"] = _rf(pt, 4)
        out_led[key] = {"vs_trail_null": st, "vs_har_cqr_null": sh, "year_by_year_vs_har": yr_har_xp[key]}

    live_brief = _fit_live_briefing(work, feat_cols, har_cols, h)
    res = {
        "horizon": h_label,
        "eval_years": eval_years,
        "n_features": len(feat_cols),
        "neural_weights_changed": f"{neural_changed}/{neural_total}",
        "ledgers": out_led,
        "regime_breakdown_hedge_vs_har": reg_stats,
        "live_briefing": live_brief,
    }
    return res, xp_har_ser, dt_ser, yr_har_xp


def _render_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Exp 08a — Strict Null Decomposition (HAR+CQR Null vs Trailing-Vol Null)",
        "",
        f"**Run Tag:** `{summary['run_tag']}` | **Device:** `{summary['device']}`  ",
        f"**Feature Store v3 SHA-256:** `{summary['feature_store_sha256']}`  ",
        f"**Charts:** {', '.join(f'`{u}`' for u in summary['chart_uris'])}",
        "",
    ]
    for hk in ("1d", "5d", "20d"):
        hr = summary["horizons"][hk]
        lines.extend([
            f"## Horizon `{hk}` (neural `{hr['neural_weights_changed']}`)",
            "",
            "| Policy & Model | n | XP vs Trail | XP vs HAR+CQR | `xp_bs` | `xp_ll` | `xp_hu` | `xp_pi` | BrierS | HuberS | PinballS | PICP80 | ECE | p(vs HAR) | Gate(HAR) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        keys = sorted(hr["ledgers"], key=lambda k: float(hr["ledgers"][k]["vs_har_cqr_null"].get("cum_xp", -1e9)), reverse=True)
        for k in keys:
            st = hr["ledgers"][k]["vs_trail_null"]
            sh = hr["ledgers"][k]["vs_har_cqr_null"]
            if sh.get("n_obs", 0) == 0:
                continue
            lines.append(
                f"| `{k}` | `{sh['n_obs']}` | `{st['cum_xp']}` | `{sh['cum_xp']}` | `{sh['xp_bs']}` | `{sh['xp_ll']}` "
                f"| `{sh['xp_huber']}` | `{sh['xp_pinball']}` | `{sh['brier_skill']}` | `{sh['huber_skill']}` "
                f"| `{sh['pinball_skill']}` | `{sh['picp_80']}` | `{sh['ece_adapt']}` | `{sh['p_boot_xp_gt_0']}` "
                f"| `{'PASS' if sh['strict_gate_vs_har_cqr'] else 'REJECT'}` |"
            )
        lb = hr.get("live_briefing", {})
        if lb and lb.get("price_scenarios"):
            ps = lb["price_scenarios"]
            lines.extend([
                "",
                f"- **LIVE Forward Briefing** (as of `{lb['as_of_date']}`, last matured `{lb['last_matured_date']}`, ref `${ps['ref_price']:.2f}`): "
                f"`P(down)={lb['probs']['down']}`, `P(flat)={lb['probs']['flat']}`, `P(up)={lb['probs']['up']}` | "
                f"`P10=${ps['p10_price']:.2f}`, `P50=${ps['p50_price']:.2f}`, `P90=${ps['p90_price']:.2f}`, `HAR sigma_h={lb['har_sigma_h']}`.",
                "",
            ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp 08a strict HAR+CQR null decomposition.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", "pop-research-nidal-dev-66b40"))
    args = parser.parse_args()

    gcs = GCSStore(bucket=args.bucket)
    fs_uri = gcs.feature_store_uri("daily_mtf_macro_har.parquet", version="v3")
    fs_sha = gcs.sha256_of_uri(fs_uri)
    df = gcs.read_parquet_polars(fs_uri).to_pandas()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    run_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[EXP08A] Loaded v3 ({len(df)} rows, {len(df.columns)} cols, device={device}, tag={run_tag})", flush=True)

    horizons_out, xp_har_h, dt_h, yr_h = {}, {}, {}, {}
    for h in (1, 5, 20):
        hr, xph, dts, yrs = _run_horizon_exp08a(df, h, gcs, run_tag)
        horizons_out[f"{h}d"] = hr
        xp_har_h[f"{h}d"] = xph
        dt_h[f"{h}d"] = dts
        yr_h[f"{h}d"] = yrs

    chart_uris: list[str] = []
    # Chart 1: Decomposition bar chart (1d rolling_15y vs Trailing Null vs HAR+CQR Null)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    h1_l = horizons_out["1d"]["ledgers"]
    bar_labels = ["HAR+CQR Null", "XGB", "LGBM", "CatBoost", "ResMLP", "PatchTST", "Soft MoE", "Disc. Hedge"]
    bar_keys = [
        "rolling_15y__har_cqr_drift_null", "rolling_15y__xgb_v2_cal_cqr", "rolling_15y__lgbm_v2_cal_cqr",
        "rolling_15y__catboost_cal_cqr", "rolling_15y__resmlp_v2_dir_cqr", "rolling_15y__patchtst_dir_cqr",
        "rolling_15y__two_regime_soft_moe", "rolling_15y__discounted_hedge_meta",
    ]
    x = np.arange(len(bar_keys))
    vals_t = [h1_l[k]["vs_trail_null"]["cum_xp"] for k in bar_keys]
    vals_h = [h1_l[k]["vs_har_cqr_null"]["cum_xp"] for k in bar_keys]
    ax.bar(x - 0.18, vals_t, width=0.35, label="vs Trailing-Vol Null (Exp 06 ref)")
    ax.bar(x + 0.18, vals_h, width=0.35, label="vs HAR+CQR Null (pure ML skill)")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, rotation=20, ha="right")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_title("Exp 08a (1d, rolling_15y, 2015–2026): HAR+CQR Vol Skill vs Pure ML Skill")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    chart_uris.append(_save_fig_gcs(fig, gcs, f"exp08a_null_decomp_1d_{run_tag}.png"))

    # Chart 2: Cumulative XP vs HAR+CQR Null across 1d/5d/20d
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax_i, hk in zip(axes, ("1d", "5d", "20d"), strict=True):
        for pol in ALL_POLICIES:
            pk = f"{pol}__discounted_hedge_meta"
            ds = pd.to_datetime(dt_h[hk][pk])
            ax_i.plot(ds, np.cumsum(xp_har_h[hk][pk]), label=pol, linewidth=1.5)
        ax_i.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax_i.set_title(f"{hk} Hedge vs HAR+CQR Null")
        ax_i.grid(alpha=0.25)
        ax_i.legend(fontsize=7)
    chart_uris.append(_save_fig_gcs(fig, gcs, f"exp08a_cum_xp_vs_har_null_{run_tag}.png"))

    # Chart 3: Year-by-year 1d XP vs HAR+CQR Null (rolling_15y__discounted_hedge_meta)
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    yd = yr_h["1d"]["rolling_15y__discounted_hedge_meta"]
    yrs_l = sorted(yd.keys())
    yv = [yd[y] for y in yrs_l]
    ax.bar([str(y) for y in yrs_l], yv, color=["#2a9d8f" if v >= 0 else "#e76f51" for v in yv])
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_title("Exp 08a (1d, 2015–2026): Annual XP of Discounted Hedge vs HAR+CQR Null")
    ax.grid(axis="y", alpha=0.25)
    chart_uris.append(_save_fig_gcs(fig, gcs, f"exp08a_year_by_year_1d_{run_tag}.png"))

    summary = {
        "run_tag": run_tag,
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "feature_store_uri": fs_uri,
        "feature_store_sha256": fs_sha,
        "device": device,
        "chart_uris": chart_uris,
        "horizons": horizons_out,
    }
    gcs.write_json(gcs.report_uri(f"exp08a_null_decomp_{run_tag}.json"), summary)
    gcs.write_text(gcs.report_uri("gold_exp08a_null_decomp_report.md"), _render_md(summary))
    print(json.dumps({"status": "EXP08A_COMPLETED", "run_tag": run_tag, "charts": chart_uris}), flush=True)


if __name__ == "__main__":
    main()
