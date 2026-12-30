"""Exp 06 — HAR-RV + CQR + Return Shrinkage + CatBoost + PatchTST + Dirichlet + Soft MoE.

Builds directly on Exp 05's scientific diagnosis (where `prequential_hedge_meta` beat every
individual model 4/4 policies on `1d` with `p_boot=0.0047`, while unshrunk point-return
forecasts kept `huber_skill` slightly negative). Runs 2 top policies (`rolling_15y`,
`exp_decay_5y`) x 12 OOS years (`2015-2026`) x 3 horizons (`1d`, `5d`, `20d`) with
per-policy GCS checkpointing.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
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
from learning.exp05_smarter_runner import _impute_fit_transform, _prepare_horizon, _rf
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
from learning.game_engine_v2 import HorizonLedgerV2, adaptive_ece_3class
from learning.multi_horizon_models import (
    HistoricalDriftNull,
    ensure_non_crossing,
    log_return_to_price_scenarios,
)
from learning.smarter_models import (
    LGBMMultiHeadV2,
    XGBMultiHeadV2,
    apply_residual_calibration,
    fit_residual_gamma,
    fit_simplex_ensemble_weights,
    make_exp_decay_weights,
    train_and_predict_resmlp_v2,
)

EXTRA_FEATURES_V3: list[str] = [
    "real_slope_10_5", "be_slope_10_5", "real_rate_shock_5d",
    "m5j_log_rv", "m5j_log_bv", "m5j_jump_ratio", "m5j_log_jump", "m5j_pk_bps", "m5j_gk_bps", "m5j_vov_20d",
    "h1j_log_bv", "h1j_jump_ratio", "h1j_vov_20d",
    "har_log_bv_d", "har_log_bv_w", "har_log_bv_m", "gvz_minus_rvol30_bps",
    "beta_au_dxy_60", "corr_au_dxy_60", "beta_au_dxy_126", "resid_au_dxy_20d",
    "beta_au_ry_60", "corr_au_ry_60", "beta_au_ry_126", "abs_corr_au_ry_60", "resid_au_ry_20d",
]

POLICIES_V6: tuple[str, ...] = ("rolling_15y", "exp_decay_5y")
MODELS_V6: tuple[str, ...] = (
    "historical_drift_null",
    "xgb_v2_cal_cqr",
    "lgbm_v2_cal_cqr",
    "catboost_cal_cqr",
    "resmlp_v2_dir_cqr",
    "patchtst_dir_cqr",
    "val_stacked_ensemble",
    "two_regime_soft_moe",
    "discounted_hedge_meta",
)


def _prepare_v3_features(df: pd.DataFrame, h: int) -> tuple[pd.DataFrame, list[str]]:
    work, base_cols = _prepare_horizon(df, h)
    # Append v3 features
    feat_cols = list(base_cols)
    for c in EXTRA_FEATURES_V3:
        if c in work.columns and c not in feat_cols:
            feat_cols.append(c)
    # Causal forward realized variance target for HAR-RV fit ONLY on fit_idx (strictly shifted!)
    r2 = (work["ret_1d"].astype(float) ** 2).clip(lower=1e-10)
    fwd_mean_rv = r2.iloc[::-1].rolling(h, min_periods=h).mean().iloc[::-1].shift(-1)
    work["_target_har_log_rv"] = np.log(fwd_mean_rv.clip(lower=1e-10))
    return work, feat_cols


def _save_fig_gcs(fig: plt.Figure, gcs: GCSStore, filename: str) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    uri = gcs.report_uri(f"figures/{filename}")
    gcs.write_bytes(uri, buf.getvalue(), content_type="image/png")
    return uri


def _calibrate_member(
    vo: Any,
    to: Any,
    n_val: Any,
    n_te: Any,
    yc_val: np.ndarray,
    ye_val: np.ndarray,
    sig_val: np.ndarray,
    sig_te: np.ndarray,
    use_dirichlet: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply probability recalibration, Huber return-mean shrinkage, and CQR quantile calibration on D_val."""
    if use_dirichlet:
        dp = fit_dirichlet_diagonal_cal(vo.probs_3, n_val.probs_3, yc_val, l2_penalty=0.08)
        vp = apply_dirichlet_diagonal_cal(vo.probs_3, n_val.probs_3, dp)
        tp = apply_dirichlet_diagonal_cal(to.probs_3, n_te.probs_3, dp)
    else:
        g = fit_residual_gamma(vo.probs_3, n_val.probs_3, yc_val)
        vp = apply_residual_calibration(vo.probs_3, n_val.probs_3, g)
        tp = apply_residual_calibration(to.probs_3, n_te.probs_3, g)

    # Huber-optimal mean shrinkage toward null (fixes Exp 05 negative huber_skill!)
    a = fit_return_shrinkage_alpha(vo.pred_ret_excess, n_val.pred_ret_excess, ye_val, sig_val)
    vm = n_val.pred_ret_excess + a * (vo.pred_ret_excess - n_val.pred_ret_excess)
    tm = n_te.pred_ret_excess + a * (to.pred_ret_excess - n_te.pred_ret_excess)

    # Split-Conformalized Quantile Regression (Romano et al. 2019)
    offs = fit_cqr_offsets(vo.quantiles_excess, ye_val, sig_val)
    vq = apply_cqr_calibration(vo.quantiles_excess, sig_val, offs)
    tq = apply_cqr_calibration(to.quantiles_excess, sig_te, offs)
    return vp, vm, vq, tp, tm, tq


def _run_horizon_exp06(
    df: pd.DataFrame,
    h: int,
    gcs: GCSStore,
    run_tag: str,
) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, list[str]]]:
    work, feat_cols = _prepare_v3_features(df, h)
    valid = work.dropna(subset=["_r_exc_h", "_y_cls_h", "_sig_h", "rvol_10d_bps"]).reset_index(drop=True)
    years = sorted(int(y) for y in valid["year"].unique())
    eval_years = [y for y in years if y >= 2015]
    h_label = f"{h}d"
    X_all_raw = valid[feat_cols].to_numpy(dtype=float)

    har_cols = [c for c in ("har_log_bv_d", "har_log_bv_w", "har_log_bv_m", "m5j_log_jump", "fred_gvz") if c in valid.columns]
    X_har_all = valid[har_cols].to_numpy(dtype=float) if har_cols else np.zeros((len(valid), 1), dtype=float)
    y_har_all = valid["_target_har_log_rv"].to_numpy(dtype=float)

    ledgers = {f"{pol}__{m}": HorizonLedgerV2(agent_name=f"{pol}__{m}", horizon=h_label) for pol in POLICIES_V6 for m in MODELS_V6}
    xp_ser: dict[str, list[float]] = {k: [] for k in ledgers}
    dt_ser: dict[str, list[str]] = {k: [] for k in ledgers}
    p_cache: dict[str, list[np.ndarray]] = {k: [] for k in ledgers}
    y_cache: dict[str, list[int]] = {k: [] for k in ledgers}
    picp80: dict[str, list[float]] = {k: [] for k in ledgers}
    picp50: dict[str, list[float]] = {k: [] for k in ledgers}
    neural_changed = 0
    neural_total = 0
    latest_briefing: dict[str, Any] = {}
    fi_accum = np.zeros(len(feat_cols), dtype=float)
    fi_count = 0

    for pol in POLICIES_V6:
        # Persist DiscountedPrequentialHedge across all OOS years (never reset at Jan 1!)
        hedge = DiscountedPrequentialHedge(n_models=6, eta=0.35, zeta=0.985)
        for ty in eval_years:
            yr_arr = valid["year"].to_numpy()
            tr_full_idx = np.where(yr_arr < ty)[0] if pol == "exp_decay_5y" else np.where((yr_arr >= ty - 15) & (yr_arr < ty))[0]
            te_idx = np.where(yr_arr == ty)[0]
            if len(tr_full_idx) < 400 or len(te_idx) < h:
                continue

            tr_purged = tr_full_idx[:-h]
            sp = int(len(tr_purged) * 0.80)
            fit_idx = tr_purged[: sp - h]
            val_idx = tr_purged[sp:]
            step_te = te_idx[::h]
            if len(fit_idx) < 250 or len(val_idx) < 40 or len(step_te) < 1:
                continue

            X_fit, X_val = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[val_idx])
            _, X_te = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[step_te])
            _, X_all_imp = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw)

            yc_fit = valid.iloc[fit_idx]["_y_cls_h"].to_numpy(dtype=int)
            yc_val = valid.iloc[val_idx]["_y_cls_h"].to_numpy(dtype=int)
            yc_te = valid.iloc[step_te]["_y_cls_h"].to_numpy(dtype=int)
            ye_fit = valid.iloc[fit_idx]["_r_exc_h"].to_numpy(dtype=float)
            ye_val = valid.iloc[val_idx]["_r_exc_h"].to_numpy(dtype=float)
            ye_te = valid.iloc[step_te]["_r_exc_h"].to_numpy(dtype=float)

            # Fixed ledger ex-ante sigma (preserves direct XP comparability with Exp 05!)
            s_val_led = valid.iloc[val_idx]["_sig_h"].to_numpy(dtype=float)
            s_te_led = valid.iloc[step_te]["_sig_h"].to_numpy(dtype=float)

            # Causal in-fold HAR-RV volatility forecast (drives model scaling + CQR bands!)
            har = HARVolForecaster(alpha=20.0).fit(X_har_all[fit_idx], y_har_all[fit_idx])
            s_fit = har.predict_sigma(X_har_all[fit_idx], h)
            s_val = har.predict_sigma(X_har_all[val_idx], h)
            s_te = har.predict_sigma(X_har_all[step_te], h)
            h_med = float(np.nanmedian(s_fit)) if np.any(np.isfinite(s_fit)) else 1e-2
            h_scale = max(h_med, 1e-4) if np.isfinite(h_med) else 1e-2
            sw_fit = make_exp_decay_weights(len(fit_idx), 1260.0 if pol == "exp_decay_5y" else None)

            # 0. Historical drift null (also scaled by causal HAR vol for fair quantile comparison)
            drift = HistoricalDriftNull().fit(np.concatenate([yc_fit, yc_val]), np.concatenate([ye_fit, ye_val]))
            n_val = drift.predict(len(val_idx), s_val_led)
            n_te = drift.predict(len(step_te), s_te_led)

            # 1. XGBoost v2 + shrinkage + CQR
            xgb_m = XGBMultiHeadV2(horizon_scale=h_scale, seed=42 + ty, n_seeds=2).fit(X_fit, yc_fit, ye_fit, X_val, yc_val, ye_val, sample_weight=sw_fit)
            xp_v, xm_v, xq_v, xp_t, xm_t, xq_t = _calibrate_member(xgb_m.predict(X_val), xgb_m.predict(X_te), n_val, n_te, yc_val, ye_val, s_val, s_te, use_dirichlet=False)
            if pol == "exp_decay_5y":
                fi_accum += xgb_m.feature_importances()
                fi_count += 1
                if ty == eval_years[-1]:
                    with tempfile.NamedTemporaryFile(suffix=".ubj", delete=False) as tf:
                        tmp_path = tf.name
                    try:
                        xgb_m.clfs[0].save_model(tmp_path)
                        with open(tmp_path, "rb") as f:
                            gcs.write_bytes(gcs.checkpoint_uri(f"exp06_{run_tag}/xgb_v2_{h_label}_{ty}.ubj"), f.read())
                    finally:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)

            # 2. LightGBM v2 + shrinkage + CQR
            lgb_m = LGBMMultiHeadV2(horizon_scale=h_scale, seed=42 + ty, n_seeds=2).fit(X_fit, yc_fit, ye_fit, sample_weight=sw_fit)
            lp_v, lm_v, lq_v, lp_t, lm_t, lq_t = _calibrate_member(lgb_m.predict(X_val), lgb_m.predict(X_te), n_val, n_te, yc_val, ye_val, s_val, s_te, use_dirichlet=False)

            # 3. CatBoost MultiQuantile + shrinkage + CQR
            cat_m = CatBoostMultiHead(horizon_scale=h_scale, seed=42 + ty, n_seeds=2).fit(X_fit, yc_fit, ye_fit, sample_weight=sw_fit)
            cp_v, cm_v, cq_v, cp_t, cm_t, cq_t = _calibrate_member(cat_m.predict(X_val), cat_m.predict(X_te), n_val, n_te, yc_val, ye_val, s_val, s_te, use_dirichlet=False)

            # 4. ResMLP v2 + Diagonal Dirichlet + shrinkage + CQR
            mv_o, mt_o, m_info = train_and_predict_resmlp_v2(
                X_fit, yc_fit, ye_fit, s_fit, X_val, yc_val, ye_val, s_val, X_te, s_te,
                sample_weight=sw_fit, epochs=20, seed=42 + ty, n_seeds=2,
            )
            neural_total += 1
            neural_changed += int(bool(m_info["weights_changed"]))
            mp_v, mm_v, mq_v, mp_t, mm_t, mq_t = _calibrate_member(mv_o, mt_o, n_val, n_te, yc_val, ye_val, s_val, s_te, use_dirichlet=True)

            # 5. Compact PatchTST + Diagonal Dirichlet + shrinkage + CQR
            tv_raw, tt_raw, vp_va, vp_te, t_info = train_and_predict_patchtst(
                X_all_imp, fit_idx, yc_fit, ye_fit, s_fit, val_idx, yc_val, ye_val, s_val, step_te, s_te,
                sample_weight=sw_fit, seq_len=30, epochs=16, seed=42 + ty,
            )
            neural_total += 1
            neural_changed += int(bool(t_info["weights_changed"]))
            tp_v, tm_v, tq_v = n_val.probs_3.copy(), n_val.pred_ret_excess.copy(), n_val.quantiles_excess.copy()
            tp_t, tm_t, tq_t = n_te.probs_3.copy(), n_te.pred_ret_excess.copy(), n_te.quantiles_excess.copy()
            if len(vp_va) > 0 and len(tv_raw.probs_3) > 0:
                dp_t = fit_dirichlet_diagonal_cal(tv_raw.probs_3, n_val.probs_3[vp_va], yc_val[vp_va], l2_penalty=0.08)
                a_t = fit_return_shrinkage_alpha(tv_raw.pred_ret_excess, n_val.pred_ret_excess[vp_va], ye_val[vp_va], s_val[vp_va])
                off_t = fit_cqr_offsets(tv_raw.quantiles_excess, ye_val[vp_va], s_val[vp_va])
                tp_v[vp_va] = apply_dirichlet_diagonal_cal(tv_raw.probs_3, n_val.probs_3[vp_va], dp_t)
                tm_v[vp_va] = n_val.pred_ret_excess[vp_va] + a_t * (tv_raw.pred_ret_excess - n_val.pred_ret_excess[vp_va])
                tq_v[vp_va] = apply_cqr_calibration(tv_raw.quantiles_excess, s_val[vp_va], off_t)
                if len(vp_te) > 0:
                    tp_t[vp_te] = apply_dirichlet_diagonal_cal(tt_raw.probs_3, n_te.probs_3[vp_te], dp_t)
                    tm_t[vp_te] = n_te.pred_ret_excess[vp_te] + a_t * (tt_raw.pred_ret_excess - n_te.pred_ret_excess[vp_te])
                    tq_t[vp_te] = apply_cqr_calibration(tt_raw.quantiles_excess, s_te[vp_te], off_t)

            # Meta ensembles (all members already calibrated + mean-shrunk + CQR-conformalized!)
            mem_val_p = [n_val.probs_3, xp_v, lp_v, cp_v, mp_v, tp_v]
            mem_te_p = [n_te.probs_3, xp_t, lp_t, cp_t, mp_t, tp_t]
            mem_te_m = [n_te.pred_ret_excess, xm_t, lm_t, cm_t, mm_t, tm_t]
            mem_te_q = [n_te.quantiles_excess, xq_t, lq_t, cq_t, mq_t, tq_t]

            w_ens = fit_simplex_ensemble_weights(mem_val_p, yc_val, l2_to_uniform=0.02)
            ens_p = np.tensordot(w_ens, np.stack(mem_te_p, axis=0), axes=(0, 0))
            ens_m = np.tensordot(w_ens, np.stack(mem_te_m, axis=0), axes=(0, 0))
            ens_q = ensure_non_crossing(np.tensordot(w_ens, np.stack(mem_te_q, axis=0), axes=(0, 0)))

            # 2-Regime Soft MoE gated by HAR log-vol & |corr_au_ry_60|
            ac_val = valid.iloc[val_idx]["abs_corr_au_ry_60"].fillna(0.0).to_numpy(dtype=float) if "abs_corr_au_ry_60" in valid.columns else np.zeros(len(val_idx), dtype=float)
            ac_te = valid.iloc[step_te]["abs_corr_au_ry_60"].fillna(0.0).to_numpy(dtype=float) if "abs_corr_au_ry_60" in valid.columns else np.zeros(len(step_te), dtype=float)
            g_val_f = np.column_stack([np.log(np.maximum(s_val, 1e-4)), ac_val])
            g_te_f = np.column_stack([np.log(np.maximum(s_te, 1e-4)), ac_te])
            moe = TwoRegimeSoftMoE(l2_to_static=0.10).fit(mem_val_p, g_val_f, yc_val, w_ens)
            moe_p = moe.predict(mem_te_p, g_te_f)
            moe_m = moe.predict_scalar(mem_te_m, g_te_f)
            moe_q = ensure_non_crossing(moe.predict_scalar(mem_te_q, g_te_f))

            # Discounted Prequential Hedge (`zeta=0.985`, `eta=0.35`, continuous across years!)
            hp_l, hm_l, hq_l = [], [], []
            for j in range(len(step_te)):
                rp = [arr[j] for arr in mem_te_p]
                hp_l.append(hedge.combine(rp))
                hm_l.append(float(np.dot(hedge.weights, [arr[j] for arr in mem_te_m])))
                hq_l.append(np.tensordot(hedge.weights, np.stack([arr[j] for arr in mem_te_q], axis=0), axes=(0, 0)))
                hedge.update(rp, int(yc_te[j]))
            hedge_p = np.asarray(hp_l, dtype=float)
            hedge_m = np.asarray(hm_l, dtype=float)
            hedge_q = ensure_non_crossing(np.asarray(hq_l, dtype=float))

            pack = {
                "historical_drift_null": (n_te.probs_3, n_te.pred_ret_excess, n_te.quantiles_excess),
                "xgb_v2_cal_cqr": (xp_t, xm_t, xq_t),
                "lgbm_v2_cal_cqr": (lp_t, lm_t, lq_t),
                "catboost_cal_cqr": (cp_t, cm_t, cq_t),
                "resmlp_v2_dir_cqr": (mp_t, mm_t, mq_t),
                "patchtst_dir_cqr": (tp_t, tm_t, tq_t),
                "val_stacked_ensemble": (ens_p, ens_m, ens_q),
                "two_regime_soft_moe": (moe_p, moe_m, moe_q),
                "discounted_hedge_meta": (hedge_p, hedge_m, hedge_q),
            }

            yr_xp = {}
            for m_name, (pm, mm, qm) in pack.items():
                key = f"{pol}__{m_name}"
                led = ledgers[key]
                before = led.cum_xp
                mm_s = np.nan_to_num(mm, nan=0.0, posinf=0.0, neginf=0.0)
                qm_s = ensure_non_crossing(np.nan_to_num(qm, nan=0.0, posinf=0.0, neginf=0.0))
                for j in range(len(step_te)):
                    xpd = led.record_step(
                        pm[j], float(mm_s[j]), qm_s[j],
                        n_te.probs_3[j], float(n_te.pred_ret_excess[j]), n_te.quantiles_excess[j],
                        float(ye_te[j]), int(yc_te[j]), float(s_te_led[j]),
                    )
                    xp_ser[key].append(float(xpd))
                    dt_ser[key].append(str(valid.iloc[step_te[j]]["date"].date()))
                    p_cache[key].append(pm[j])
                    y_cache[key].append(int(yc_te[j]))
                    picp80[key].append(float(qm_s[j, 0] <= ye_te[j] <= qm_s[j, 4]))
                    picp50[key].append(float(qm_s[j, 1] <= ye_te[j] <= qm_s[j, 3]))
                yr_xp[m_name] = _rf(led.cum_xp - before, 1)
            print(f"[EXP06 | {h_label} | {pol} | {ty}] xgb={yr_xp['xgb_v2_cal_cqr']} cat={yr_xp['catboost_cal_cqr']} tst={yr_xp['patchtst_dir_cqr']} moe={yr_xp['two_regime_soft_moe']} hedge={yr_xp['discounted_hedge_meta']}", flush=True)

            if pol == "exp_decay_5y" and ty == eval_years[-1]:
                lr = valid.iloc[step_te[-1]]
                p_ref = float(lr["close"])
                mu_tot = float(lr["_mu_trail_h"] + hedge_m[-1])
                q_tot = hedge_q[-1] + float(lr["_mu_trail_h"])
                latest_briefing = {
                    "horizon": h_label,
                    "as_of_date": str(lr["date"].date()),
                    "model_source": "exp_decay_5y__discounted_hedge_meta",
                    "probs": {"down": _rf(hedge_p[-1, 0], 4), "flat": _rf(hedge_p[-1, 1], 4), "up": _rf(hedge_p[-1, 2], 4)},
                    "expected_log_return": _rf(mu_tot, 6),
                    "har_sigma_h": _rf(float(s_te[-1]), 6),
                    "price_scenarios": {k: _rf(v, 2) for k, v in log_return_to_price_scenarios(p_ref, mu_tot, float(s_te[-1]), q_tot).items()},
                }

        # Per-policy GCS checkpoint!
        gcs.write_json(
            gcs.report_uri(f"exp06_partial_{run_tag}_{h_label}_{pol}.json"),
            {k: v.summary() for k, v in ledgers.items() if k.startswith(f"{pol}__")},
        )

    ledger_out: dict[str, Any] = {}
    for key, led in ledgers.items():
        s = led.summary()
        arr = np.asarray(xp_ser[key], dtype=float)
        p_boot = _paired_block_bootstrap_p_value(arr, n_iters=1500, seed=42 + h, block_length=max(5, 20 // h)) if (len(arr) >= 20 and np.std(arr) > 1e-12) else 1.0
        ece = adaptive_ece_3class(np.asarray(p_cache[key]), np.asarray(y_cache[key])) if p_cache[key] else 1.0
        s["p_boot_xp_gt_0"] = _rf(p_boot, 4)
        s["ece_adapt"] = _rf(ece, 4)
        s["picp_80"] = _rf(float(np.mean(picp80[key])), 4) if picp80[key] else None
        s["picp_50"] = _rf(float(np.mean(picp50[key])), 4) if picp50[key] else None
        s["promotion_gate_pass"] = bool(
            (s.get("brier_skill", -1.0) > 0.0)
            and (s.get("pinball_skill", -1.0) > 0.0)
            and (s.get("huber_skill", -1.0) >= 0.0)
            and (p_boot < 0.05)
            and (ece <= 0.08)
        )
        ledger_out[key] = s

    top_fi = []
    if fi_count > 0:
        fm = fi_accum / fi_count
        order = np.argsort(fm)[::-1][:15]
        top_fi = [{"feature": feat_cols[int(i)], "gain_share": _rf(float(fm[int(i)]), 5)} for i in order]

    res = {
        "horizon": h_label,
        "eval_years": eval_years,
        "n_features": len(feat_cols),
        "neural_weights_changed": f"{neural_changed}/{neural_total}",
        "ledgers": ledger_out,
        "top_15_features": top_fi,
        "latest_briefing": latest_briefing,
    }
    return res, xp_ser, dt_ser


def _render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Exp 06 — HAR-RV + CQR + Return Shrinkage + CatBoost + PatchTST + Soft MoE Report",
        "",
        f"**Run Tag:** `{summary['run_tag']}` | **Device:** `{summary['device']}`  ",
        f"**Feature Store v3 URI:** `{summary['feature_store_uri']}` (`SHA-256: {summary['feature_store_sha256']}`)  ",
        f"**Charts:** {', '.join(f'`{u}`' for u in summary['chart_uris'])}",
        "",
    ]
    for h_key in ("1d", "5d", "20d"):
        hr = summary["horizons"][h_key]
        lines.extend([
            f"## Horizon `{h_key}` (`n_features={hr['n_features']}`, neural `{hr['neural_weights_changed']}`)",
            "",
            "| Policy & Model | n_eff | Cum XP | Brier Skill | LL Skill | Huber Skill | Pinball Skill | PICP80 | PICP50 | ECE | Boot p | Strict Gate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for key in sorted(hr["ledgers"], key=lambda k: float(hr["ledgers"][k].get("cum_xp", -1e9)), reverse=True):
            s = hr["ledgers"][key]
            if s.get("n_obs", 0) == 0:
                continue
            lines.append(
                f"| `{key}` | `{s['n_obs']}` | `{s['cum_xp']}` | `{s['brier_skill']}` | `{s['logloss_skill']}` "
                f"| `{s['huber_skill']}` | `{s['pinball_skill']}` | `{s['picp_80']}` | `{s['picp_50']}` "
                f"| `{s['ece_adapt']}` | `{s['p_boot_xp_gt_0']}` | `{'PASS' if s['promotion_gate_pass'] else 'REJECT'}` |"
            )
        lines.extend(["", f"- **Top Features:** `{', '.join(f['feature'] for f in hr['top_15_features'][:10])}`", ""])
        b = hr.get("latest_briefing", {})
        if b and b.get("price_scenarios"):
            ps = b["price_scenarios"]
            if all(ps.get(k) is not None for k in ("ref_price", "p10_price", "p50_price", "p90_price")):
                lines.append(
                    f"- **Latest Forecast Briefing** (as of `{b['as_of_date']}`, ref `${ps['ref_price']:.2f}`): "
                    f"`P(down)={b['probs']['down']}`, `P(flat)={b['probs']['flat']}`, `P(up)={b['probs']['up']}` | "
                    f"`P10=${ps['p10_price']:.2f}`, `P50=${ps['p50_price']:.2f}`, `P90=${ps['p90_price']:.2f}`, `HAR sigma_h={b['har_sigma_h']}`."
                )
                lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp 06 HAR-RV + CQR + CatBoost + PatchTST + Soft MoE.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    parser.add_argument("--feature-store-version", default="v3")
    args = parser.parse_args()

    gcs = GCSStore(bucket=args.bucket)
    fs_uri = gcs.feature_store_uri("daily_mtf_macro_har.parquet", version=args.feature_store_version)
    fs_sha = gcs.sha256_of_uri(fs_uri)
    df = gcs.read_parquet_polars(fs_uri).to_pandas()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    run_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[EXP06] Loaded v3 ({len(df)} rows, {len(df.columns)} cols, device={device}, run_tag={run_tag})", flush=True)

    horizons_out, xp_by_h, dt_by_h = {}, {}, {}
    for h in (1, 5, 20):
        hr, xps, dts = _run_horizon_exp06(df, h, gcs, run_tag)
        horizons_out[f"{h}d"] = hr
        xp_by_h[f"{h}d"] = xps
        dt_by_h[f"{h}d"] = dts

    # Save Exp 06 cumulative XP comparison chart for 1d & 5d
    chart_uris: list[str] = []
    for h_key in ("1d", "5d"):
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        ds = pd.to_datetime(dt_by_h[h_key]["exp_decay_5y__discounted_hedge_meta"])
        for m, lbl in [
            ("xgb_v2_cal_cqr", "XGB v2 + CQR"),
            ("lgbm_v2_cal_cqr", "LGBM v2 + CQR"),
            ("catboost_cal_cqr", "CatBoost + CQR"),
            ("resmlp_v2_dir_cqr", "ResMLP + Dir + CQR"),
            ("patchtst_dir_cqr", "PatchTST + Dir + CQR"),
            ("two_regime_soft_moe", "2-Regime Soft MoE"),
            ("discounted_hedge_meta", "Discounted Hedge"),
        ]:
            ax.plot(ds, np.cumsum(xp_by_h[h_key][f"exp_decay_5y__{m}"]), label=lbl, linewidth=1.6)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_title(f"Exp 06 ({h_key}, 2015–2026): HAR-RV + CQR + Return Shrinkage — Cumulative XP")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.25)
        chart_uris.append(_save_fig_gcs(fig, gcs, f"exp06_{h_key}_cum_xp_{run_tag}.png"))

    summary = {
        "run_tag": run_tag,
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "feature_store_uri": fs_uri,
        "feature_store_sha256": fs_sha,
        "device": device,
        "chart_uris": chart_uris,
        "horizons": horizons_out,
    }
    gcs.write_json(gcs.report_uri(f"gold_exp06_{run_tag}.json"), summary)
    gcs.write_text(gcs.report_uri("gold_exp06_har_cqr_report.md"), _render_report(summary))
    print(json.dumps({"status": "EXP06_COMPLETED", "run_tag": run_tag, "charts": chart_uris}), flush=True)


if __name__ == "__main__":
    main()
