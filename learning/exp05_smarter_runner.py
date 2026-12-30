"""Exp 05 — Multi-Decade (2015-2026) Window Sensitivity, Smarter Ensembles & Charts.

Runs strictly in the cloud on `datasets/feature_store/v2/daily_mtf_macro_enriched.parquet`:
- 12 full out-of-sample years (2015..2026): includes 2015 bear bottom, 2018 chop, 2020 COVID,
  2022 rate-hike shock, AND 2024-2026 bull run!
- 4 window/forgetting policies: `expanding`, `rolling_10y`, `rolling_15y`, `exp_decay_5y`.
- Smarter model suite:
  `historical_drift_null`, `elastic_linear_cal`, `xgb_v2_cal` (2-seed bagged),
  `lgbm_v2_cal` (2-seed bagged + native 5-quantile + gamma cal!), `resmlp_v2_cal`
  (Huber + cosine LR + 2-seed), `causal_tcn_v2_cal`, `val_stacked_ensemble`,
  `prequential_hedge_meta` (adaptive online Hedge!), `disagreement_gated_ens`.
- Formal circular moving-block bootstrap p-values (`mean_xp_delta > 0`), volatility &
  real-yield regime breakdowns, year-by-year table, XGB feature importances, and
  publication-grade PNG charts persisted to `gs://BUCKET/reports/figures/`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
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
from learning.collective_intel import run_collective_intel_experiment
from learning.game_engine_v2 import (
    HorizonLedgerV2,
    adaptive_ece_3class,
    multiclass_brier,
)
from learning.multi_horizon_models import (
    HistoricalDriftNull,
    ensure_non_crossing,
    log_return_to_price_scenarios,
)
from learning.smarter_models import (
    ElasticLinearMultiHead,
    LGBMMultiHeadV2,
    PrequentialHedgeMeta,
    XGBMultiHeadV2,
    apply_disagreement_gate,
    apply_residual_calibration,
    epistemic_jsd_3class,
    fit_residual_gamma,
    fit_simplex_ensemble_weights,
    make_exp_decay_weights,
    train_and_predict_resmlp_v2,
    train_and_predict_tcn_v2,
)

BASE_FEATURES_V2: list[str] = [
    # Core price/vol/momentum
    "ret_1d", "ret_5d", "ret_20d", "ret_60d",
    "rsi_14", "rsi_14_chg_5d", "atr_14_bps", "dist_vwap20_bps",
    "rvol_10d_bps", "rvol_30d_bps", "vol_ratio_10_30", "rvol_term_10_60", "vol_z_20",
    "kaufman_er_20d", "price_ma50_z", "price_ma200_z", "ret_skew_20d", "ret_kurt_20d",
    "dist_high_60d", "dist_low_60d",
    # Lagged cross-asset & macro
    "gold_silver_ratio", "gsr_z_60", "silver_ret_5d",
    "dxy_ret_5d", "dxy_ret_20d", "gold_minus_dxy_20d", "us10y_chg_5d",
    "gld_ret_5d", "gld_ret_20d", "tip_ret_5d", "tip_ret_20d", "gold_minus_tip_20d",
    "vix_z_60", "gvz_vix_ratio", "gvz_vix_ratio_z60", "crude_ret_20d",
    "fred_real_yield_10y", "real_yield_chg_20d", "real_yield_x_dxy",
    "fred_breakeven_10y", "breakeven_chg_20d", "fred_curve_10y2y", "fred_hy_oas", "hy_oas_chg_20d", "fred_gvz",
    # CFTC COT 088691
    "cot_mm_net_pct_oi", "cot_pm_net_pct_oi", "cot_mm_net_z_252d", "cot_oi_chg_20d", "cot_crowding_abs_z",
    # Ex-ante macro calendars + ALFRED unrevised initial prints (output_type=4)
    "is_cpi_day", "is_nfp_day", "is_pce_day", "is_fomc_day",
    "cpi_within_1d", "nfp_within_1d", "pce_within_1d", "fomc_within_1d",
    "alfred_cpi_val", "alfred_cpi_surp_12m", "alfred_pce_val", "alfred_pce_surp_12m",
    "alfred_nfp_val", "alfred_nfp_surp_12m", "alfred_unrate_val", "alfred_unrate_surp_12m",
    # Stationary lagged Kaggle XAUUSD multi-timeframe rollups (Europe/Athens -> UTC)
    "m5_rvol_z60", "m15_rvol_z60", "h1_rvol_z60", "h4_rvol_z60",
    "h1_rvol_z252", "m5_body_eff_ma5", "h1_body_eff_ma5", "h4_ret_skew_ma5",
    "m5_vol_z60", "h1_vol_z60", "xau_rvol_ratio_m5_h1", "xau_rvol_ratio_m15_h4",
]

POLICIES: tuple[str, ...] = ("expanding", "rolling_10y", "rolling_15y", "exp_decay_5y")
MODELS: tuple[str, ...] = (
    "historical_drift_null",
    "elastic_linear_cal",
    "xgb_v2_cal",
    "lgbm_v2_cal",
    "resmlp_v2_cal",
    "causal_tcn_v2_cal",
    "val_stacked_ensemble",
    "prequential_hedge_meta",
    "disagreement_gated_ens",
)


def _rf(x: float, nd: int = 6) -> float | None:
    v = float(x)
    return round(v, nd) if np.isfinite(v) else None


def _prepare_horizon(df: pd.DataFrame, h: int) -> tuple[pd.DataFrame, list[str]]:
    work = df.sort_values("date").reset_index(drop=True).copy()
    feat_cols = [c for c in BASE_FEATURES_V2 if c in work.columns]
    feat_cols += [c for c in work.columns if c.startswith("is_avail_") and c not in feat_cols]

    r1 = work["ret_1d"].astype(float)
    mu1 = r1.ewm(halflife=756, min_periods=60).mean()
    n_seen = np.arange(1, len(work) + 1, dtype=float)
    shrink = n_seen / (n_seen + 252.0)
    mu_trail_h = (shrink * mu1.fillna(0.0)) * float(h)

    sig1 = r1.ewm(halflife=30, min_periods=20).std().clip(lower=1e-3)
    sig_h = sig1 * float(np.sqrt(h))
    cost_floor = 0.0002 if h <= 5 else 0.0004
    deadzone = np.maximum(cost_floor, 0.35 * sig_h)

    r_fwd = work[f"target_fwd_ret_{h}d"].astype(float)
    r_exc = r_fwd - mu_trail_h
    cls = pd.Series(np.where(r_exc > deadzone, 2, np.where(r_exc < -deadzone, 0, 1)), index=work.index, dtype=float)
    cls = cls.where(r_fwd.notna() & deadzone.notna(), np.nan)

    work["_mu_trail_h"] = mu_trail_h
    work["_sig_h"] = sig_h
    work["_r_exc_h"] = r_exc
    work["_y_cls_h"] = cls
    return work, feat_cols


def _impute_fit_transform(X_tr: np.ndarray, X_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tr_clean = np.where(np.isfinite(X_tr), X_tr, np.nan)
    ot_clean = np.where(np.isfinite(X_other), X_other, np.nan)
    med = np.zeros(tr_clean.shape[1], dtype=float)
    has_val = ~np.all(np.isnan(tr_clean), axis=0)
    if np.any(has_val):
        med[has_val] = np.nanmedian(tr_clean[:, has_val], axis=0)
    return (
        np.where(np.isnan(tr_clean), med, tr_clean),
        np.where(np.isnan(ot_clean), med, ot_clean),
    )


def _save_fig_gcs(fig: plt.Figure, gcs: GCSStore, filename: str) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    uri = gcs.report_uri(f"figures/{filename}")
    gcs.write_bytes(uri, buf.getvalue(), content_type="image/png")
    return uri


def _run_horizon_exp05(df: pd.DataFrame, h: int, gcs: GCSStore, run_tag: str) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, list[str]]]:
    work, feat_cols = _prepare_horizon(df, h)
    # CRITICAL: always drop _sig_h too (fixes P0 NaN h_scale cascade!)
    valid = work.dropna(subset=["_r_exc_h", "_y_cls_h", "_sig_h", "rvol_10d_bps"]).reset_index(drop=True)
    years = sorted(int(y) for y in valid["year"].unique())
    eval_years = [y for y in years if y >= 2015]
    h_label = f"{h}d"
    X_all_raw = valid[feat_cols].to_numpy(dtype=float)

    ledgers: dict[str, HorizonLedgerV2] = {
        f"{pol}__{m}": HorizonLedgerV2(agent_name=f"{pol}__{m}", horizon=h_label)
        for pol in POLICIES for m in MODELS
    }
    xp_series: dict[str, list[float]] = {f"{pol}__{m}": [] for pol in POLICIES for m in MODELS}
    date_series: dict[str, list[str]] = {f"{pol}__{m}": [] for pol in POLICIES for m in MODELS}
    probs_cache: dict[str, list[np.ndarray]] = {f"{pol}__{m}": [] for pol in POLICIES for m in MODELS}
    y_cache: dict[str, list[int]] = {f"{pol}__{m}": [] for pol in POLICIES for m in MODELS}
    regime_records: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    fi_accum = np.zeros(len(feat_cols), dtype=float)
    fi_count = 0
    latest_briefing: dict[str, Any] = {}
    neural_changed = 0
    neural_total = 0

    for pol in POLICIES:
        for ty in eval_years:
            yr_arr = valid["year"].to_numpy()
            if pol in ("expanding", "exp_decay_5y"):
                tr_full_idx = np.where(yr_arr < ty)[0]
            elif pol == "rolling_10y":
                tr_full_idx = np.where((yr_arr >= ty - 10) & (yr_arr < ty))[0]
            else:  # rolling_15y
                tr_full_idx = np.where((yr_arr >= ty - 15) & (yr_arr < ty))[0]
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

            X_fit_raw, X_val_raw, X_te_raw = X_all_raw[fit_idx], X_all_raw[val_idx], X_all_raw[step_te]
            X_fit, X_val = _impute_fit_transform(X_fit_raw, X_val_raw)
            _, X_te = _impute_fit_transform(X_fit_raw, X_te_raw)
            _, X_all_imp = _impute_fit_transform(X_fit_raw, X_all_raw)

            yc_fit = valid.iloc[fit_idx]["_y_cls_h"].to_numpy(dtype=int)
            yc_val = valid.iloc[val_idx]["_y_cls_h"].to_numpy(dtype=int)
            yc_te = valid.iloc[step_te]["_y_cls_h"].to_numpy(dtype=int)
            ye_fit = valid.iloc[fit_idx]["_r_exc_h"].to_numpy(dtype=float)
            ye_val = valid.iloc[val_idx]["_r_exc_h"].to_numpy(dtype=float)
            ye_te = valid.iloc[step_te]["_r_exc_h"].to_numpy(dtype=float)
            s_fit = valid.iloc[fit_idx]["_sig_h"].to_numpy(dtype=float)
            s_val = valid.iloc[val_idx]["_sig_h"].to_numpy(dtype=float)
            s_te = valid.iloc[step_te]["_sig_h"].to_numpy(dtype=float)
            h_med = float(np.nanmedian(s_fit)) if np.any(np.isfinite(s_fit)) else 1e-2
            h_scale = max(h_med, 1e-4) if np.isfinite(h_med) else 1e-2

            sw_fit = make_exp_decay_weights(len(fit_idx), 1260.0 if pol == "exp_decay_5y" else None)

            # 0. Null
            drift = HistoricalDriftNull().fit(np.concatenate([yc_fit, yc_val]), np.concatenate([ye_fit, ye_val]))
            n_val = drift.predict(len(val_idx), s_val)
            n_te = drift.predict(len(step_te), s_te)

            # 1. Screened Elastic Linear + gamma cal
            lin = ElasticLinearMultiHead(top_k=22, c_reg=0.01, alpha=1000.0).fit(X_fit, yc_fit, ye_fit, sample_weight=sw_fit)
            lv_o, lt_o = lin.predict(X_val), lin.predict(X_te)
            g_lin = fit_residual_gamma(lv_o.probs_3, n_val.probs_3, yc_val)
            lv_o.probs_3 = apply_residual_calibration(lv_o.probs_3, n_val.probs_3, g_lin)
            lt_o.probs_3 = apply_residual_calibration(lt_o.probs_3, n_te.probs_3, g_lin)

            # 2. Bagged XGBoost v2 + gamma cal
            xgb_m = XGBMultiHeadV2(horizon_scale=h_scale, seed=42 + ty, n_seeds=2).fit(
                X_fit, yc_fit, ye_fit, X_val, yc_val, ye_val, sample_weight=sw_fit
            )
            xv_o, xt_o = xgb_m.predict(X_val), xgb_m.predict(X_te)
            g_xgb = fit_residual_gamma(xv_o.probs_3, n_val.probs_3, yc_val)
            xv_o.probs_3 = apply_residual_calibration(xv_o.probs_3, n_val.probs_3, g_xgb)
            xt_o.probs_3 = apply_residual_calibration(xt_o.probs_3, n_te.probs_3, g_xgb)
            if pol == "exp_decay_5y":
                fi_accum += xgb_m.feature_importances()
                fi_count += 1
                if ty == eval_years[-1]:
                    tmp_ubj = f"/tmp/exp05_xgb_{h_label}_{ty}.ubj"
                    xgb_m.clfs[0].save_model(tmp_ubj)
                    with open(tmp_ubj, "rb") as f:
                        gcs.write_bytes(gcs.checkpoint_uri(f"exp05_{run_tag}/xgb_v2_{h_label}_{ty}.ubj"), f.read())

            # 3. Bagged LightGBM v2 (native 5-quantile + gamma cal!)
            lgb_m = LGBMMultiHeadV2(horizon_scale=h_scale, seed=42 + ty, n_seeds=2).fit(X_fit, yc_fit, ye_fit, sample_weight=sw_fit)
            gv_o, gt_o = lgb_m.predict(X_val), lgb_m.predict(X_te)
            g_lgb = fit_residual_gamma(gv_o.probs_3, n_val.probs_3, yc_val)
            gv_o.probs_3 = apply_residual_calibration(gv_o.probs_3, n_val.probs_3, g_lgb)
            gt_o.probs_3 = apply_residual_calibration(gt_o.probs_3, n_te.probs_3, g_lgb)

            # 4. ResMLP v2 (Huber + cosine LR + 2-seed + gamma cal)
            mv_o, mt_o, m_info = train_and_predict_resmlp_v2(
                X_fit, yc_fit, ye_fit, s_fit,
                X_val, yc_val, ye_val, s_val,
                X_te, s_te, sample_weight=sw_fit, epochs=22, seed=42 + ty, n_seeds=2,
            )
            g_mlp = fit_residual_gamma(mv_o.probs_3, n_val.probs_3, yc_val)
            mv_o.probs_3 = apply_residual_calibration(mv_o.probs_3, n_val.probs_3, g_mlp)
            mt_o.probs_3 = apply_residual_calibration(mt_o.probs_3, n_te.probs_3, g_mlp)
            neural_total += 1
            neural_changed += int(bool(m_info["weights_changed"]))

            # 5. Causal TCN v2 (Huber + cosine LR + gamma cal)
            tv_raw, tt_raw, vp_va, vp_te, t_info = train_and_predict_tcn_v2(
                X_all_imp, fit_idx, yc_fit, ye_fit, s_fit,
                val_idx, yc_val, ye_val, s_val,
                step_te, s_te, sample_weight=sw_fit, seq_len=24, epochs=18, seed=42 + ty,
            )
            neural_total += 1
            neural_changed += int(bool(t_info["weights_changed"]))
            tv_p, tv_m, tv_q = n_val.probs_3.copy(), n_val.pred_ret_excess.copy(), n_val.quantiles_excess.copy()
            tt_p, tt_m, tt_q = n_te.probs_3.copy(), n_te.pred_ret_excess.copy(), n_te.quantiles_excess.copy()
            if len(vp_va) > 0:
                g_tcn = fit_residual_gamma(tv_raw.probs_3, n_val.probs_3[vp_va], yc_val[vp_va])
                tv_p[vp_va] = apply_residual_calibration(tv_raw.probs_3, n_val.probs_3[vp_va], g_tcn)
                tv_m[vp_va] = tv_raw.pred_ret_excess
                tv_q[vp_va] = tv_raw.quantiles_excess
                if len(vp_te) > 0:
                    tt_p[vp_te] = apply_residual_calibration(tt_raw.probs_3, n_te.probs_3[vp_te], g_tcn)
                    tt_m[vp_te] = tt_raw.pred_ret_excess
                    tt_q[vp_te] = tt_raw.quantiles_excess

            # 6. Validation-stacked simplex ensemble (strictly fit on purged D_val!)
            members_val = [n_val.probs_3, lv_o.probs_3, xv_o.probs_3, gv_o.probs_3, mv_o.probs_3, tv_p]
            members_te_p = [n_te.probs_3, lt_o.probs_3, xt_o.probs_3, gt_o.probs_3, mt_o.probs_3, tt_p]
            members_te_m = [n_te.pred_ret_excess, lt_o.pred_ret_excess, xt_o.pred_ret_excess, gt_o.pred_ret_excess, mt_o.pred_ret_excess, tt_m]
            members_te_q = [n_te.quantiles_excess, lt_o.quantiles_excess, xt_o.quantiles_excess, gt_o.quantiles_excess, mt_o.quantiles_excess, tt_q]

            w_ens = fit_simplex_ensemble_weights(members_val, yc_val, l2_to_uniform=0.05)
            ens_p = np.tensordot(w_ens, np.stack(members_te_p, axis=0), axes=(0, 0))
            ens_m = np.tensordot(w_ens, np.stack(members_te_m, axis=0), axes=(0, 0))
            ens_q = ensure_non_crossing(np.tensordot(w_ens, np.stack(members_te_q, axis=0), axes=(0, 0)))

            # 7. Prequential adaptive Hedge meta-learner (online outcome-driven updates!)
            hedge = PrequentialHedgeMeta(n_models=len(members_te_p), eta=0.40)
            hp_list, hm_list, hq_list = [], [], []
            for j in range(len(step_te)):
                row_p = [arr[j] for arr in members_te_p]
                hp_list.append(hedge.combine(row_p))
                hm_list.append(float(np.dot(hedge.weights, [arr[j] for arr in members_te_m])))
                hq_list.append(np.tensordot(hedge.weights, np.stack([arr[j] for arr in members_te_q], axis=0), axes=(0, 0)))
                hedge.update(row_p, int(yc_te[j]))
            hedge_p = np.asarray(hp_list, dtype=float)
            hedge_m = np.asarray(hm_list, dtype=float)
            hedge_q = ensure_non_crossing(np.asarray(hq_list, dtype=float))

            # 8. Disagreement-gated ensemble (shrink toward null when epistemic JSD spikes above D_val 75th pct!)
            jsd_val = epistemic_jsd_3class(members_val[1:])
            jsd_te = epistemic_jsd_3class(members_te_p[1:])
            jsd_q75 = float(np.quantile(jsd_val, 0.75)) if len(jsd_val) else 0.05
            dg_p = apply_disagreement_gate(ens_p, n_te.probs_3, jsd_te, jsd_q75)

            pack = {
                "historical_drift_null": (n_te.probs_3, n_te.pred_ret_excess, n_te.quantiles_excess),
                "elastic_linear_cal": (lt_o.probs_3, lt_o.pred_ret_excess, lt_o.quantiles_excess),
                "xgb_v2_cal": (xt_o.probs_3, xt_o.pred_ret_excess, xt_o.quantiles_excess),
                "lgbm_v2_cal": (gt_o.probs_3, gt_o.pred_ret_excess, gt_o.quantiles_excess),
                "resmlp_v2_cal": (mt_o.probs_3, mt_o.pred_ret_excess, mt_o.quantiles_excess),
                "causal_tcn_v2_cal": (tt_p, tt_m, tt_q),
                "val_stacked_ensemble": (ens_p, ens_m, ens_q),
                "prequential_hedge_meta": (hedge_p, hedge_m, hedge_q),
                "disagreement_gated_ens": (dg_p, ens_m, ens_q),
            }

            yr_sum: dict[str, Any] = {}
            rvol30_tr_q = np.quantile(valid.iloc[tr_purged]["rvol_30d_bps"].dropna().to_numpy(dtype=float), [0.33, 0.67])
            for m_name, (pm, mm, qm) in pack.items():
                key = f"{pol}__{m_name}"
                led = ledgers[key]
                xp_before = led.cum_xp
                for j in range(len(step_te)):
                    xp_d = led.record_step(
                        pm[j], float(mm[j]), qm[j],
                        n_te.probs_3[j], float(n_te.pred_ret_excess[j]), n_te.quantiles_excess[j],
                        float(ye_te[j]), int(yc_te[j]), float(s_te[j]),
                    )
                    xp_series[key].append(float(xp_d))
                    date_series[key].append(str(valid.iloc[step_te[j]]["date"].date()))
                    probs_cache[key].append(pm[j])
                    y_cache[key].append(int(yc_te[j]))
                    if pol == "exp_decay_5y" and m_name == "val_stacked_ensemble":
                        row_v = valid.iloc[step_te[j]]
                        rv30 = float(row_v["rvol_30d_bps"]) if np.isfinite(row_v.get("rvol_30d_bps", np.nan)) else float(rvol30_tr_q[0])
                        ryc = float(row_v.get("real_yield_chg_20d", np.nan)) if "real_yield_chg_20d" in row_v else np.nan
                        regime_records.append({
                            "year": ty,
                            "vol_regime": "low" if rv30 <= rvol30_tr_q[0] else ("high" if rv30 >= rvol30_tr_q[1] else "mid"),
                            "ry_regime": "rising_ry" if (np.isfinite(ryc) and ryc > 0) else "falling_ry",
                            "xp_delta": float(xp_d),
                            "bs_diff": float(multiclass_brier(n_te.probs_3[j], int(yc_te[j])) - multiclass_brier(pm[j], int(yc_te[j]))),
                        })
                yr_sum[m_name] = {
                    "year_xp": _rf(led.cum_xp - xp_before, 2),
                    "brier_3c": _rf(float(np.mean([multiclass_brier(pm[j], int(yc_te[j])) for j in range(len(step_te))])), 5),
                }
            fold_rows.append({"policy": pol, "test_year": ty, "n_eff": len(step_te), "ens_weights": [round(float(x), 3) for x in w_ens], "models": yr_sum})
            print(f"[EXP05 | {h_label} | {pol} | {ty}] n={len(step_te)} xgb={yr_sum['xgb_v2_cal']['year_xp']} lgb={yr_sum['lgbm_v2_cal']['year_xp']} ens={yr_sum['val_stacked_ensemble']['year_xp']} hedge={yr_sum['prequential_hedge_meta']['year_xp']}", flush=True)

            if pol == "exp_decay_5y" and ty == eval_years[-1]:
                last_row = valid.iloc[step_te[-1]]
                p_ref = float(last_row["close"])
                mu_tot = float(last_row["_mu_trail_h"] + ens_m[-1])
                q_tot = ens_q[-1] + float(last_row["_mu_trail_h"])
                sig_last = float(last_row["_sig_h"])
                latest_briefing = {
                    "horizon": h_label,
                    "as_of_date": str(last_row["date"].date()),
                    "latest_matured_bar_date": str(valid.iloc[-1]["date"].date()),
                    "model_source": "exp_decay_5y__val_stacked_ensemble",
                    "ens_weights": {nm: round(float(w), 4) for nm, w in zip(("null", "elastic", "xgb_v2", "lgb_v2", "resmlp_v2", "tcn_v2"), w_ens, strict=True)},
                    "probs": {"down": _rf(ens_p[-1, 0], 4), "flat": _rf(ens_p[-1, 1], 4), "up": _rf(ens_p[-1, 2], 4)},
                    "expected_log_return": _rf(mu_tot, 6),
                    "expected_vol_h": _rf(sig_last, 6),
                    "price_scenarios": {k: _rf(v, 2) for k, v in log_return_to_price_scenarios(p_ref, mu_tot, sig_last, q_tot).items()},
                }

    # Summarize ledgers + paired circular block-bootstrap p-values + ECE + promotion gate
    ledger_out: dict[str, Any] = {}
    for key, led in ledgers.items():
        s = led.summary()
        arr = np.asarray(xp_series[key], dtype=float)
        if len(arr) >= 20 and np.std(arr) > 1e-12:
            p_boot = _paired_block_bootstrap_p_value(arr, n_iters=1500, seed=42 + h, block_length=max(5, 20 // h))
        else:
            p_boot = 1.0
        ece = adaptive_ece_3class(np.asarray(probs_cache[key]), np.asarray(y_cache[key])) if probs_cache[key] else 1.0
        s["p_boot_xp_gt_0"] = _rf(p_boot, 4)
        s["ece_adapt"] = _rf(ece, 4)
        s["promotion_gate_pass"] = bool(
            (s.get("brier_skill", -1.0) > 0.0)
            and (s.get("pinball_skill", -1.0) > 0.0)
            and (p_boot < 0.05)
            and (ece <= 0.08)
        )
        ledger_out[key] = s

    # Regime summary
    rdf = pd.DataFrame(regime_records)
    regime_summary: dict[str, Any] = {}
    if not rdf.empty:
        for grp in ("vol_regime", "ry_regime"):
            regime_summary[grp] = {
                str(k): {"n": int(len(g)), "sum_xp": _rf(float(g["xp_delta"].sum()), 2), "mean_bs_diff": _rf(float(g["bs_diff"].mean()), 6)}
                for k, g in rdf.groupby(grp)
            }

    top_fi = []
    if fi_count > 0:
        fi_mean = fi_accum / fi_count
        order = np.argsort(fi_mean)[::-1][:15]
        top_fi = [{"feature": feat_cols[int(i)], "gain_share": _rf(float(fi_mean[int(i)]), 5)} for i in order]

    res = {
        "horizon": h_label,
        "eval_years": eval_years,
        "n_features": len(feat_cols),
        "neural_weights_changed": f"{neural_changed}/{neural_total}",
        "ledgers": ledger_out,
        "folds": fold_rows,
        "regime_summary_exp_decay_ens": regime_summary,
        "top_15_features_xgb_exp_decay": top_fi,
        "latest_briefing": latest_briefing,
    }
    gcs.write_json(gcs.report_uri(f"exp05_partial_{run_tag}_{h_label}.json"), res)
    return res, xp_series, date_series


def _make_charts(all_res: dict[str, Any], xp_by_h: dict[str, dict[str, list[float]]], dates_by_h: dict[str, dict[str, list[str]]], gcs: GCSStore, run_tag: str) -> list[str]:
    uris: list[str] = []
    # Chart 1: 5d Cumulative Game Engine v2 XP curves (2015-2026) under exp_decay_5y
    fig, ax = plt.subplots(figsize=(11, 5.2))
    d5 = pd.to_datetime(dates_by_h["5d"]["exp_decay_5y__xgb_v2_cal"])
    for m, label in [
        ("xgb_v2_cal", "XGB v2 (bagged+cal)"),
        ("lgbm_v2_cal", "LGBM v2 (native-Q+cal)"),
        ("resmlp_v2_cal", "ResMLP v2 (Huber+cal)"),
        ("causal_tcn_v2_cal", "Causal TCN v2"),
        ("val_stacked_ensemble", "Val-Stacked Ensemble"),
        ("prequential_hedge_meta", "Prequential Hedge"),
        ("disagreement_gated_ens", "Disagreement-Gated Ens"),
    ]:
        y = np.cumsum(xp_by_h["5d"][f"exp_decay_5y__{m}"])
        ax.plot(d5, y, label=label, linewidth=1.6)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Historical Drift Null (0 XP)")
    ax.set_title("Exp 05 (5d, 2015–2026): Cumulative Game Engine v2 XP — exp_decay_5y")
    ax.set_ylabel("Cumulative XP (strictly proper relative score)")
    ax.legend(loc="best", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    uris.append(_save_fig_gcs(fig, gcs, f"exp05_5d_cum_xp_{run_tag}.png"))

    # Chart 2: Policy comparison Brier Skill across 1d / 5d / 20d for best models
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    for ax_i, h_key in zip(axes, ("1d", "5d", "20d"), strict=True):
        led = all_res[h_key]["ledgers"]
        x = np.arange(len(POLICIES))
        w = 0.25
        for k, (m, col) in enumerate([("xgb_v2_cal", "#1f77b4"), ("lgbm_v2_cal", "#ff7f0e"), ("val_stacked_ensemble", "#2ca02c")]):
            vals = [float(led[f"{pol}__{m}"].get("brier_skill", 0.0) or 0.0) for pol in POLICIES]
            ax_i.bar(x + (k - 1) * w, vals, width=w, label=m, color=col)
        ax_i.axhline(0.0, color="black", linewidth=0.8)
        ax_i.set_xticks(x)
        ax_i.set_xticklabels(["Exp", "R10", "R15", "Dec5y"], fontsize=8)
        ax_i.set_title(f"{h_key} Brier Skill (2015–2026)")
        ax_i.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.suptitle("Exp 05 Window & Forgetting Policy Comparison (vs Drift Null)")
    uris.append(_save_fig_gcs(fig, gcs, f"exp05_policy_brier_skill_{run_tag}.png"))

    # Chart 3: Latest probabilistic price scenario fan chart
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    xs, p10, p25, p50, p75, p90 = [], [], [], [], [], []
    ref0 = None
    for idx, h_key in enumerate(("1d", "5d", "20d")):
        sc = all_res[h_key]["latest_briefing"].get("price_scenarios", {})
        if not sc:
            continue
        if ref0 is None:
            ref0 = sc["ref_price"]
        xs.append(idx)
        p10.append(sc["p10_price"])
        p25.append(sc["p25_price"])
        p50.append(sc["p50_price"])
        p75.append(sc["p75_price"])
        p90.append(sc["p90_price"])
    if xs:
        ax.fill_between(xs, p10, p90, color="#9ecae1", alpha=0.5, label="P10–P90")
        ax.fill_between(xs, p25, p75, color="#3182bd", alpha=0.55, label="P25–P75")
        ax.plot(xs, p50, "o-", color="#08306b", linewidth=2, label="P50 Median")
        if ref0 is not None:
            ax.axhline(ref0, color="gray", linestyle="--", linewidth=1, label=f"Ref ${ref0:.0f}")
        ax.set_xticks(xs)
        ax.set_xticklabels(["1d", "5d", "20d"])
        ax.set_ylabel("GC=F Price Scenario ($/oz)")
        ax.set_title("Exp 05 Probabilistic Forecast Scenarios (Val-Stacked Ensemble)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    uris.append(_save_fig_gcs(fig, gcs, f"exp05_scenario_fan_{run_tag}.png"))
    return uris


def _render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Exp 05 — Multi-Decade (2015–2026) Smarter Models & Window Sensitivity Report",
        "",
        f"**Run Tag:** `{summary['run_tag']}`  ",
        f"**Executed At (UTC):** `{summary['executed_at_utc']}`  ",
        f"**Feature Store v2 URI:** `{summary['feature_store_uri']}` (`SHA-256: {summary['feature_store_sha256']}`)  ",
        f"**Compute Device:** `{summary['device']}`  ",
        f"**Charts:** {', '.join(f'`{u}`' for u in summary['chart_uris'])}",
        "",
    ]
    for h_key in ("1d", "5d", "20d"):
        hr = summary["horizons"][h_key]
        lines.extend([
            f"## Horizon `{h_key}` (`eval_years=2015..2026`, `n_features={hr['n_features']}`, neural updated `{hr['neural_weights_changed']}`)",
            "",
            "| Policy & Model | n_eff | Cum XP | Brier Skill | LogLoss Skill | Huber Skill | Pinball Skill | ECE | Boot p(XP>0) | Gate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for key in sorted(hr["ledgers"], key=lambda k: float(hr["ledgers"][k].get("cum_xp", -1e9)), reverse=True):
            s = hr["ledgers"][key]
            if s.get("n_obs", 0) == 0:
                continue
            lines.append(
                f"| `{key}` | `{s['n_obs']}` | `{s['cum_xp']}` | `{s['brier_skill']}` | `{s['logloss_skill']}` "
                f"| `{s['huber_skill']}` | `{s['pinball_skill']}` | `{s['ece_adapt']}` | `{s['p_boot_xp_gt_0']}` "
                f"| `{'PASS' if s['promotion_gate_pass'] else 'REJECT'}` |"
            )
        lines.extend([
            "",
            f"- **Top Features (XGB `exp_decay_5y`):** `{', '.join(f['feature'] for f in hr['top_15_features_xgb_exp_decay'][:8])}`",
            f"- **Regime Breakdown (`exp_decay_5y` Ensemble):** `{json.dumps(hr['regime_summary_exp_decay_ens'])}`",
            "",
        ])

    ci5 = summary["collective_intelligence"]["5d"]
    ci20 = summary["collective_intelligence"]["20d"]
    lines.extend([
        "## Phase E Collective Intelligence (`5d` & `20d`)",
        "",
        f"- **`5d` (`n={ci5['n_common_5agent_steps']}`, `K_eff={ci5['effective_independent_agents_k_eff']}`):** Consensus Brier `{ci5['consensus_brier_common_window']}` vs strongest `{ci5['strongest_individual_agent']}` (`{ci5['agent_brier_common_window']}`) | NW HAC: `{json.dumps(ci5['newey_west_tests'])}`",
        f"- **`20d` (`n={ci20['n_common_5agent_steps']}`, `K_eff={ci20['effective_independent_agents_k_eff']}`):** Consensus Brier `{ci20['consensus_brier_common_window']}` vs strongest `{ci20['strongest_individual_agent']}` (`{ci20['agent_brier_common_window']}`) | NW HAC: `{json.dumps(ci20['newey_west_tests'])}`",
        "",
        "## Latest Research Briefing (Non-Trading)",
        "",
    ])
    for h_key in ("1d", "5d", "20d"):
        b = summary["horizons"][h_key]["latest_briefing"]
        if not b:
            continue
        ps = b["price_scenarios"]
        lines.append(
            f"- **`{h_key}`** (as of `{b['as_of_date']}`, ref `${ps['ref_price']:.2f}`, `weights={b['ens_weights']}`): "
            f"`P(down)={b['probs']['down']}`, `P(flat)={b['probs']['flat']}`, `P(up)={b['probs']['up']}` | "
            f"`P10=${ps['p10_price']:.2f}`, `P50=${ps['p50_price']:.2f}`, `P90=${ps['p90_price']:.2f}`, `E[P]=${ps['expected_price_jensen']:.2f}`."
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp 05 smarter multi-decade cloud experiment.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    parser.add_argument("--feature-store-version", default="v2")
    args = parser.parse_args()

    gcs = GCSStore(bucket=args.bucket)
    fs_uri = gcs.feature_store_uri("daily_mtf_macro_enriched.parquet", version=args.feature_store_version)
    if not gcs.exists(fs_uri):
        raise FileNotFoundError(f"Feature store v2 missing at {fs_uri}")
    fs_sha = gcs.sha256_of_uri(fs_uri)
    df = gcs.read_parquet_polars(fs_uri).to_pandas()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")

    run_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[EXP05] Loaded v2 ({len(df)} rows, {len(df.columns)} cols, device={device}, run_tag={run_tag})", flush=True)

    horizons_out: dict[str, Any] = {}
    xp_by_h: dict[str, dict[str, list[float]]] = {}
    dates_by_h: dict[str, dict[str, list[str]]] = {}
    for h in (1, 5, 20):
        print(f"[EXP05] === Horizon {h}d (2015-2026 x 4 policies) ===", flush=True)
        hr, xps, dts = _run_horizon_exp05(df, h, gcs, run_tag)
        horizons_out[f"{h}d"] = hr
        xp_by_h[f"{h}d"] = xps
        dates_by_h[f"{h}d"] = dts

    ci5 = run_collective_intel_experiment(df, horizon_days=5)
    p5 = ci5.pop("panel_df")
    gcs.write_parquet_pandas(p5, gcs.collective_uri(run_tag, "disagreement/panel_5d.parquet"))
    ci20 = run_collective_intel_experiment(df, horizon_days=20)
    p20 = ci20.pop("panel_df")
    gcs.write_parquet_pandas(p20, gcs.collective_uri(run_tag, "disagreement/panel_20d.parquet"))

    chart_uris = _make_charts(horizons_out, xp_by_h, dates_by_h, gcs, run_tag)
    summary = {
        "run_tag": run_tag,
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "feature_store_uri": fs_uri,
        "feature_store_sha256": fs_sha,
        "device": device,
        "chart_uris": chart_uris,
        "horizons": horizons_out,
        "collective_intelligence": {"5d": ci5, "20d": ci20},
    }
    gcs.write_json(gcs.report_uri(f"gold_exp05_{run_tag}.json"), summary)
    gcs.write_text(gcs.report_uri("gold_exp05_smarter_models_report.md"), _render_report(summary))
    print(json.dumps({"status": "EXP05_COMPLETED", "run_tag": run_tag, "charts": chart_uris}), flush=True)


if __name__ == "__main__":
    main()
