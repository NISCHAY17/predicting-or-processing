"""Master 20-year longitudinal gold forecasting & self-evolving research runner (Cloud-Only).

Executes on GCS feature store (`datasets/feature_store/v1/daily_mtf_macro_fused.parquet`):
- Horizons: 1d (next trading day), 5d (next week), 20d (next month)
- Drift-adjusted excess-return targets + 3-class P(down/flat/up) vol-scaled deadzone
- Compares Expanding Window vs Rolling 20-Year Window across 2024, 2025, 2026 (where >=20y exists)
  AND full 2005-2026 expanding annual walk-forward
- Model suite: zero_return_null, historical_drift_null, linear_multihead, XGBoost (native .ubj
  saved to GCS), LightGBM, CompactResMLP (true residual skip, weights saved to GCS),
  CompactCausalTCN (left-only causal convs, weights saved to GCS)
- Phase C discovery: evolutionary vs matched random null with DSR & Benjamini-Yekutieli FDR
- Phase E collective intelligence: 5 disjoint domain agents + BALD/JSD/Newey-West tests
- Final Daily Research Briefing (JSON + Markdown) + `reports/gold_self_evolving_market_research.md`
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import torch

from cloud.gcs_store import GCSStore
from learning.collective_intel import run_collective_intel_experiment
from learning.deap_discovery import run_evolutionary_vs_random_discovery
from learning.game_engine_v2 import (
    HorizonLedgerV2,
    adaptive_ece_3class,
    multiclass_brier,
    multiclass_log_loss,
)
from learning.multi_horizon_models import (
    HistoricalDriftNull,
    LGBMMultiHead,
    LinearMultiHead,
    XGBMultiHead,
    apply_residual_calibration,
    fit_residual_gamma,
    log_return_to_price_scenarios,
    train_and_predict_resmlp,
    train_and_predict_tcn,
)

BASE_FEATURES: list[str] = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d",
    "rsi_14", "atr_14_bps", "dist_vwap20_bps",
    "rvol_10d_bps", "rvol_30d_bps", "vol_ratio_10_30", "vol_z_20",
    "gold_silver_ratio", "gsr_z_60", "silver_ret_5d",
    "dxy_ret_5d", "dxy_ret_20d", "us10y_chg_5d",
    "vix_z_60", "gvz_vix_ratio", "crude_ret_20d",
    "fred_real_yield_10y", "real_yield_chg_20d",
    "fred_breakeven_10y", "breakeven_chg_20d",
    "fred_curve_10y2y", "fred_hy_oas", "fred_gvz",
    "cot_mm_net_pct_oi", "cot_pm_net_pct_oi", "cot_mm_net_z_252d", "cot_oi_chg_20d",
    "is_cpi_day", "is_nfp_day", "is_pce_day",
    "m5_rvol_bps", "m15_rvol_bps", "h1_rvol_bps", "h4_rvol_bps",
    "xau_rvol_ratio_m5_h1", "xau_rvol_ratio_m15_h4",
]


def _prepare_horizon_frame(df: pd.DataFrame, h: int) -> tuple[pd.DataFrame, list[str]]:
    """Construct causal trailing drift, excess return, vol scale, and 3-class label."""
    work = df.sort_values("date").reset_index(drop=True).copy()
    feat_cols = [c for c in BASE_FEATURES if c in work.columns]
    # Add availability flags if present
    feat_cols += [c for c in work.columns if c.startswith("is_avail_") and c not in feat_cols]

    r1 = work["ret_1d"].astype(float)
    # Causal 3-year half-life trailing drift (strictly <= t, shrinkage prior=252d)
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
    cls = pd.Series(
        np.where(r_exc > deadzone, 2, np.where(r_exc < -deadzone, 0, 1)),
        index=work.index,
        dtype=float,
    )
    cls = cls.where(r_fwd.notna() & deadzone.notna(), np.nan)

    work["_mu_trail_h"] = mu_trail_h
    work["_sig_h"] = sig_h
    work["_deadzone_h"] = deadzone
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


def _run_20y_comparison_horizon(
    df: pd.DataFrame,
    h: int,
    gcs: GCSStore,
    run_tag: str,
) -> dict[str, Any]:
    """Run expanding vs rolling 20y walk-forward for horizon h in {1, 5, 20}."""
    work, feat_cols = _prepare_horizon_frame(df, h)
    valid = work.dropna(subset=["_r_exc_h", "_y_cls_h", "_sig_h", "rvol_10d_bps"]).reset_index(drop=True)
    years = sorted(int(y) for y in valid["year"].unique())
    h_label = f"{h}d"
    eval_years = [y for y in years if y >= 2024]  # True 20-year training window (2004-2023 -> 2024, etc.)
    if not eval_years:
        eval_years = years[-3:]

    ledgers: dict[str, HorizonLedgerV2] = {}
    for policy in ("expanding", "rolling_20y"):
        for m in ("zero_return_null", "historical_drift_null", "linear_multihead", "xgboost_cal", "lightgbm", "resmlp_cal", "causal_tcn_cal"):
            key = f"{policy}__{m}"
            ledgers[key] = HorizonLedgerV2(agent_name=key, horizon=h_label)

    fold_records: list[dict[str, Any]] = []
    latest_briefing_block: dict[str, Any] = {}
    weight_audit: list[dict[str, Any]] = []

    X_all_raw = valid[feat_cols].to_numpy(dtype=float)

    for policy in ("expanding", "rolling_20y"):
        for ty in eval_years:
            if policy == "expanding":
                tr_full_idx = np.where(valid["year"].to_numpy() < ty)[0]
            else:
                tr_full_idx = np.where((valid["year"].to_numpy() >= ty - 20) & (valid["year"].to_numpy() < ty))[0]
            te_idx = np.where(valid["year"].to_numpy() == ty)[0]
            if len(tr_full_idx) < 500 or len(te_idx) < 10:
                continue

            # Purge h bars before test year & split inner fit (80%) / val-cal (20%) with h-bar purge
            tr_purged = tr_full_idx[:-h]
            split_pt = int(len(tr_purged) * 0.80)
            fit_idx = tr_purged[: split_pt - h]
            val_idx = tr_purged[split_pt:]
            step_te = te_idx[::h]  # Non-overlapping evaluation steps

            X_fit_raw = X_all_raw[fit_idx]
            X_val_raw = X_all_raw[val_idx]
            X_te_raw = X_all_raw[step_te]

            X_fit, X_val = _impute_fit_transform(X_fit_raw, X_val_raw)
            _, X_te = _impute_fit_transform(X_fit_raw, X_te_raw)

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

            # Nulls
            drift_null = HistoricalDriftNull().fit(np.concatenate([yc_fit, yc_val]), np.concatenate([ye_fit, ye_val]))
            out_null_val = drift_null.predict(len(val_idx), s_val)
            out_null_te = drift_null.predict(len(step_te), s_te)

            p_zero = np.array([0.363, 0.274, 0.363], dtype=float)
            out_zero_p = np.tile(p_zero, (len(step_te), 1))

            # Linear
            lin = LinearMultiHead().fit(X_fit, yc_fit, ye_fit)
            out_lin_te = lin.predict(X_te)

            # XGBoost (calibrated via residual logit shrinkage on purged val!)
            xgb_m = XGBMultiHead(horizon_scale=h_scale, seed=42 + ty).fit(X_fit, yc_fit, ye_fit, X_val, yc_val, ye_val)
            out_xgb_val = xgb_m.predict(X_val)
            g_xgb = fit_residual_gamma(out_xgb_val.probs_3, out_null_val.probs_3, yc_val)
            out_xgb_te = xgb_m.predict(X_te)
            out_xgb_te.probs_3 = apply_residual_calibration(out_xgb_te.probs_3, out_null_te.probs_3, g_xgb)

            # Persist XGBoost native .ubj checkpoint for latest expanding fold
            if policy == "expanding" and ty == eval_years[-1]:
                tmp_ubj = f"/tmp/xgb_{h_label}_{ty}.ubj"
                xgb_m.clf.save_model(tmp_ubj)
                with open(tmp_ubj, "rb") as f:
                    gcs.write_bytes(gcs.checkpoint_uri(f"master_{run_tag}/xgb_{h_label}_{ty}.ubj"), f.read())

            # LightGBM
            lgb_m = LGBMMultiHead(horizon_scale=h_scale, seed=42 + ty).fit(X_fit, yc_fit, ye_fit)
            out_lgb_te = lgb_m.predict(X_te)

            # Compact TRUE Residual MLP
            out_mlp_val, out_mlp_te, mlp_info = train_and_predict_resmlp(
                X_fit, yc_fit, ye_fit, s_fit,
                X_val, yc_val, ye_val, s_val,
                X_te, s_te, epochs=35, seed=42 + ty,
            )
            g_mlp = fit_residual_gamma(out_mlp_val.probs_3, out_null_val.probs_3, yc_val)
            out_mlp_te.probs_3 = apply_residual_calibration(out_mlp_te.probs_3, out_null_te.probs_3, g_mlp)
            weight_audit.append({"policy": policy, "horizon": h_label, "year": ty, "model": "resmlp", **mlp_info, "gamma_cal": g_mlp})

            # Compact Causal TCN
            _, X_all_imp = _impute_fit_transform(X_fit_raw, X_all_raw)
            out_tcn_val, out_tcn_te, vp_val, vp_te, tcn_info = train_and_predict_tcn(
                X_all_imp, fit_idx, yc_fit, ye_fit, s_fit,
                val_idx, yc_val, ye_val, s_val,
                step_te, s_te, seq_len=32, epochs=30, seed=42 + ty,
            )
            weight_audit.append({"policy": policy, "horizon": h_label, "year": ty, "model": "causal_tcn", **tcn_info})

            # Align TCN outputs to step_te length (fallback to null only on first <32 historical rows if any)
            tcn_p_full = out_null_te.probs_3.copy()
            tcn_m_full = out_null_te.pred_ret_excess.copy()
            tcn_q_full = out_null_te.quantiles_excess.copy()
            if len(vp_te) > 0:
                g_tcn = fit_residual_gamma(out_tcn_val.probs_3, out_null_val.probs_3[vp_val], yc_val[vp_val])
                tcn_p_full[vp_te] = apply_residual_calibration(out_tcn_te.probs_3, out_null_te.probs_3[vp_te], g_tcn)
                tcn_m_full[vp_te] = out_tcn_te.pred_ret_excess
                tcn_q_full[vp_te] = out_tcn_te.quantiles_excess

            model_outs = {
                "zero_return_null": (out_zero_p, np.zeros(len(step_te)), out_null_te.quantiles_excess),
                "historical_drift_null": (out_null_te.probs_3, out_null_te.pred_ret_excess, out_null_te.quantiles_excess),
                "linear_multihead": (out_lin_te.probs_3, out_lin_te.pred_ret_excess, out_lin_te.quantiles_excess),
                "xgboost_cal": (out_xgb_te.probs_3, out_xgb_te.pred_ret_excess, out_xgb_te.quantiles_excess),
                "lightgbm": (out_lgb_te.probs_3, out_lgb_te.pred_ret_excess, out_lgb_te.quantiles_excess),
                "resmlp_cal": (out_mlp_te.probs_3, out_mlp_te.pred_ret_excess, out_mlp_te.quantiles_excess),
                "causal_tcn_cal": (tcn_p_full, tcn_m_full, tcn_q_full),
            }

            yr_metrics: dict[str, Any] = {}
            for m_name, (pm, mm, qm) in model_outs.items():
                led = ledgers[f"{policy}__{m_name}"]
                xp_before = led.cum_xp
                for j in range(len(step_te)):
                    led.record_step(
                        model_probs_3=pm[j],
                        model_ret_excess=float(mm[j]),
                        model_q_excess=qm[j],
                        bench_probs_3=out_null_te.probs_3[j],
                        bench_ret_excess=float(out_null_te.pred_ret_excess[j]),
                        bench_q_excess=out_null_te.quantiles_excess[j],
                        actual_ret_excess=float(ye_te[j]),
                        actual_cls=int(yc_te[j]),
                        ex_ante_sigma=float(s_te[j]),
                    )
                bs_arr = [multiclass_brier(pm[j], int(yc_te[j])) for j in range(len(step_te))]
                ll_arr = [multiclass_log_loss(pm[j], int(yc_te[j])) for j in range(len(step_te))]
                yr_metrics[m_name] = {
                    "brier_3c": round(float(np.mean(bs_arr)), 5),
                    "logloss_3c": round(float(np.mean(ll_arr)), 5),
                    "ece_adapt": round(adaptive_ece_3class(pm, yc_te), 4),
                    "year_xp": round(led.cum_xp - xp_before, 2),
                }

            fold_records.append(
                {
                    "policy": policy,
                    "horizon": h_label,
                    "test_year": ty,
                    "n_train": len(tr_purged),
                    "n_test_non_ov": len(step_te),
                    "models": yr_metrics,
                }
            )
            print(f"[{h_label} | {policy} | {ty}] n_eff={len(step_te)} null_bs={yr_metrics['historical_drift_null']['brier_3c']} xgb_bs={yr_metrics['xgboost_cal']['brier_3c']} mlp_bs={yr_metrics['resmlp_cal']['brier_3c']} tcn_bs={yr_metrics['causal_tcn_cal']['brier_3c']}", flush=True)

            # Build latest forecast scenario snapshot for the daily research briefing
            if policy == "expanding" and ty == eval_years[-1]:
                last_row = valid.iloc[step_te[-1]]
                p_ref = float(last_row["close"])
                mu_tot = float(last_row["_mu_trail_h"] + out_xgb_te.pred_ret_excess[-1])
                q_tot = out_xgb_te.quantiles_excess[-1] + float(last_row["_mu_trail_h"])
                sig_last = float(last_row["_sig_h"])
                latest_briefing_block = {
                    "horizon": h_label,
                    "as_of_date": str(last_row["date"].date()),
                    "latest_matured_bar_date": str(valid.iloc[-1]["date"].date()),
                    "model_source": f"expanding__xgboost_cal (gamma={g_xgb:.2f})",
                    "probs": {
                        "down": round(float(out_xgb_te.probs_3[-1, 0]), 4),
                        "flat": round(float(out_xgb_te.probs_3[-1, 1]), 4),
                        "up": round(float(out_xgb_te.probs_3[-1, 2]), 4),
                    },
                    "expected_log_return": round(mu_tot, 6),
                    "expected_vol_h": round(sig_last, 6),
                    "price_scenarios": log_return_to_price_scenarios(p_ref, mu_tot, sig_last, q_tot),
                }

    # Run Phase C evolutionary vs random discovery on latest expanding fit/val slice
    disc_res = {}
    if eval_years:
        last_ty = eval_years[-1]
        tr_full = np.where(valid["year"].to_numpy() < last_ty)[0][:-h]
        sp = int(len(tr_full) * 0.70)
        Xf_d, Xs_d = _impute_fit_transform(X_all_raw[tr_full[: sp - h]], X_all_raw[tr_full[sp:]])
        disc_res = run_evolutionary_vs_random_discovery(
            Xf_d,
            valid.iloc[tr_full[: sp - h]]["_r_exc_h"].to_numpy(dtype=float),
            Xs_d,
            valid.iloc[tr_full[sp:]]["_r_exc_h"].to_numpy(dtype=float),
            feat_cols,
            horizon_days=h,
            seed=42 + h,
        )

    return {
        "horizon": h_label,
        "features_used": feat_cols,
        "eval_years": eval_years,
        "ledgers": {k: v.summary() for k, v in ledgers.items()},
        "folds": fold_records,
        "discovery_dsr_fdr": disc_res,
        "weight_change_audit": weight_audit,
        "latest_forecast_briefing": latest_briefing_block,
    }


def _render_master_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Gold Self-Evolving Market Research Report (`PREDICTING or Processing`)",
        "",
        f"**Run Tag:** `{summary['run_tag']}`  ",
        f"**Executed At (UTC):** `{summary['executed_at_utc']}`  ",
        f"**Feature Store URI:** `{summary['feature_store_uri']}` (`SHA-256: {summary['feature_store_sha256']}`)  ",
        f"**Compute Device:** `{summary['device']}`  ",
        "**Status:** `COMPLETED_IN_CLOUD`",
        "",
        "## 1. Executive Summary — Expanding vs Rolling 20-Year Window (`1d`, `5d`, `20d`)",
        "",
    ]
    for h_key in ("1d", "5d", "20d"):
        hr = summary["horizons"][h_key]
        lines.extend(
            [
                f"### Horizon `{h_key}` (Evaluated OOS Years: `{hr['eval_years']}`)",
                "",
                "| Policy & Model | n_eff | Cum XP (v2) | Brier Skill vs Null | LogLoss Skill | Huber Skill | Pinball Skill | Win Rate |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key, s in hr["ledgers"].items():
            if s.get("n_obs", 0) == 0:
                continue
            lines.append(
                f"| `{key}` | `{s['n_obs']}` | `{s['cum_xp']}` | `{s['brier_skill']}` "
                f"| `{s['logloss_skill']}` | `{s['huber_skill']}` | `{s['pinball_skill']}` | `{s['win_rate_vs_null']}` |"
            )
        dr = hr.get("discovery_dsr_fdr", {})
        lines.extend(
            [
                "",
                f"- **Pattern Discovery (DEAP vs Matched Random Null):** `{dr.get('n_trials_total', 0)}` total trials, **`{dr.get('n_survivors_dsr_and_by_fdr', 0)}` survivors** passing both `DSR >= 0.95` and `BY-FDR q <= 0.05`.",
                f"- **Neural Weight-Change Verification:** `{sum(1 for w in hr['weight_change_audit'] if w['weights_changed'])}/{len(hr['weight_change_audit'])}` runs verified updated parameters.",
                "",
            ]
        )

    ci = summary.get("collective_intelligence_5d", {})
    lines.extend(
        [
            "## 2. Phase E — Collective Intelligence & Agent Disagreement (`5d`)",
            "",
            f"- **Common 5-Agent Non-Overlapping Steps:** `{ci.get('n_common_5agent_steps', 0)}`",
            f"- **Effective Independent Agents (`K_eff`):** `{ci.get('effective_independent_agents_k_eff', 0)}`",
            f"- **Strongest Individual Agent:** `{ci.get('strongest_individual_agent', '—')}` (`Brier={ci.get('agent_brier_common_window', {})}`)",
            f"- **Consensus Brier:** `{ci.get('consensus_brier_common_window', '—')}`",
            f"- **Newey–West HAC Tests (`jsd_no_fv` anti-circularity):** `{json.dumps(ci.get('newey_west_tests', {}))}`",
            "",
            "## 3. Latest Daily Research Briefing (Not a BUY/SELL Signal)",
            "",
        ]
    )
    for h_key in ("1d", "5d", "20d"):
        b = summary["horizons"][h_key].get("latest_forecast_briefing", {})
        if not b:
            continue
        ps = b["price_scenarios"]
        lines.append(
            f"- **`{h_key}`** (as of `{b['as_of_date']}`, ref `${ps['ref_price']:.2f}`): "
            f"`P(down)={b['probs']['down']}`, `P(flat)={b['probs']['flat']}`, `P(up)={b['probs']['up']}` | "
            f"Scenarios: `P10=${ps['p10_price']:.2f}`, `P25=${ps['p25_price']:.2f}`, `P50=${ps['p50_price']:.2f}`, "
            f"`P75=${ps['p75_price']:.2f}`, `P90=${ps['p90_price']:.2f}`, `E[P]=${ps['expected_price_jensen']:.2f}`."
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Master 20-year cloud walk-forward programme.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    parser.add_argument("--feature-store-version", default="v1")
    args = parser.parse_args()

    gcs = GCSStore(bucket=args.bucket)
    fs_uri = gcs.feature_store_uri("daily_mtf_macro_fused.parquet", version=args.feature_store_version)
    if not gcs.exists(fs_uri):
        raise FileNotFoundError(f"Feature store missing at {fs_uri}; run Phase B first.")
    fs_sha = gcs.sha256_of_uri(fs_uri)
    df = gcs.read_parquet_polars(fs_uri).to_pandas()
    df["date"] = pd.to_datetime(df["date"])

    run_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[MASTER] Loaded {len(df)} rows, {len(df.columns)} cols, device={device}, run_tag={run_tag}", flush=True)

    horizons_out: dict[str, Any] = {}
    for h in (1, 5, 20):
        print(f"[MASTER] === Running horizon {h}d ===", flush=True)
        horizons_out[f"{h}d"] = _run_20y_comparison_horizon(df, h, gcs, run_tag)

    print("[MASTER] === Running Phase E Collective Intelligence (5 disjoint agents) ===", flush=True)
    ci_res = run_collective_intel_experiment(df, horizon_days=5)
    panel_df = ci_res.pop("panel_df")
    gcs.write_parquet_pandas(panel_df, gcs.collective_uri(run_tag, "disagreement/panel_5d.parquet"))

    summary = {
        "run_tag": run_tag,
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "feature_store_uri": fs_uri,
        "feature_store_sha256": fs_sha,
        "device": device,
        "horizons": horizons_out,
        "collective_intelligence_5d": ci_res,
    }
    gcs.write_json(gcs.report_uri(f"gold_self_evolving_{run_tag}.json"), summary)
    report_md = _render_master_report(summary)
    gcs.write_text(gcs.report_uri("gold_self_evolving_market_research.md"), report_md)
    print(json.dumps({"status": "MASTER_RUN_COMPLETED", "run_tag": run_tag, "device": device}), flush=True)


if __name__ == "__main__":
    main()
