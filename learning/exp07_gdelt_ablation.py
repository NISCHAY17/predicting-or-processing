"""Exp 07a — GDELT 2.0 Events Ablation (Feature Store v4 vs v3) on 1d, 5d, 20d (`2015–2026`).

Runs strictly in parallel on `us-east1` (`4/12` vCPU). First builds `datasets/feature_store/v4/`
(strictly joining `gdelt_events_daily_2015_2026.parquet` lagged `+1 BDay`), then runs the EXACT
same Exp 06 `exp_decay_5y` pipeline with the 10 new GDELT geopolitical/tone/conflict columns so
every XP/Brier/Huber/Pinball difference vs Exp 06 is a clean controlled single-factor ablation!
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
from feature_store.build_v4_gdelt import build_feature_store_v4
from learning.champion_challenger import _paired_block_bootstrap_p_value
from learning.exp05_smarter_runner import _impute_fit_transform, _rf
from learning.exp06_models import (
    CatBoostMultiHead,
    DiscountedPrequentialHedge,
    HARVolForecaster,
    TwoRegimeSoftMoE,
)
from learning.exp06_runner import _calibrate_member, _prepare_v3_features
from learning.game_engine_v2 import HorizonLedgerV2, adaptive_ece_3class
from learning.multi_horizon_models import HistoricalDriftNull, ensure_non_crossing
from learning.smarter_models import (
    LGBMMultiHeadV2,
    XGBMultiHeadV2,
    fit_simplex_ensemble_weights,
    make_exp_decay_weights,
)

GDELT_COLS = [
    "gdelt_tone_mean", "gdelt_tone_std", "gdelt_goldstein_mean",
    "gdelt_conflict_share", "gdelt_force_share", "gdelt_log_mentions",
    "gdelt_major_tone_mean", "gdelt_tone_z60", "gdelt_conflict_z60",
    "is_avail_gdelt_ev",
]


def run_gdelt_ablation(gcs: GCSStore) -> dict[str, Any]:
    fs_manifest = build_feature_store_v4(gcs, src_version="v3", dst_version="v4")
    df = gcs.read_parquet_polars(fs_manifest["dataset_uri"]).to_pandas()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    run_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[EXP07A-GDELT] Loaded v4 ({len(df)} rows, {len(df.columns)} cols, device={device})", flush=True)

    results: dict[str, Any] = {}
    for h in (1, 5, 20):
        work, base_cols = _prepare_v3_features(df, h)
        valid = work.dropna(subset=["_r_exc_h", "_y_cls_h", "_sig_h", "rvol_10d_bps"]).reset_index(drop=True)
        years = sorted(int(y) for y in valid["year"].unique())
        # Start ablation at 2016 so GDELT (starts 2015-02-18) has ~1y history inside fit/val!
        eval_years = [y for y in years if y >= 2016]
        h_label = f"{h}d"
        har_cols = [c for c in ("har_log_bv_d", "har_log_bv_w", "har_log_bv_m", "m5j_log_jump", "fred_gvz") if c in valid.columns]
        X_har_all = valid[har_cols].to_numpy(dtype=float) if har_cols else np.zeros((len(valid), 1), dtype=float)
        y_har_all = valid["_target_har_log_rv"].to_numpy(dtype=float)

        gdelt_present = [c for c in GDELT_COLS if c in valid.columns and c not in base_cols]
        ablation_out: dict[str, Any] = {}
        for mode, cols in (("no_gdelt_v3_ctrl", base_cols), ("with_gdelt_v4", base_cols + gdelt_present)):
            X_all_raw = valid[cols].to_numpy(dtype=float)
            ledgers = {
                m: HorizonLedgerV2(agent_name=f"{mode}__{m}", horizon=h_label)
                for m in ("xgb", "lgb", "cat", "ens", "moe", "hedge")
            }
            xp_s: dict[str, list[float]] = {k: [] for k in ledgers}
            p_c: dict[str, list[np.ndarray]] = {k: [] for k in ledgers}
            y_c: dict[str, list[int]] = {k: [] for k in ledgers}
            hedge = DiscountedPrequentialHedge(n_models=4, eta=0.35, zeta=0.985)
            fi_acc = np.zeros(len(cols), dtype=float)
            fi_n = 0

            for ty in eval_years:
                yr = valid["year"].to_numpy()
                tr_full = np.where(yr < ty)[0]
                te_idx = np.where(yr == ty)[0]
                if len(tr_full) < 400 or len(te_idx) < h:
                    continue
                tr_p = tr_full[:-h]
                sp = int(len(tr_p) * 0.80)
                fit_idx, val_idx, step_te = tr_p[: sp - h], tr_p[sp:], te_idx[::h]
                if len(fit_idx) < 250 or len(val_idx) < 40 or len(step_te) < 1:
                    continue

                Xf, Xv = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[val_idx])
                _, Xt = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[step_te])
                ycf, ycv, yct = valid.iloc[fit_idx]["_y_cls_h"].to_numpy(int), valid.iloc[val_idx]["_y_cls_h"].to_numpy(int), valid.iloc[step_te]["_y_cls_h"].to_numpy(int)
                yef, yev, yet = valid.iloc[fit_idx]["_r_exc_h"].to_numpy(float), valid.iloc[val_idx]["_r_exc_h"].to_numpy(float), valid.iloc[step_te]["_r_exc_h"].to_numpy(float)
                s_val_led, s_te_led = valid.iloc[val_idx]["_sig_h"].to_numpy(float), valid.iloc[step_te]["_sig_h"].to_numpy(float)
                har = HARVolForecaster(alpha=20.0).fit(X_har_all[fit_idx], y_har_all[fit_idx])
                sf, sv, st = har.predict_sigma(X_har_all[fit_idx], h), har.predict_sigma(X_har_all[val_idx], h), har.predict_sigma(X_har_all[step_te], h)
                hs = max(float(np.nanmedian(sf)), 1e-4)
                sw = make_exp_decay_weights(len(fit_idx), 1260.0)

                drift = HistoricalDriftNull().fit(np.concatenate([ycf, ycv]), np.concatenate([yef, yev]))
                nv, nt = drift.predict(len(val_idx), s_val_led), drift.predict(len(step_te), s_te_led)

                xm = XGBMultiHeadV2(hs, 42 + ty, 2).fit(Xf, ycf, yef, Xv, ycv, yev, sw)
                xpv, xmv, xqv, xpt, xmt, xqt = _calibrate_member(xm.predict(Xv), xm.predict(Xt), nv, nt, ycv, yev, sv, st)
                fi_acc += xm.feature_importances()
                fi_n += 1

                gm = LGBMMultiHeadV2(hs, 42 + ty, 2).fit(Xf, ycf, yef, sw)
                lpv, lmv, lqv, lpt, lmt, lqt = _calibrate_member(gm.predict(Xv), gm.predict(Xt), nv, nt, ycv, yev, sv, st)

                cm = CatBoostMultiHead(hs, 42 + ty, 2).fit(Xf, ycf, yef, sw)
                cpv, cmv, cqv, cpt, cmt, cqt = _calibrate_member(cm.predict(Xv), cm.predict(Xt), nv, nt, ycv, yev, sv, st)

                mv_p, mt_p = [nv.probs_3, xpv, lpv, cpv], [nt.probs_3, xpt, lpt, cpt]
                mt_m, mt_q = [nt.pred_ret_excess, xmt, lmt, cmt], [nt.quantiles_excess, xqt, lqt, cqt]
                w = fit_simplex_ensemble_weights(mv_p, ycv, l2_to_uniform=0.02)
                ep = np.tensordot(w, np.stack(mt_p, 0), (0, 0))
                em = np.tensordot(w, np.stack(mt_m, 0), (0, 0))
                eq = ensure_non_crossing(np.tensordot(w, np.stack(mt_q, 0), (0, 0)))

                ac_v = valid.iloc[val_idx]["abs_corr_au_ry_60"].fillna(0.0).to_numpy(float) if "abs_corr_au_ry_60" in valid.columns else np.zeros(len(val_idx))
                ac_t = valid.iloc[step_te]["abs_corr_au_ry_60"].fillna(0.0).to_numpy(float) if "abs_corr_au_ry_60" in valid.columns else np.zeros(len(step_te))
                moe = TwoRegimeSoftMoE(0.10).fit(mv_p, np.column_stack([np.log(np.maximum(sv, 1e-4)), ac_v]), ycv, w)
                mp = moe.predict(mt_p, np.column_stack([np.log(np.maximum(st, 1e-4)), ac_t]))
                mm = moe.predict_scalar(mt_m, np.column_stack([np.log(np.maximum(st, 1e-4)), ac_t]))
                mq = ensure_non_crossing(moe.predict_scalar(mt_q, np.column_stack([np.log(np.maximum(st, 1e-4)), ac_t])))

                hpl, hml, hql = [], [], []
                for j in range(len(step_te)):
                    rp = [a[j] for a in mt_p]
                    hpl.append(hedge.combine(rp))
                    hml.append(float(np.dot(hedge.weights, [a[j] for a in mt_m])))
                    hql.append(np.tensordot(hedge.weights, np.stack([a[j] for a in mt_q], 0), (0, 0)))
                    hedge.update(rp, int(yct[j]))

                for mn, (pm, mmx, qmx) in {
                    "xgb": (xpt, xmt, xqt), "lgb": (lpt, lmt, lqt), "cat": (cpt, cmt, cqt),
                    "ens": (ep, em, eq), "moe": (mp, mm, mq),
                    "hedge": (np.asarray(hpl), np.asarray(hml), ensure_non_crossing(np.asarray(hql))),
                }.items():
                    mms = np.nan_to_num(mmx, nan=0.0, posinf=0.0, neginf=0.0)
                    qms = ensure_non_crossing(np.nan_to_num(qmx, nan=0.0, posinf=0.0, neginf=0.0))
                    for j in range(len(step_te)):
                        xpd = ledgers[mn].record_step(pm[j], float(mms[j]), qms[j], nt.probs_3[j], float(nt.pred_ret_excess[j]), nt.quantiles_excess[j], float(yet[j]), int(yct[j]), float(s_te_led[j]))
                        xp_s[mn].append(float(xpd))
                        p_c[mn].append(pm[j])
                        y_c[mn].append(int(yct[j]))

            mode_sum = {}
            for mn, led in ledgers.items():
                s = led.summary()
                arr = np.asarray(xp_s[mn], float)
                s["p_boot_xp_gt_0"] = _rf(_paired_block_bootstrap_p_value(arr, 1500, 42 + h, max(5, 20 // h)) if len(arr) >= 20 else 1.0, 4)
                s["ece_adapt"] = _rf(adaptive_ece_3class(np.asarray(p_c[mn]), np.asarray(y_c[mn])) if p_c[mn] else 1.0, 4)
                mode_sum[mn] = s
            g_fi = []
            if fi_n > 0 and mode == "with_gdelt_v4":
                fm = fi_acc / fi_n
                g_fi = [{"feature": cols[i], "gain_share": _rf(float(fm[i]), 5)} for i in range(len(cols)) if cols[i] in gdelt_present]
            ablation_out[mode] = {"ledgers": mode_sum, "gdelt_feature_importance": sorted(g_fi, key=lambda r: float(r["gain_share"] or 0.0), reverse=True)}
            print(f"[EXP07A | {h_label} | {mode}] hedge_xp={mode_sum['hedge']['cum_xp']} moe_xp={mode_sum['moe']['cum_xp']} cat_xp={mode_sum['cat']['cum_xp']}", flush=True)
        results[h_label] = ablation_out

    summary = {"run_tag": run_tag, "fs_v4_sha256": fs_manifest["dataset_sha256"], "ablation_2016_2026": results}
    gcs.write_json(gcs.report_uri(f"exp07a_gdelt_ablation_{run_tag}.json"), summary)
    print(json.dumps({"status": "EXP07A_COMPLETED", "run_tag": run_tag}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled GDELT v4 vs v3 ablation.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", "pop-research-nidal-dev-66b40"))
    args = parser.parse_args()
    run_gdelt_ablation(GCSStore(bucket=args.bucket))


if __name__ == "__main__":
    main()
