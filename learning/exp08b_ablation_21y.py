"""Exp 08b — Leave-One-Feature-Group-Out Causal Ablation (2015–2026) + 21-Year Expanding Walk-Forward (2006–2026).

Answers two core research-paper questions on `us-west1` (in parallel with `Exp 07a` and `Exp 08a`):
1. **Leave-One-Group-Out Ablation (`1d`, `5d`, `20d`, `2015–2026`, `rolling_15y`):**
   Drops one domain feature family at a time while keeping the `HAR-RV + CQR` volatility forecaster
   and `har_cqr_drift_null` strictly constant, quantifying the true marginal contribution of:
   - CFTC COT positioning (`no_cot`)
   - FRED real yields / breakevens / GVZ / VIX / HY OAS (`no_fred_macro`)
   - Unrevised ALFRED CPI/PCE/NFP/UNRATE prints (`no_alfred_surp`)
   - Kaggle 6.8M-row intraday MTF & jump-robust rollups (`no_intraday_mtf_har`)
   - Cross-asset spreads & decoupling betas (`no_cross_asset`)
   - Official FOMC & macro event calendar flags (`no_fomc_cal`)
   - Classic daily price-only TA baseline (`price_only_minimal`)
2. **21-Year Extended History (`2006–2026`, `expanding` window, `1d`/`5d`/`20d`):**
   Tests generalization across GFC 2008, QE 2009–2011, 2013 Crash, 2015 Bear, COVID 2020,
   2022 Rate Shock, and 2024–2026 Bull (~260 non-overlapping `20d` observations vs `155`!).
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

from cloud.gcs_store import GCSStore
from learning.champion_challenger import _paired_block_bootstrap_p_value
from learning.exp05_smarter_runner import _impute_fit_transform, _rf
from learning.exp06_models import CatBoostMultiHead, DiscountedPrequentialHedge, HARVolForecaster
from learning.exp06_runner import _calibrate_member, _prepare_v3_features
from learning.exp08a_null_decomp import DecompLedger, build_har_cqr_drift_null
from learning.game_engine_v2 import adaptive_ece_3class
from learning.multi_horizon_models import HistoricalDriftNull, ensure_non_crossing
from learning.smarter_models import LGBMMultiHeadV2, XGBMultiHeadV2, fit_simplex_ensemble_weights

PRICE_ONLY_CORE = {
    "ret_1d", "ret_5d", "ret_20d", "ret_60d",
    "rsi_14", "rsi_14_chg_5d", "atr_14_bps", "dist_vwap20_bps",
    "rvol_10d_bps", "rvol_30d_bps", "vol_ratio_10_30", "rvol_term_10_60", "vol_z_20",
    "kaufman_er_20d", "price_ma50_z", "price_ma200_z", "ret_skew_20d", "ret_kurt_20d",
    "dist_high_60d", "dist_low_60d",
}


def _select_ablation_cols(base_cols: list[str], group: str) -> tuple[list[str], list[str]]:
    if group == "full_v3":
        return list(base_cols), []

    def _is_cot(c: str) -> bool:
        return c.startswith("cot_") or "cot" in c and c.startswith("is_avail_")

    def _is_alfred(c: str) -> bool:
        return c.startswith("alfred_")

    def _is_intraday(c: str) -> bool:
        return c.startswith(("m1_", "m5_", "m15_", "m30_", "h1_", "h4_", "m5j_", "h1j_", "har_", "xau_rvol_ratio_"))

    def _is_cross(c: str) -> bool:
        return c.startswith(("gold_silver", "gsr_", "silver_", "dxy_", "gold_minus_", "gld_", "tip_", "crude_", "us10y_", "beta_au_", "corr_au_", "abs_corr_au_", "resid_au_"))

    def _is_fomc_cal(c: str) -> bool:
        return c in {
            "is_cpi_day", "is_nfp_day", "is_pce_day", "is_fomc_day",
            "cpi_within_1d", "nfp_within_1d", "pce_within_1d", "fomc_within_1d",
        }

    def _is_fred_macro(c: str) -> bool:
        return c.startswith(("fred_", "real_yield_", "real_slope_", "real_rate_", "breakeven_", "be_slope_", "vix_", "gvz_", "hy_oas_"))

    if group == "price_only_minimal":
        kept = [c for c in base_cols if c in PRICE_ONLY_CORE]
        dropped = [c for c in base_cols if c not in PRICE_ONLY_CORE]
        return kept, dropped

    pred = {
        "no_cot": _is_cot,
        "no_alfred_surp": _is_alfred,
        "no_intraday_mtf_har": _is_intraday,
        "no_cross_asset": _is_cross,
        "no_fomc_cal": _is_fomc_cal,
        "no_fred_macro": _is_fred_macro,
    }[group]
    kept = [c for c in base_cols if not pred(c)]
    dropped = [c for c in base_cols if pred(c)]
    return kept, dropped


def _save_fig_gcs(fig: plt.Figure, gcs: GCSStore, filename: str) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    uri = gcs.report_uri(f"figures/{filename}")
    gcs.write_bytes(uri, buf.getvalue(), content_type="image/png")
    return uri


def _eval_config(
    valid: pd.DataFrame,
    cols: list[str],
    har_cols: list[str],
    h: int,
    eval_years: list[int],
    policy: str,
    n_seeds: int = 1,
    tag: str = "",
) -> tuple[dict[str, Any], dict[str, list[float]], list[str], dict[int, float]]:
    h_label = f"{h}d"
    X_all_raw = valid[cols].to_numpy(dtype=float)
    X_har_all = valid[har_cols].to_numpy(dtype=float) if har_cols else np.zeros((len(valid), 1), dtype=float)
    y_har_all = valid["_target_har_log_rv"].to_numpy(dtype=float)
    m_names = ("xgb", "lgb", "cat", "ens", "hedge")
    led_har = {m: DecompLedger(f"{tag}__{m}", h_label, "har_cqr_null") for m in m_names}
    led_tr = {m: DecompLedger(f"{tag}__{m}", h_label, "trail_null") for m in m_names}
    xp_har: dict[str, list[float]] = {m: [] for m in m_names}
    p_c: dict[str, list[np.ndarray]] = {m: [] for m in m_names}
    y_c: dict[str, list[int]] = {m: [] for m in m_names}
    dates_out: list[str] = []
    yr_hedge: dict[int, float] = {}
    hedge = DiscountedPrequentialHedge(n_models=4, eta=0.35, zeta=0.985)

    for ty in eval_years:
        yr = valid["year"].to_numpy()
        tr_full = np.where(yr < ty)[0] if policy == "expanding" else np.where((yr >= ty - 15) & (yr < ty))[0]
        te_idx = np.where(yr == ty)[0]
        if len(tr_full) < 250 or len(te_idx) < h:
            continue
        tr_p = tr_full[:-h]
        sp = int(len(tr_p) * 0.80)
        fit_idx, val_idx, step_te = tr_p[: max(1, sp - h)], tr_p[sp:], te_idx[::h]
        if len(fit_idx) < 180 or len(val_idx) < 35 or len(step_te) < 1:
            continue

        Xf, Xv = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[val_idx])
        _, Xt = _impute_fit_transform(X_all_raw[fit_idx], X_all_raw[step_te])
        ycf, ycv, yct = valid.iloc[fit_idx]["_y_cls_h"].to_numpy(int), valid.iloc[val_idx]["_y_cls_h"].to_numpy(int), valid.iloc[step_te]["_y_cls_h"].to_numpy(int)
        yef, yev, yet = valid.iloc[fit_idx]["_r_exc_h"].to_numpy(float), valid.iloc[val_idx]["_r_exc_h"].to_numpy(float), valid.iloc[step_te]["_r_exc_h"].to_numpy(float)
        s_val_led, s_te_led = valid.iloc[val_idx]["_sig_h"].to_numpy(float), valid.iloc[step_te]["_sig_h"].to_numpy(float)

        har = HARVolForecaster(alpha=20.0).fit(X_har_all[fit_idx], y_har_all[fit_idx])
        sf, sv, st = har.predict_sigma(X_har_all[fit_idx], h), har.predict_sigma(X_har_all[val_idx], h), har.predict_sigma(X_har_all[step_te], h)
        hs = max(float(np.nanmedian(sf)) if np.any(np.isfinite(sf)) else 1e-2, 1e-4)

        drift = HistoricalDriftNull().fit(np.concatenate([ycf, ycv]), np.concatenate([yef, yev]))
        nv, nt = drift.predict(len(val_idx), s_val_led), drift.predict(len(step_te), s_te_led)
        hn_v, hn_t = build_har_cqr_drift_null(drift, yef, sf, yev, sv, st, s_val_led, s_te_led)

        xm = XGBMultiHeadV2(hs, 42 + ty, n_seeds).fit(Xf, ycf, yef, Xv, ycv, yev)
        xpv, _, _, xpt, xmt, xqt = _calibrate_member(xm.predict(Xv), xm.predict(Xt), nv, nt, ycv, yev, sv, st)
        gm = LGBMMultiHeadV2(hs, 42 + ty, n_seeds).fit(Xf, ycf, yef)
        lpv, _, _, lpt, lmt, lqt = _calibrate_member(gm.predict(Xv), gm.predict(Xt), nv, nt, ycv, yev, sv, st)
        cm = CatBoostMultiHead(hs, 42 + ty, n_seeds).fit(Xf, ycf, yef)
        cpv, _, _, cpt, cmt, cqt = _calibrate_member(cm.predict(Xv), cm.predict(Xt), nv, nt, ycv, yev, sv, st)

        mv_p, mt_p = [hn_v.probs_3, xpv, lpv, cpv], [hn_t.probs_3, xpt, lpt, cpt]
        mt_m, mt_q = [hn_t.pred_ret_excess, xmt, lmt, cmt], [hn_t.quantiles_excess, xqt, lqt, cqt]
        w = fit_simplex_ensemble_weights(mv_p, ycv, l2_to_uniform=0.02)
        ep = np.tensordot(w, np.stack(mt_p, 0), (0, 0))
        em = np.tensordot(w, np.stack(mt_m, 0), (0, 0))
        eq = ensure_non_crossing(np.tensordot(w, np.stack(mt_q, 0), (0, 0)))

        hpl, hml, hql = [], [], []
        for j in range(len(step_te)):
            rp = [a[j] for a in mt_p]
            hpl.append(hedge.combine(rp))
            hml.append(float(np.dot(hedge.weights, [a[j] for a in mt_m])))
            hql.append(np.tensordot(hedge.weights, np.stack([a[j] for a in mt_q], 0), (0, 0)))
            hedge.update(rp, int(yct[j]))

        b_h = led_har["hedge"].cum_xp
        for mn, (pm, mmx, qmx) in {
            "xgb": (xpt, xmt, xqt), "lgb": (lpt, lmt, lqt), "cat": (cpt, cmt, cqt),
            "ens": (ep, em, eq),
            "hedge": (np.asarray(hpl), np.asarray(hml), ensure_non_crossing(np.asarray(hql))),
        }.items():
            mms = np.nan_to_num(mmx, nan=0.0, posinf=0.0, neginf=0.0)
            qms = ensure_non_crossing(np.nan_to_num(qmx, nan=0.0, posinf=0.0, neginf=0.0))
            for j in range(len(step_te)):
                xh = led_har[mn].record_step(pm[j], float(mms[j]), qms[j], hn_t.probs_3[j], float(hn_t.pred_ret_excess[j]), hn_t.quantiles_excess[j], float(yet[j]), int(yct[j]), float(s_te_led[j]))
                led_tr[mn].record_step(pm[j], float(mms[j]), qms[j], nt.probs_3[j], float(nt.pred_ret_excess[j]), nt.quantiles_excess[j], float(yet[j]), int(yct[j]), float(s_te_led[j]))
                xp_har[mn].append(float(xh))
                p_c[mn].append(pm[j])
                y_c[mn].append(int(yct[j]))
                if mn == "hedge":
                    dates_out.append(str(valid.iloc[step_te[j]]["date"].date()))
        yr_hedge[ty] = round(led_har["hedge"].cum_xp - b_h, 2)

    out = {}
    bl = max(5, 20 // h)
    for mn in m_names:
        sh = led_har[mn].summary()
        st = led_tr[mn].summary()
        arr = np.asarray(xp_har[mn], float)
        sh["p_boot_vs_har"] = _rf(_paired_block_bootstrap_p_value(arr, 1500, 42 + h, bl) if (len(arr) >= 20 and np.std(arr) > 1e-12) else 1.0, 4)
        sh["ece_adapt"] = _rf(adaptive_ece_3class(np.asarray(p_c[mn]), np.asarray(y_c[mn])) if p_c[mn] else 1.0, 4)
        out[mn] = {"vs_har_cqr": sh, "vs_trail": st}
    return out, xp_har, dates_out, yr_hedge


def _render_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Exp 08b — Leave-One-Feature-Group-Out Ablation & 21-Year Walk-Forward (2006–2026)",
        "",
        f"**Run Tag:** `{summary['run_tag']}` | **Feature Store v3 SHA-256:** `{summary['feature_store_sha256']}`  ",
        f"**Charts:** {', '.join(f'`{u}`' for u in summary['chart_uris'])}",
        "",
        "## Part 1 — Leave-One-Group-Out Ablation (`2015–2026`, `rolling_15y`, Hedge vs `har_cqr_drift_null`)",
        "",
    ]
    for hk in ("1d", "5d", "20d"):
        lines.extend([
            f"### `{hk}`",
            "| Ablation | Kept | Dropped | Hedge XP vs HAR | Delta vs Full | BrierS | HuberS | PinballS | p(vs HAR) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        full_xp = summary["ablation"][hk]["full_v3"]["models"]["hedge"]["vs_har_cqr"]["cum_xp"]
        for grp, gd in summary["ablation"][hk].items():
            hm = gd["models"]["hedge"]["vs_har_cqr"]
            lines.append(
                f"| `{grp}` | `{gd['n_kept']}` | `{gd['n_dropped']}` | `{hm['cum_xp']}` "
                f"| `{round(hm['cum_xp'] - full_xp, 2)}` | `{hm['brier_skill']}` | `{hm['huber_skill']}` "
                f"| `{hm['pinball_skill']}` | `{hm['p_boot_vs_har']}` |"
            )
        lines.append("")

    lines.extend(["## Part 2 — Extended 21-Year Expanding Walk-Forward (`2006–2026` vs `har_cqr_drift_null`)", ""])
    for hk in ("1d", "5d", "20d"):
        lines.extend([
            f"### `{hk}`",
            "| Model | n_eff | XP vs Trail | XP vs HAR | `xp_bs` | `xp_ll` | `xp_hu` | `xp_pi` | BrierS | p(vs HAR) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mn, md in summary["walkforward_21y"][hk]["models"].items():
            sh, st = md["vs_har_cqr"], md["vs_trail"]
            lines.append(
                f"| `{mn}` | `{sh['n_obs']}` | `{st['cum_xp']}` | `{sh['cum_xp']}` | `{sh['xp_bs']}` "
                f"| `{sh['xp_ll']}` | `{sh['xp_huber']}` | `{sh['xp_pinball']}` | `{sh['brier_skill']}` | `{sh['p_boot_vs_har']}` |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp 08b feature-group ablation & 21y walk-forward.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", "pop-research-nidal-dev-66b40"))
    args = parser.parse_args()

    gcs = GCSStore(bucket=args.bucket)
    fs_uri = gcs.feature_store_uri("daily_mtf_macro_har.parquet", version="v3")
    fs_sha = gcs.sha256_of_uri(fs_uri)
    df = gcs.read_parquet_polars(fs_uri).to_pandas()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    run_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    print(f"[EXP08B] Loaded v3 ({len(df)} rows, {len(df.columns)} cols, tag={run_tag})", flush=True)

    groups = (
        "full_v3", "no_cot", "no_fred_macro", "no_alfred_surp",
        "no_intraday_mtf_har", "no_cross_asset", "no_fomc_cal", "price_only_minimal",
    )
    ablation_out: dict[str, Any] = {}
    wf21_out: dict[str, Any] = {}
    wf21_ser: dict[str, list[float]] = {}
    wf21_dt: dict[str, list[str]] = {}

    for h in (1, 5, 20):
        work, base_cols = _prepare_v3_features(df, h)
        valid = work.dropna(subset=["_r_exc_h", "_y_cls_h", "_sig_h", "rvol_10d_bps"]).reset_index(drop=True)
        years = sorted(int(y) for y in valid["year"].unique())
        har_cols = [c for c in ("har_log_bv_d", "har_log_bv_w", "har_log_bv_m", "m5j_log_jump", "fred_gvz") if c in valid.columns]
        hk = f"{h}d"

        # Part 1: Leave-One-Group-Out Ablation (2015–2026)
        ab_years = [y for y in years if y >= 2015]
        ablation_out[hk] = {}
        for grp in groups:
            kept, dropped = _select_ablation_cols(base_cols, grp)
            if grp != "full_v3" and len(dropped) == 0:
                print(f"[EXP08B] WARN group={grp} dropped 0 cols!", flush=True)
            res, _, _, _ = _eval_config(valid, kept, har_cols, h, ab_years, "rolling_15y", n_seeds=1, tag=f"{hk}_{grp}")
            ablation_out[hk][grp] = {"n_kept": len(kept), "n_dropped": len(dropped), "dropped_cols": dropped, "models": res}
            print(f"[EXP08B | {hk} | {grp}] kept={len(kept)} drop={len(dropped)} hedge_vs_har={res['hedge']['vs_har_cqr']['cum_xp']} cat_vs_har={res['cat']['vs_har_cqr']['cum_xp']}", flush=True)
        gcs.write_json(gcs.report_uri(f"exp08b_partial_ablation_{run_tag}_{hk}.json"), ablation_out[hk])

        # Part 2: Extended 21-Year Expanding Walk-Forward (2006–2026)
        wf_years = [y for y in years if y >= 2006]
        res21, xp21, dt21, yr21 = _eval_config(valid, base_cols, har_cols, h, wf_years, "expanding", n_seeds=1, tag=f"21y_{hk}")
        wf21_out[hk] = {"eval_years": wf_years, "models": res21, "year_by_year_hedge_vs_har": yr21}
        wf21_ser[hk] = xp21["hedge"]
        wf21_dt[hk] = dt21
        print(f"[EXP08B | 21y {hk}] n={res21['hedge']['vs_har_cqr']['n_obs']} hedge_vs_har={res21['hedge']['vs_har_cqr']['cum_xp']} p={res21['hedge']['vs_har_cqr']['p_boot_vs_har']}", flush=True)

    # Charts
    chart_uris: list[str] = []
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    full1 = ablation_out["1d"]["full_v3"]["models"]["hedge"]["vs_har_cqr"]["cum_xp"]
    g_names = [g for g in groups if g != "full_v3"]
    deltas = [ablation_out["1d"][g]["models"]["hedge"]["vs_har_cqr"]["cum_xp"] - full1 for g in g_names]
    ax.barh(g_names, deltas, color=["#e76f51" if d < 0 else "#2a9d8f" for d in deltas])
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_title("Exp 08b (1d, 2015–2026): XP Change When Dropping Feature Group (vs HAR+CQR Null)")
    ax.set_xlabel("Δ Cumulative XP (negative = removing group HURTS model)")
    ax.grid(axis="x", alpha=0.25)
    chart_uris.append(_save_fig_gcs(fig, gcs, f"exp08b_ablation_delta_1d_{run_tag}.png"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax_i, hk in zip(axes, ("1d", "5d", "20d"), strict=True):
        ax_i.plot(pd.to_datetime(wf21_dt[hk]), np.cumsum(wf21_ser[hk]), linewidth=1.6, color="#264653")
        ax_i.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax_i.set_title(f"21y Expanding ({hk}, 2006–2026) vs HAR+CQR Null")
        ax_i.grid(alpha=0.25)
    chart_uris.append(_save_fig_gcs(fig, gcs, f"exp08b_21y_cum_xp_{run_tag}.png"))

    summary = {
        "run_tag": run_tag,
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "feature_store_uri": fs_uri,
        "feature_store_sha256": fs_sha,
        "chart_uris": chart_uris,
        "ablation": ablation_out,
        "walkforward_21y": wf21_out,
    }
    gcs.write_json(gcs.report_uri(f"exp08b_ablation_21y_{run_tag}.json"), summary)
    gcs.write_text(gcs.report_uri("gold_exp08b_ablation_21y_report.md"), _render_md(summary))
    print(json.dumps({"status": "EXP08B_COMPLETED", "run_tag": run_tag, "charts": chart_uris}), flush=True)


if __name__ == "__main__":
    main()
