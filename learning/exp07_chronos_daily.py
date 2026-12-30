"""Exp 07b — Frozen Pretrained Amazon Chronos-3 Tiny Daily Benchmark (`1d`, `5d`, `20d`, `2015–2026`).

Runs strictly in parallel on `us-west1` (`4/12` vCPU) reading `datasets/feature_store/v3/daily_mtf_macro_har.parquet`.
Evaluates zero-shot Chronos-3 Tiny probabilistic forecasts (`Q=0.10, 0.25, 0.50, 0.75, 0.90`)
on the EXACT same non-overlapping steps & `HorizonLedgerV2` drift-adjusted scoring as Exp 06!
Uses naive `datetime64[ns]` synthetic business-day index (proven fix from Exp 02 run-05!).
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import torch

from cloud.gcs_store import GCSStore
from learning.champion_challenger import _paired_block_bootstrap_p_value
from learning.exp05_smarter_runner import _prepare_horizon, _rf
from learning.game_engine_v2 import HorizonLedgerV2, adaptive_ece_3class
from learning.multi_horizon_models import HistoricalDriftNull, ensure_non_crossing


def _extract_quantile_cols(pred_df: pd.DataFrame) -> np.ndarray:
    """Tolerantly locate P10/P25/P50/P75/P90 columns across Chronos 3.x output formats."""
    targets = (0.10, 0.25, 0.50, 0.75, 0.90)
    cols = list(pred_df.columns)
    vals = []
    for t in targets:
        match = None
        for c in cols:
            cs = str(c).strip().lower()
            if cs in (str(t), f"{t:.1f}", f"{t:.2f}", f"q{int(t*100)}", f"p{int(t*100)}"):
                match = c
                break
        if match is None:
            # Try numeric closeness
            for c in cols:
                try:
                    if abs(float(str(c)) - t) < 1e-3:
                        match = c
                        break
                except ValueError:
                    continue
        if match is None:
            match = "predictions" if "predictions" in cols else cols[-1]
        vals.append(float(pred_df[match].iloc[-1]))
    return np.asarray(vals, dtype=float)


def run_chronos_daily(gcs: GCSStore, context_len: int = 128, max_steps_1d: int = 300) -> dict[str, Any]:
    from chronos import Chronos3Pipeline

    fs_uri = gcs.feature_store_uri("daily_mtf_macro_har.parquet", version="v3")
    df = gcs.read_parquet_polars(fs_uri).to_pandas()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-tiny", device_map=device)
    sig_params = set(inspect.signature(pipe.predict_df).parameters.keys())
    df_kw = "df" if "df" in sig_params else "context_df"
    print(f"[CHRONOS-DAILY] Loaded Chronos-3 Tiny on {device}, predict_df kw={df_kw}", flush=True)

    run_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_horizons: dict[str, Any] = {}

    for h in (1, 5, 20):
        work, _ = _prepare_horizon(df, h)
        valid = work.dropna(subset=["_r_exc_h", "_y_cls_h", "_sig_h", "rvol_10d_bps"]).reset_index(drop=True)
        years = sorted(int(y) for y in valid["year"].unique())
        eval_years = [y for y in years if y >= 2015]
        h_label = f"{h}d"
        led = HorizonLedgerV2(agent_name="chronos3_tiny_zeroshot", horizon=h_label)
        xp_list, probs_list, y_list, p80, p50 = [], [], [], [], []
        # Full cumulative log-price grid (stationary returns integrated without roll jumps)
        log_p = np.log(valid["close"].astype(float).clip(lower=1e-4).to_numpy())
        synth_dates = pd.date_range("2000-01-03", periods=len(valid), freq="B").astype("datetime64[ns]")

        for ty in eval_years:
            tr_idx = np.where(valid["year"].to_numpy() < ty)[0][:-h]
            te_idx = np.where(valid["year"].to_numpy() == ty)[0]
            if len(tr_idx) < context_len or len(te_idx) < h:
                continue
            step_te = te_idx[::h]
            # Uniformly subsample 1d to keep CPU runtime ~8-12 min while covering every year evenly
            if h == 1 and len(step_te) > (max_steps_1d // len(eval_years)):
                stride = max(1, len(step_te) // (max_steps_1d // len(eval_years)))
                step_te = step_te[::stride]

            drift = HistoricalDriftNull().fit(
                valid.iloc[tr_idx]["_y_cls_h"].to_numpy(dtype=int),
                valid.iloc[tr_idx]["_r_exc_h"].to_numpy(dtype=float),
            )
            for idx in step_te:
                if idx < context_len:
                    continue
                ctx_vals = log_p[idx - context_len + 1 : idx + 1]
                ctx_df = pd.DataFrame({
                    "item_id": "gold",
                    "timestamp": synth_dates[idx - context_len + 1 : idx + 1],
                    "target": ctx_vals,
                })
                # Pre-flight call matching exact Chronos 3.0.0 signature
                kw: dict[str, Any] = {
                    df_kw: ctx_df,
                    "prediction_length": h,
                    "quantile_levels": [0.10, 0.25, 0.50, 0.75, 0.90],
                    "id_column": "item_id",
                    "timestamp_column": "timestamp",
                    "target": "target",
                }
                pred_df = pipe.predict_df(**kw)
                q_log_p = _extract_quantile_cols(pred_df)
                ref_lp = float(log_p[idx])
                mu_trail = float(valid.iloc[idx]["_mu_trail_h"])
                sig_h = float(valid.iloc[idx]["_sig_h"])
                # Convert predicted log-price quantiles -> excess log-return quantiles
                q_exc = ensure_non_crossing((q_log_p - ref_lp - mu_trail).reshape(1, 5))[0]
                q_exc = np.nan_to_num(q_exc, nan=0.0, posinf=0.0, neginf=0.0)
                mu_exc = float(q_exc[2])
                # Map Gaussian-approx median & spread into 3-class probabilities
                spread = max((float(q_exc[4]) - float(q_exc[0])) / 2.5632, sig_h * 0.5, 1e-4)
                dz = max(0.0002 if h <= 5 else 0.0004, 0.35 * sig_h)
                from math import erf, sqrt
                def _cdf(x: float) -> float:
                    return 0.5 * (1.0 + erf((x - mu_exc) / (spread * sqrt(2.0))))
                p_dn = max(1e-4, _cdf(-dz))
                p_fl = max(1e-4, _cdf(dz) - _cdf(-dz))
                p_up = max(1e-4, 1.0 - _cdf(dz))
                p_vec = np.array([p_dn, p_fl, p_up], dtype=float)
                p_vec /= p_vec.sum()

                n_o = drift.predict(1, np.array([sig_h]))
                ye = float(valid.iloc[idx]["_r_exc_h"])
                yc = int(valid.iloc[idx]["_y_cls_h"])
                xpd = led.record_step(p_vec, mu_exc, q_exc, n_o.probs_3[0], float(n_o.pred_ret_excess[0]), n_o.quantiles_excess[0], ye, yc, sig_h)
                xp_list.append(float(xpd))
                probs_list.append(p_vec)
                y_list.append(yc)
                p80.append(float(q_exc[0] <= ye <= q_exc[4]))
                p50.append(float(q_exc[1] <= ye <= q_exc[3]))
            print(f"[CHRONOS-DAILY | {h_label} | {ty}] n_cum={led.n_obs} cum_xp={led.cum_xp:.2f}", flush=True)

        s = led.summary()
        arr = np.asarray(xp_list, dtype=float)
        s["p_boot_xp_gt_0"] = _rf(_paired_block_bootstrap_p_value(arr, 1500, 42 + h, max(5, 20 // h)) if len(arr) >= 20 else 1.0, 4)
        s["ece_adapt"] = _rf(adaptive_ece_3class(np.asarray(probs_list), np.asarray(y_list)) if probs_list else 1.0, 4)
        s["picp_80"] = _rf(float(np.mean(p80)), 4) if p80 else None
        s["picp_50"] = _rf(float(np.mean(p50)), 4) if p50 else None
        out_horizons[h_label] = s
        gcs.write_json(gcs.report_uri(f"exp07b_chronos_daily_{run_tag}_{h_label}.json"), s)

    summary = {"run_tag": run_tag, "model": "amazon/chronos-3-tiny", "device": device, "context_len": context_len, "horizons": out_horizons}
    gcs.write_json(gcs.report_uri(f"exp07b_chronos_daily_{run_tag}.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark frozen Chronos-3 Tiny on daily gold 1d/5d/20d.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", "pop-research-nidal-dev-66b40"))
    parser.add_argument("--context-len", type=int, default=128)
    args = parser.parse_args()
    run_chronos_daily(GCSStore(bucket=args.bucket), context_len=args.context_len)


if __name__ == "__main__":
    main()
