"""Phase B/D v3 — Jump-robust intraday vol (HAR inputs), clean official FOMC, real-rate slope & decoupling betas.

Reads verified `datasets/feature_store/v2/daily_mtf_macro_enriched.parquet` + Kaggle
`XAU_5m_data.parquet` and `XAU_1h_data.parquet` (`Europe/Athens -> UTC`, lagged `+1 BDay`)
directly from GCS. Adds:
1. Clean official Federal Reserve FOMC statement dates (~8/yr, replacing noisy FRED
   `release_id=101` 3,885-date log).
2. Intraday jump-robust volatility descriptors:
   - Realized variance `RV_t`, Bipower Variation `BV_t = (pi/2) * sum |r_i||r_{i-1}|`,
     Jump component `J_t = max(RV_t - BV_t, 0)`
   - Parkinson range variance `sigma_PK^2` & Garman-Klass variance `sigma_GK^2`
   - 20-day vol-of-vol `std_20(log RV)`
3. FRED 5Y real yield (`DFII5`) & 5Y breakeven (`T5YIE`) (`H.15 +2 BDay` lag):
   `real_slope_10_5 = DFII10 - DFII5`, `be_slope_10_5 = T10YIE - T5YIE`, `real_rate_shock_5d`.
4. Dynamic 2022-2026 decoupling regime features (strictly causal `W=60, 126`d rolling betas
   & correlations on `+1 BDay` lagged changes):
   `beta_au_dxy_{60,126}`, `corr_au_dxy_60`, `beta_au_ry_{60,126}`, `corr_au_ry_60`,
   and residual gold momentum (`resid_mom_20d`).

Outputs `datasets/feature_store/v3/daily_mtf_macro_har.parquet` + `_SUCCESS.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import requests

from cloud.gcs_store import GCSStore
from data_sources.fomc_calendar import fetch_official_fomc_statement_dates
from data_sources.macro_fear_news import load_fred_key_from_secret_manager

EXTRA_FRED_SERIES = [
    ("DFII5", "fred_real_yield_5y"),
    ("T5YIE", "fred_breakeven_5y"),
]


def _compute_jump_robust_vol_daily(
    gcs: GCSStore,
    parquet_file: str,
    prefix: str,
    xau_source_tz: str = "Europe/Athens",
) -> pd.DataFrame:
    """Compute strictly causal daily BV, RV, Jump, Parkinson, Garman-Klass (lagged +1 BDay)."""
    uri = gcs.dataset_kaggle_uri(parquet_file)
    df = gcs.read_parquet_polars(uri, columns=["timestamp", "open", "high", "low", "close"])
    ts_utc = (
        pl.col("timestamp")
        .dt.replace_time_zone(xau_source_tz, ambiguous="earliest", non_existent="null")
        .dt.convert_time_zone("UTC")
    )
    df = (
        df.sort("timestamp")
        .filter(ts_utc.is_not_null())
        .with_columns(
            ts_utc.alias("_ts_utc"),
            (pl.col("close") / pl.col("close").shift(1)).log().alias("_r"),
            (pl.col("high").clip(lower_bound=1e-6) / pl.col("low").clip(lower_bound=1e-6)).log().alias("_hl"),
            (pl.col("close").clip(lower_bound=1e-6) / pl.col("open").clip(lower_bound=1e-6)).log().alias("_co"),
        )
        .with_columns(
            pl.col("_ts_utc").dt.date().alias("date"),
            pl.col("_r").shift(1).abs().alias("_abs_r_prev"),
            pl.col("_r").abs().alias("_abs_r"),
        )
    )
    # Daily intraday aggregates (keep only finite returns)
    gk_bar = 0.5 * pl.col("_hl").pow(2) - (2.0 * math.log(2.0) - 1.0) * pl.col("_co").pow(2)
    pk_bar = pl.col("_hl").pow(2) / (4.0 * math.log(2.0))
    agg = (
        df.group_by("date", maintain_order=True)
        .agg(
            pl.col("_r").filter(pl.col("_r").is_finite()).pow(2).sum().alias("_rv"),
            (
                (pl.col("_abs_r") * pl.col("_abs_r_prev"))
                .filter(pl.col("_abs_r").is_finite() & pl.col("_abs_r_prev").is_finite())
                .sum()
                * (math.pi / 2.0)
            ).alias("_bv"),
            pk_bar.filter(pk_bar.is_finite()).sum().alias("_pk_var"),
            gk_bar.filter(gk_bar.is_finite()).sum().alias("_gk_var"),
        )
        .sort("date")
    )
    pdf = agg.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"]).astype("datetime64[ns]")
    rv = pdf["_rv"].clip(lower=1e-10)
    bv = pdf["_bv"].clip(lower=1e-10)
    jump = (rv - bv).clip(lower=0.0)
    pdf[f"{prefix}_log_rv"] = np.log(rv)
    pdf[f"{prefix}_log_bv"] = np.log(bv)
    pdf[f"{prefix}_jump_ratio"] = (jump / rv).clip(0.0, 1.0)
    pdf[f"{prefix}_log_jump"] = np.log1p(jump * 1e4)
    pdf[f"{prefix}_pk_bps"] = np.sqrt(pdf["_pk_var"].clip(lower=1e-10)) * 1e4
    pdf[f"{prefix}_gk_bps"] = np.sqrt(pdf["_gk_var"].clip(lower=1e-10)) * 1e4
    pdf[f"{prefix}_vov_20d"] = pdf[f"{prefix}_log_rv"].rolling(20, min_periods=10).std().clip(0.0, 5.0)
    # Shift +1 BDay strictly so intraday XAU close never leaks into day-t GC=F 13:30 ET
    pdf["avail_date"] = (pdf["date"] + pd.tseries.offsets.BDay(1)).astype("datetime64[ns]")
    keep = ["avail_date"] + [c for c in pdf.columns if c.startswith(f"{prefix}_")]
    return pdf[keep].drop_duplicates("avail_date", keep="last").reset_index(drop=True)


def _fetch_extra_fred(fred_key: str, start_date: str = "2000-01-01", end_date: str = "2026-12-30") -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    url = "https://api.stlouisfed.org/fred/series/observations"
    for sid, col in EXTRA_FRED_SERIES:
        try:
            r = requests.get(
                url,
                params={"series_id": sid, "api_key": fred_key, "file_type": "json", "observation_start": start_date, "observation_end": end_date},
                timeout=30,
            )
            r.raise_for_status()
            rows = [(pd.Timestamp(o["date"]), float(o["value"])) for o in r.json().get("observations", []) if o.get("value") not in (".", "", None)]
            if not rows:
                continue
            sdf = pd.DataFrame(rows, columns=["obs_date", col]).sort_values("obs_date")
            sdf["avail_date"] = (sdf["obs_date"] + pd.tseries.offsets.BDay(2)).astype("datetime64[ns]")
            out[col] = sdf[["avail_date", col]].drop_duplicates("avail_date", keep="last").reset_index(drop=True)
            print(f"[FRED-V3] {sid} -> {col}: {len(out[col])} obs (bday+2)", flush=True)
        except Exception as exc:
            print(f"[FRED-V3] {sid} failed: {exc}", flush=True)
    return out


def _rolling_beta_corr(y: pd.Series, x: pd.Series, win: int) -> tuple[pd.Series, pd.Series]:
    min_p = max(20, win // 3)
    cov = y.rolling(win, min_periods=min_p).cov(x)
    var_x = x.rolling(win, min_periods=min_p).var().clip(lower=1e-10)
    beta = (cov / var_x).clip(-10.0, 10.0)
    corr = y.rolling(win, min_periods=min_p).corr(x).clip(-1.0, 1.0)
    return beta, corr


def build_feature_store_v3(gcs: GCSStore, src_version: str = "v2", dst_version: str = "v3") -> dict[str, Any]:
    src_uri = gcs.feature_store_uri("daily_mtf_macro_enriched.parquet", version=src_version)
    src_sha = gcs.sha256_of_uri(src_uri)
    df = gcs.read_parquet_polars(src_uri).to_pandas()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.sort_values("date").reset_index(drop=True)
    print(f"[FS v3] Loaded v2 ({len(df)} rows, {len(df.columns)} cols)", flush=True)

    # 1. Replace noisy FRED release_id=101 FOMC flags with official federalreserve.gov statement dates
    fomc_df = fetch_official_fomc_statement_dates(2000, 2026)
    fomc_count = int(len(fomc_df))
    if 150 <= fomc_count <= 320:
        fomc_df["release_date"] = pd.to_datetime(fomc_df["release_date"]).astype("datetime64[ns]")
        ev_dates = sorted(fomc_df["release_date"].unique())
        ev_arr = pd.DatetimeIndex(ev_dates)
        idx_next = ev_arr.searchsorted(df["date"], side="left")
        idx_prev = idx_next - 1
        df["is_fomc_day"] = df["date"].isin(set(ev_dates)).astype("int8")
        df["days_since_fomc"] = [float((d - ev_arr[ip]).days) if ip >= 0 else np.nan for d, ip in zip(df["date"], idx_prev, strict=True)]
        df["days_to_fomc"] = [float((ev_arr[ix] - d).days) if ix < len(ev_arr) else np.nan for d, ix in zip(df["date"], idx_next, strict=True)]
        dt_f = pd.to_numeric(df["days_to_fomc"], errors="coerce")
        df["fomc_within_1d"] = ((dt_f >= 0) & (dt_f <= 1)).astype("int8")
        gcs.write_parquet_pandas(fomc_df, gcs.feature_store_uri("context/fomc_official_statements.parquet", version=dst_version))
        fomc_status = "OFFICIAL_VERIFIED"
    else:
        print(f"[FS v3] WARN unexpected FOMC count={fomc_count}; clearing noisy release_id=101 flags", flush=True)
        df["is_fomc_day"] = 0
        df["fomc_within_1d"] = 0
        df["days_since_fomc"] = np.nan
        df["days_to_fomc"] = np.nan
        fomc_status = f"CLEARED_COUNT_{fomc_count}"

    # 2. Extra FRED 5Y real yield & breakeven (real-rate curve slope)
    fred_key = load_fred_key_from_secret_manager()
    if fred_key:
        for col, sdf in _fetch_extra_fred(fred_key).items():
            sr = sdf.rename(columns={"avail_date": f"_av_{col}"}).sort_values(f"_av_{col}")
            df = pd.merge_asof(df.sort_values("date"), sr, left_on="date", right_on=f"_av_{col}", direction="backward", tolerance=pd.Timedelta(days=14)).drop(columns=[f"_av_{col}"])
    if "fred_real_yield_10y" in df.columns and "fred_real_yield_5y" in df.columns:
        df["real_slope_10_5"] = df["fred_real_yield_10y"].astype(float) - df["fred_real_yield_5y"].astype(float)
    if "fred_breakeven_10y" in df.columns and "fred_breakeven_5y" in df.columns:
        df["be_slope_10_5"] = df["fred_breakeven_10y"].astype(float) - df["fred_breakeven_5y"].astype(float)
    if "fred_real_yield_10y" in df.columns:
        df["real_rate_shock_5d"] = df["fred_real_yield_10y"].astype(float) - df["fred_real_yield_10y"].astype(float).shift(5)

    # 3. Jump-robust intraday volatility (m5 & h1, Europe/Athens -> UTC, +1 BDay lag)
    for pq_file, pref in (("XAU_5m_data.parquet", "m5j"), ("XAU_1h_data.parquet", "h1j")):
        vdf = _compute_jump_robust_vol_daily(gcs, pq_file, pref)
        vr = vdf.rename(columns={"avail_date": f"_av_{pref}"}).sort_values(f"_av_{pref}")
        df = pd.merge_asof(df.sort_values("date"), vr, left_on="date", right_on=f"_av_{pref}", direction="backward", tolerance=pd.Timedelta(days=5)).drop(columns=[f"_av_{pref}"])
        print(f"[FS v3] Merged jump-robust vol {pref}: {len(vdf)} rows", flush=True)

    # 4. Daily HAR-RV log-BV rolling lag features (used by causal fold-fit HAR forecaster!)
    if "m5j_log_bv" in df.columns:
        df["har_log_bv_d"] = df["m5j_log_bv"].astype(float)
        df["har_log_bv_w"] = df["m5j_log_bv"].astype(float).rolling(5, min_periods=3).mean()
        df["har_log_bv_m"] = df["m5j_log_bv"].astype(float).rolling(22, min_periods=10).mean()
        # Fallback to daily realized variance for pre-2004 rows without XAUUSD
        r2 = (df["ret_1d"].astype(float) ** 2).clip(lower=1e-10)
        df["har_daily_log_rv"] = np.log(r2)
        df["har_log_bv_d"] = df["har_log_bv_d"].fillna(df["har_daily_log_rv"])
        df["har_log_bv_w"] = df["har_log_bv_w"].fillna(df["har_daily_log_rv"].rolling(5, min_periods=3).mean())
        df["har_log_bv_m"] = df["har_log_bv_m"].fillna(df["har_daily_log_rv"].rolling(22, min_periods=10).mean())
    if "fred_gvz" in df.columns and "rvol_30d_bps" in df.columns:
        gvz_daily_bps = (df["fred_gvz"].astype(float) / math.sqrt(252.0)) * 100.0
        df["gvz_minus_rvol30_bps"] = gvz_daily_bps - df["rvol_30d_bps"].astype(float)

    # 5. Dynamic decoupling regime betas (all x-changes strictly lagged +1 BDay in v1!)
    r_au = df["ret_1d"].astype(float)
    if "dxy_close" in df.columns:
        dc = df["dxy_close"].astype(float)
        r_dxy = pd.Series(np.where((dc > 0) & (dc.shift(1) > 0), np.log(dc / dc.shift(1)), np.nan), index=df.index)
        df["beta_au_dxy_60"], df["corr_au_dxy_60"] = _rolling_beta_corr(r_au, r_dxy, 60)
        df["beta_au_dxy_126"], _ = _rolling_beta_corr(r_au, r_dxy, 126)
        df["resid_au_dxy_20d"] = df["ret_20d"].astype(float) - df["beta_au_dxy_60"] * df["dxy_ret_20d"].astype(float)
    if "fred_real_yield_10y" in df.columns:
        d_ry = df["fred_real_yield_10y"].astype(float).diff()
        df["beta_au_ry_60"], df["corr_au_ry_60"] = _rolling_beta_corr(r_au, d_ry, 60)
        df["beta_au_ry_126"], _ = _rolling_beta_corr(r_au, d_ry, 126)
        df["abs_corr_au_ry_60"] = df["corr_au_ry_60"].abs()
        df["resid_au_ry_20d"] = df["ret_20d"].astype(float) - df["beta_au_ry_60"] * df["real_yield_chg_20d"].astype(float)

    dst_uri = gcs.feature_store_uri("daily_mtf_macro_har.parquet", version=dst_version)
    gcs.write_parquet_pandas(df, dst_uri)
    dst_sha = gcs.sha256_of_uri(dst_uri)
    schema_sig = json.dumps({c: str(dt) for c, dt in df.dtypes.items()}, sort_keys=True)
    schema_sha = hashlib.sha256(schema_sig.encode("utf-8")).hexdigest().lower()

    manifest = {
        "feature_store_version": dst_version,
        "parent_v2_uri": src_uri,
        "parent_v2_sha256": src_sha,
        "built_at_utc": datetime.now(UTC).isoformat(),
        "dataset_uri": dst_uri,
        "dataset_sha256": dst_sha,
        "schema_sha256": schema_sha,
        "rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "fomc_official_count": fomc_count,
        "fomc_status": fomc_status,
    }
    gcs.write_json(gcs.feature_store_uri("_SUCCESS.json", version=dst_version), manifest)
    print(json.dumps({"status": "FS_V3_COMPLETED", "rows": len(df), "cols": len(df.columns), "fomc": fomc_count, "fomc_status": fomc_status, "sha256": dst_sha}), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HAR-RV + official FOMC + decoupling feature store v3.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    parser.add_argument("--src-version", default="v2")
    parser.add_argument("--dst-version", default="v3")
    args = parser.parse_args()
    build_feature_store_v3(GCSStore(bucket=args.bucket), src_version=args.src_version, dst_version=args.dst_version)


if __name__ == "__main__":
    main()
