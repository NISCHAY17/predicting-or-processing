"""Phase D + B v2 — Enriched causal multi-timeframe feature store (`v2`).

Reads verified `datasets/feature_store/v1/daily_mtf_macro_fused.parquet` directly from GCS
(no Kaggle/Yahoo/CFTC re-downloads!) and adds:
1. FOMC scheduled press-release calendar (`FRED release_id=101`, strictly ex-ante known;
   statement drops 14:00-14:15 ET, AFTER 13:30 ET GC=F settlement, so only day-level
   ex-ante event flags are exposed, never post-settlement text).
2. True ALFRED initial-release (`output_type=4`, zero revision look-ahead!) macro series:
   `CPIAUCSL` (CPI), `PCEPI` (PCE), `PAYEMS` (Nonfarm Payrolls), `UNRATE` (Unemployment).
   Availability date is anchored strictly to each observation's own `realtime_start`
   (first public print date) + 1 business day.
3. Stationary rolling z-scores for Kaggle intraday MTF rollups (`m1`..`h4`), lagged
   relative-strength cross-asset spreads (`GLD`, `TIP`, `DXY`), Kaufman Trend Efficiency,
   higher return moments (`skew_20d`, `kurt_20d`), moving-average regime z-scores, and
   bounded event-proximity indicators.

Outputs `datasets/feature_store/v2/daily_mtf_macro_enriched.parquet` + `_SUCCESS.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import requests

from cloud.gcs_store import GCSStore
from data_sources.macro_fear_news import load_fred_key_from_secret_manager

# (series_id, alias, transform_kind)
ALFRED_INITIAL_SERIES: list[tuple[str, str, str]] = [
    ("CPIAUCSL", "alfred_cpi", "yoy_pct"),
    ("PCEPI", "alfred_pce", "yoy_pct"),
    ("PAYEMS", "alfred_nfp", "mom_diff"),
    ("UNRATE", "alfred_unrate", "mom_diff"),
]


def _safe_log_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    valid = (num > 0) & (den > 0) & np.isfinite(num) & np.isfinite(den)
    return pd.Series(np.where(valid, np.log(num.where(valid) / den.where(valid)), np.nan), index=num.index)


def fetch_fomc_release_dates(
    fred_api_key: str,
    start_date: str = "2000-01-01",
    end_date: str = "2026-12-30",
) -> pd.DataFrame:
    """Fetch official FRED release_id=101 (FOMC Press Release) dates."""
    url = "https://api.stlouisfed.org/fred/release/dates"
    params = {
        "release_id": "101",
        "api_key": fred_api_key,
        "file_type": "json",
        "include_release_dates_with_no_data": "false",
        "realtime_start": start_date,
        "realtime_end": end_date,
    }
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        dates = sorted({item["date"] for item in r.json().get("release_dates", []) if item.get("date")})
        rows = [
            {
                "event_type": "fomc",
                "release_date": pd.Timestamp(d),
                "release_time_et": "14:00",
                "source": "fred_release_101",
            }
            for d in dates
            if start_date <= d <= end_date
        ]
        print(f"[FOMC] release_id=101 fetched {len(rows)} dates", flush=True)
        return pd.DataFrame(rows)
    except Exception as exc:
        print(f"[FOMC] failed ({exc}); continuing without FOMC flags", flush=True)
        return pd.DataFrame(columns=["event_type", "release_date", "release_time_et", "source"])


def fetch_alfred_initial_releases(
    fred_api_key: str,
    start_date: str = "1999-01-01",
    end_date: str = "2026-12-30",
) -> dict[str, pd.DataFrame]:
    """Fetch unrevised first-print ALFRED observations (`output_type=4`).

    Each observation's availability date is strictly `realtime_start + 1 BDay`,
    preventing both data-revision leakage and intraday publication leakage.
    """
    out: dict[str, pd.DataFrame] = {}
    url = "https://api.stlouisfed.org/fred/series/observations"
    for sid, alias, kind in ALFRED_INITIAL_SERIES:
        params = {
            "series_id": sid,
            "api_key": fred_api_key,
            "file_type": "json",
            "output_type": 4,
            "observation_start": start_date,
            "observation_end": end_date,
            "realtime_start": start_date,
            "realtime_end": end_date,
        }
        try:
            r = requests.get(url, params=params, timeout=45)
            r.raise_for_status()
            obs = r.json().get("observations", [])
            rows = []
            for o in obs:
                val = o.get("value", ".")
                rt = o.get("realtime_start")
                dt = o.get("date")
                if val in (".", "", None) or not rt or not dt:
                    continue
                rows.append((pd.Timestamp(dt), pd.Timestamp(rt), float(val)))
            if not rows:
                continue
            df_s = (
                pd.DataFrame(rows, columns=["obs_date", "rt_start", "raw_val"])
                .sort_values(["obs_date", "rt_start"])
                .drop_duplicates("obs_date", keep="first")
                .reset_index(drop=True)
            )
            if kind == "yoy_pct":
                df_s[f"{alias}_val"] = (df_s["raw_val"] / df_s["raw_val"].shift(12) - 1.0) * 100.0
            else:
                df_s[f"{alias}_val"] = df_s["raw_val"] - df_s["raw_val"].shift(1)
            # Causal surprise vs trailing 12-month initial-release average (strictly prior prints!)
            trail = df_s[f"{alias}_val"].shift(1).rolling(12, min_periods=6).mean()
            df_s[f"{alias}_surp_12m"] = df_s[f"{alias}_val"] - trail
            df_s["avail_date"] = (df_s["rt_start"] + pd.tseries.offsets.BDay(1)).astype("datetime64[ns]")
            df_s = df_s.sort_values("avail_date").drop_duplicates("avail_date", keep="last").reset_index(drop=True)
            out[alias] = df_s[["avail_date", f"{alias}_val", f"{alias}_surp_12m"]]
            print(f"[ALFRED output_type=4] {sid} -> {alias}: {len(df_s)} unrevised prints", flush=True)
        except Exception as exc:
            print(f"[ALFRED] {sid} failed ({exc}); leaving null", flush=True)
    return out


def _add_fomc_features(df: pd.DataFrame, fomc_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if fomc_df.empty:
        out["is_fomc_day"] = 0
        out["days_since_fomc"] = np.nan
        out["days_to_fomc"] = np.nan
        return out
    ev_dates = sorted(fomc_df["release_date"].unique())
    ev_set = set(ev_dates)
    out["is_fomc_day"] = out["date"].isin(ev_set).astype("int8")
    ev_arr = pd.DatetimeIndex(ev_dates)
    idx_next = ev_arr.searchsorted(out["date"], side="left")
    idx_prev = idx_next - 1
    out["days_since_fomc"] = [
        float((d - ev_arr[ip]).days) if ip >= 0 else np.nan for d, ip in zip(out["date"], idx_prev, strict=True)
    ]
    out["days_to_fomc"] = [
        float((ev_arr[ix] - d).days) if ix < len(ev_arr) else np.nan for d, ix in zip(out["date"], idx_next, strict=True)
    ]
    return out


def _rolling_z(s: pd.Series, window: int = 60, min_periods: int = 20) -> pd.Series:
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std().clip(lower=1e-6)
    return ((s - mu) / sd).clip(-5.0, 5.0)


def build_feature_store_v2(gcs: GCSStore, src_version: str = "v1", dst_version: str = "v2") -> dict[str, Any]:
    src_uri = gcs.feature_store_uri("daily_mtf_macro_fused.parquet", version=src_version)
    if not gcs.exists(src_uri):
        raise FileNotFoundError(f"Missing v1 feature store: {src_uri}")
    src_sha = gcs.sha256_of_uri(src_uri)
    df = gcs.read_parquet_polars(src_uri).to_pandas()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.sort_values("date").reset_index(drop=True)
    print(f"[Feature Store v2] Loaded v1 ({len(df)} rows, {len(df.columns)} cols, sha={src_sha[:12]})", flush=True)

    fred_key = load_fred_key_from_secret_manager()
    alfred_stats: dict[str, int] = {}
    fomc_count = 0
    if fred_key:
        fomc_df = fetch_fomc_release_dates(fred_key)
        fomc_count = int(len(fomc_df))
        df = _add_fomc_features(df, fomc_df)
        if not fomc_df.empty:
            gcs.write_parquet_pandas(fomc_df, gcs.feature_store_uri("context/fomc_release_calendar.parquet", version=dst_version))

        alfred_map = fetch_alfred_initial_releases(fred_key)
        for alias, adf in alfred_map.items():
            vcols = [c for c in adf.columns if c != "avail_date"]
            adf_r = adf.rename(columns={"avail_date": f"_avail_{alias}"}).sort_values(f"_avail_{alias}")
            df = pd.merge_asof(
                df.sort_values("date"),
                adf_r,
                left_on="date",
                right_on=f"_avail_{alias}",
                direction="backward",
                tolerance=pd.Timedelta(days=60),
            )
            df[f"is_avail_{alias}"] = df[f"_avail_{alias}"].notna().astype("int8")
            df = df.drop(columns=[f"_avail_{alias}"])
            alfred_stats[alias] = int(df[vcols[0]].notna().sum())
    else:
        df = _add_fomc_features(df, pd.DataFrame())

    # 1. Stationary rolling z-scores for intraday MTF rollups (already lagged +1 BDay in v1!)
    for tf in ("m1", "m5", "m15", "m30", "h1", "h4"):
        rv_col = f"{tf}_rvol_bps"
        if rv_col in df.columns:
            df[f"{tf}_rvol_z60"] = _rolling_z(df[rv_col].astype(float), 60, 20)
            df[f"{tf}_rvol_z252"] = _rolling_z(df[rv_col].astype(float), 252, 60)
        be_col = f"{tf}_body_efficiency"
        if be_col in df.columns:
            df[f"{tf}_body_eff_ma5"] = df[be_col].astype(float).rolling(5, min_periods=2).mean()
        sk_col = f"{tf}_ret_skew"
        if sk_col in df.columns:
            df[f"{tf}_ret_skew_ma5"] = df[sk_col].astype(float).rolling(5, min_periods=2).mean()
        vl_col = f"{tf}_vol_log1p"
        if vl_col in df.columns:
            df[f"{tf}_vol_z60"] = _rolling_z(df[vl_col].astype(float), 60, 20)

    # 2. Cross-asset relative-strength & macro stress interactions (all cross-assets already +1 BDay lagged!)
    if "gld_close" in df.columns:
        df["gld_ret_5d"] = _safe_log_ratio(df["gld_close"].astype(float), df["gld_close"].astype(float).shift(5))
        df["gld_ret_20d"] = _safe_log_ratio(df["gld_close"].astype(float), df["gld_close"].astype(float).shift(20))
    if "tip_close" in df.columns:
        df["tip_ret_5d"] = _safe_log_ratio(df["tip_close"].astype(float), df["tip_close"].astype(float).shift(5))
        df["tip_ret_20d"] = _safe_log_ratio(df["tip_close"].astype(float), df["tip_close"].astype(float).shift(20))
        df["gold_minus_tip_20d"] = df["ret_20d"].astype(float) - df["tip_ret_20d"].astype(float)
    if "dxy_ret_20d" in df.columns:
        df["gold_minus_dxy_20d"] = df["ret_20d"].astype(float) - df["dxy_ret_20d"].astype(float)
    if "gvz_vix_ratio" in df.columns:
        df["gvz_vix_ratio_z60"] = _rolling_z(df["gvz_vix_ratio"].astype(float), 60, 20)
    if "real_yield_chg_20d" in df.columns and "dxy_ret_20d" in df.columns:
        df["real_yield_x_dxy"] = df["real_yield_chg_20d"].astype(float) * df["dxy_ret_20d"].astype(float) * 100.0
    if "fred_hy_oas" in df.columns:
        df["hy_oas_chg_20d"] = df["fred_hy_oas"].astype(float) - df["fred_hy_oas"].astype(float).shift(20)
    if "cot_mm_net_z_252d" in df.columns:
        df["cot_crowding_abs_z"] = df["cot_mm_net_z_252d"].astype(float).abs()

    # 3. Causal trend efficiency, regime distances & higher return moments
    close = df["close"].astype(float)
    ret_1d = df["ret_1d"].astype(float)
    abs_path_20 = close.diff().abs().rolling(20, min_periods=10).sum().clip(lower=1e-6)
    df["kaufman_er_20d"] = (close - close.shift(20)).abs() / abs_path_20
    ma50 = close.rolling(50, min_periods=20).mean()
    sd50 = close.rolling(50, min_periods=20).std().clip(lower=1e-4)
    ma200 = close.rolling(200, min_periods=60).mean()
    sd200 = close.rolling(200, min_periods=60).std().clip(lower=1e-4)
    df["price_ma50_z"] = ((close - ma50) / sd50).clip(-5.0, 5.0)
    df["price_ma200_z"] = ((close - ma200) / sd200).clip(-5.0, 5.0)
    df["ret_skew_20d"] = ret_1d.rolling(20, min_periods=10).skew().clip(-5.0, 5.0)
    df["ret_kurt_20d"] = ret_1d.rolling(20, min_periods=10).kurt().clip(-5.0, 20.0)
    rvol_60 = ret_1d.rolling(60, min_periods=20).std().clip(lower=1e-6) * 1e4
    df["rvol_term_10_60"] = df["rvol_10d_bps"].astype(float) / rvol_60
    df["rsi_14_chg_5d"] = df["rsi_14"].astype(float) - df["rsi_14"].astype(float).shift(5)
    df["dist_high_60d"] = _safe_log_ratio(close, close.rolling(60, min_periods=20).max())
    df["dist_low_60d"] = _safe_log_ratio(close, close.rolling(60, min_periods=20).min())

    # 4. Bounded event-proximity flags (known ex-ante from public calendars!)
    for ev in ("cpi", "nfp", "pce", "fomc"):
        dt_col = f"days_to_{ev}"
        if dt_col in df.columns:
            vals = pd.to_numeric(df[dt_col], errors="coerce")
            df[f"{ev}_within_1d"] = ((vals >= 0) & (vals <= 1)).astype("int8")
        else:
            df[f"{ev}_within_1d"] = 0

    dst_uri = gcs.feature_store_uri("daily_mtf_macro_enriched.parquet", version=dst_version)
    gcs.write_parquet_pandas(df, dst_uri)
    dst_sha = gcs.sha256_of_uri(dst_uri)
    schema_sig = json.dumps({c: str(dt) for c, dt in df.dtypes.items()}, sort_keys=True)
    schema_sha = hashlib.sha256(schema_sig.encode("utf-8")).hexdigest().lower()

    manifest = {
        "feature_store_version": dst_version,
        "parent_v1_uri": src_uri,
        "parent_v1_sha256": src_sha,
        "built_at_utc": datetime.now(UTC).isoformat(),
        "dataset_uri": dst_uri,
        "dataset_sha256": dst_sha,
        "schema_sha256": schema_sha,
        "rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "start_date": str(df["date"].min().date()),
        "end_date": str(df["date"].max().date()),
        "fomc_release_dates": fomc_count,
        "alfred_initial_release_rows": alfred_stats,
        "alfred_note": "output_type=4 initial unrevised prints anchored to realtime_start + 1 BDay",
    }
    gcs.write_json(gcs.feature_store_uri("_SUCCESS.json", version=dst_version), manifest)
    print(json.dumps({"status": "FEATURE_STORE_V2_COMPLETED", "rows": len(df), "cols": len(df.columns), "fomc": fomc_count, "alfred": alfred_stats, "sha256": dst_sha}), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build enriched Phase D + B feature store v2 in GCS.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    parser.add_argument("--src-version", default="v1")
    parser.add_argument("--dst-version", default="v2")
    args = parser.parse_args()
    gcs = GCSStore(bucket=args.bucket)
    build_feature_store_v2(gcs, src_version=args.src_version, dst_version=args.dst_version)


if __name__ == "__main__":
    main()
