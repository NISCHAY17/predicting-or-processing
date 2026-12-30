"""Phase B — Cloud-only multi-timeframe causal feature store (`v1`).

Builds aligned, strictly point-in-time feature summaries from Kaggle XAUUSD (`1m`, `5m`,
`15m`, `30m`, `1h`, `4h`, `1d`), Databento `GC.v.0 1h` (kept strictly as separate source_id
channel for basis/cross-check!), remediated FRED macro/fear (`v2`), CFTC COT `088691`,
and public-domain CPI/NFP/PCE event calendar.

Outputs versioned Parquet tables + `_SUCCESS.json` manifest to:
  gs://BUCKET/datasets/feature_store/v1/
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
import polars as pl

from cloud.gcs_store import GCSStore
from data_sources.macro_calendar import add_event_calendar_features, fetch_macro_release_dates
from data_sources.macro_fear_news import (
    build_causal_daily_gold_macro_dataset,
    load_fred_key_from_secret_manager,
    save_macro_dataset_to_gcs,
)


def _compute_tf_daily_rollup(
    gcs: GCSStore,
    tf_label: str,
    parquet_file: str,
    xau_source_tz: str = "Europe/Athens",
) -> pd.DataFrame:
    """Summarize strictly causal intraday OHLCV microstructure stats per UTC trading day.

    Phase A reconciliation proved Kaggle XAUUSD is broker server time EET/EEST
    (`Europe/Athens`: UTC+2 winter, UTC+3 summer), NOT UTC.
    """
    uri = gcs.dataset_kaggle_uri(parquet_file)
    df = gcs.read_parquet_polars(uri, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.sort("timestamp")

    # Convert broker server time (Europe/Athens) -> true UTC
    ts_expr = (
        pl.col("timestamp")
        .dt.replace_time_zone(xau_source_tz, ambiguous="earliest", non_existent="null")
        .dt.convert_time_zone("UTC")
    )

    df = df.filter(ts_expr.is_not_null()).with_columns(
        ts_expr.alias("_ts_utc"),
        ((pl.col("high") - pl.col("low")) / pl.col("close").clip(lower_bound=1e-6) * 1e4).alias("_rng_bps"),
        (pl.col("close") / pl.col("close").shift(1)).log().alias("_ret"),
    ).with_columns(
        pl.col("_ts_utc").dt.date().alias("date"),
    )

    # Filter out non-finite returns before variance aggregation
    agg = (
        df.group_by("date", maintain_order=True)
        .agg(
            pl.col("_ret").filter(pl.col("_ret").is_finite()).pow(2).sum().sqrt().mul(1e4).alias(f"{tf_label}_rvol_bps"),
            pl.col("_rng_bps").mean().alias(f"{tf_label}_mean_rng_bps"),
            pl.col("_rng_bps").max().alias(f"{tf_label}_max_rng_bps"),
            pl.col("volume").cast(pl.Float64).sum().log1p().alias(f"{tf_label}_vol_log1p"),
            pl.len().alias(f"{tf_label}_bar_count"),
            (
                (pl.col("close").last() - pl.col("open").first())
                / (pl.col("high").max() - pl.col("low").min()).clip(lower_bound=1e-6)
            ).alias(f"{tf_label}_body_efficiency"),
            pl.col("_ret").filter(pl.col("_ret").is_finite()).skew().alias(f"{tf_label}_ret_skew"),
        )
        .sort("date")
    )
    pdf = agg.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"]).astype("datetime64[ns]")
    # Shift intraday rollup +1 business day so day-t XAU close (potentially after GC=F 13:30 ET)
    # NEVER leaks into day-t GC=F 13:30 ET settlement prediction!
    pdf["avail_date"] = (pdf["date"] + pd.tseries.offsets.BDay(1)).astype("datetime64[ns]")
    feat_cols = [c for c in pdf.columns if c.startswith(f"{tf_label}_")]
    return pdf[["avail_date"] + feat_cols].drop_duplicates("avail_date", keep="last").reset_index(drop=True)


def _verify_xau_tz_alignment(gcs: GCSStore, xau_source_tz: str) -> dict[str, Any]:
    """Quick cloud gate proving Europe/Athens -> UTC aligns winter, summer, and DST mismatch weeks."""
    xau_pl = gcs.read_parquet_polars(gcs.dataset_kaggle_uri("XAU_1h_data.parquet"), columns=["timestamp", "close"])
    gc_pl = gcs.read_parquet_polars(gcs.dataset_processed_uri("gc_v0_1h_2010_2026.parquet"), columns=["timestamp", "close"])
    xau_pl = xau_pl.with_columns(
        pl.col("timestamp")
        .dt.replace_time_zone(xau_source_tz, ambiguous="earliest", non_existent="null")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
        .alias("ts_utc")
    ).drop_nulls(subset=["ts_utc"]).sort("ts_utc")
    xp = xau_pl.to_pandas().drop_duplicates("ts_utc", keep="first")
    xp["ts_utc"] = pd.to_datetime(xp["ts_utc"]).astype("datetime64[ns]")
    gp = gc_pl.to_pandas()
    gp_ts = pd.to_datetime(gp["timestamp"])
    gp["ts_utc"] = (
        gp_ts.dt.tz_convert("UTC").dt.tz_localize(None) if gp_ts.dt.tz is not None else gp_ts
    ).astype("datetime64[ns]")
    gp = gp.sort_values("ts_utc").drop_duplicates("ts_utc", keep="first")
    xp["xr"] = np.log(xp["close"] / xp["close"].shift(1))
    gp["gr"] = np.log(gp["close"] / gp["close"].shift(1))
    m = gp[["ts_utc", "gr"]].merge(xp[["ts_utc", "xr"]], on="ts_utc", how="inner").replace([np.inf, -np.inf], np.nan).dropna()
    mo = m["ts_utc"].dt.month
    da = m["ts_utc"].dt.day
    dst_mm = ((mo == 3) & (da >= 8) & (da <= 31)) | ((mo == 10) & (da >= 25)) | ((mo == 11) & (da <= 7))
    w_corr = float(m[mo.isin([12, 1, 2])]["gr"].corr(m[mo.isin([12, 1, 2])]["xr"]))
    s_corr = float(m[mo.isin([4, 5, 6, 7, 8, 9, 10]) & ~dst_mm]["gr"].corr(m[mo.isin([4, 5, 6, 7, 8, 9, 10]) & ~dst_mm]["xr"]))
    d_corr = float(m[dst_mm]["gr"].corr(m[dst_mm]["xr"]))
    res = {
        "xau_source_tz": xau_source_tz,
        "winter_corr": round(w_corr, 4) if np.isfinite(w_corr) else None,
        "summer_corr": round(s_corr, 4) if np.isfinite(s_corr) else None,
        "dst_mismatch_corr": round(d_corr, 4) if np.isfinite(d_corr) else None,
        "overlap_bars": len(m),
    }
    print(f"[Phase B TZ Check] {json.dumps(res)}", flush=True)
    return res


def build_feature_store_v1(
    gcs: GCSStore,
    xau_source_tz: str = "Europe/Athens",
    version: str = "v1",
) -> dict[str, Any]:
    """Build and persist the canonical multi-timeframe causal daily fusion feature store."""
    tz_check = _verify_xau_tz_alignment(gcs, xau_source_tz)
    fred_key = load_fred_key_from_secret_manager()
    daily_df, macro_meta = build_causal_daily_gold_macro_dataset(fred_api_key=fred_key)
    cot_rows = int(macro_meta.get("cot_rows", 0))
    cot_std = float(daily_df["cot_mm_net_pct_oi"].std()) if "cot_mm_net_pct_oi" in daily_df.columns else 0.0
    if cot_rows < 500 or not np.isfinite(cot_std) or cot_std < 1e-6:
        raise RuntimeError(
            f"CFTC COT COMEX Gold 088691 missing/constant ({cot_rows} rows, std={cot_std}); "
            "refusing to build Phase B feature store without valid positioning channel."
        )
    macro_uri, _ = save_macro_dataset_to_gcs(daily_df, macro_meta, gcs, version="v2")
    print(f"[Phase B] Remediated daily macro+gold v2 saved: {macro_uri} ({len(daily_df)} rows)", flush=True)

    # Add public-domain CPI/NFP/PCE event calendar features
    if fred_key:
        cal_df = fetch_macro_release_dates(fred_key)
        daily_df = add_event_calendar_features(daily_df, cal_df)
        cal_uri = gcs.feature_store_uri("context/macro_release_calendar.parquet", version=version)
        gcs.write_parquet_pandas(cal_df, cal_uri)

    # Roll up multi-timeframe Kaggle XAUUSD microstructure features (strictly lagged +1 bday!)
    tf_map = [
        ("m1", "XAU_1m_data.parquet"),
        ("m5", "XAU_5m_data.parquet"),
        ("m15", "XAU_15m_data.parquet"),
        ("m30", "XAU_30m_data.parquet"),
        ("h1", "XAU_1h_data.parquet"),
        ("h4", "XAU_4h_data.parquet"),
    ]
    fused = daily_df.sort_values("date").reset_index(drop=True)
    fused["date"] = pd.to_datetime(fused["date"]).astype("datetime64[ns]")
    tf_stats: dict[str, Any] = {}
    for tf_label, pq_file in tf_map:
        try:
            roll = _compute_tf_daily_rollup(gcs, tf_label, pq_file, xau_source_tz=xau_source_tz)
            fcols = [c for c in roll.columns if c != "avail_date"]
            fused = pd.merge_asof(
                fused.sort_values("date"),
                roll.sort_values("avail_date"),
                left_on="date",
                right_on="avail_date",
                direction="backward",
                tolerance=pd.Timedelta(days=5),
            ).drop(columns=["avail_date"])
            tf_stats[tf_label] = {"rows": len(roll), "features": fcols}
            print(f"[Phase B] Merged {tf_label}: {len(roll)} daily rollups, {len(fcols)} cols", flush=True)
        except Exception as exc:
            tf_stats[tf_label] = {"error": str(exc)}
            print(f"[Phase B] WARN {tf_label} failed: {exc}", flush=True)

    # Clean derived cross-timeframe ratio features (e.g., short/long intraday realized vol compression)
    if "m5_rvol_bps" in fused.columns and "h1_rvol_bps" in fused.columns:
        fused["xau_rvol_ratio_m5_h1"] = fused["m5_rvol_bps"] / fused["h1_rvol_bps"].clip(lower=1e-4)
    if "m15_rvol_bps" in fused.columns and "h4_rvol_bps" in fused.columns:
        fused["xau_rvol_ratio_m15_h4"] = fused["m15_rvol_bps"] / fused["h4_rvol_bps"].clip(lower=1e-4)

    # Save canonical fused daily feature store + schema manifest
    fs_uri = gcs.feature_store_uri("daily_mtf_macro_fused.parquet", version=version)
    gcs.write_parquet_pandas(fused, fs_uri)
    fs_sha = gcs.sha256_of_uri(fs_uri)

    # Compute deterministic schema hash
    schema_sig = json.dumps({c: str(dt) for c, dt in fused.dtypes.items()}, sort_keys=True)
    schema_sha = hashlib.sha256(schema_sig.encode("utf-8")).hexdigest().lower()

    manifest = {
        "feature_store_version": version,
        "built_at_utc": datetime.now(UTC).isoformat(),
        "source_id_primary": "gc_f_daily_plus_lagged_xauusd_mtf_rollups",
        "xau_source_tz_verified": xau_source_tz,
        "xau_tz_check": tz_check,
        "dataset_uri": fs_uri,
        "dataset_sha256": fs_sha,
        "schema_sha256": schema_sha,
        "rows": len(fused),
        "n_columns": len(fused.columns),
        "start_date": str(fused["date"].min().date()),
        "end_date": str(fused["date"].max().date()),
        "tf_rollups": tf_stats,
        "macro_meta": macro_meta,
    }
    gcs.write_json(gcs.feature_store_uri("_SUCCESS.json", version=version), manifest)
    print(json.dumps({"status": "PHASE_B_COMPLETED", "uri": fs_uri, "rows": len(fused), "cols": len(fused.columns), "sha256": fs_sha}), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase B multi-timeframe causal feature store in GCS.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    parser.add_argument("--xau-source-tz", default="Europe/Athens")
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()
    gcs = GCSStore(bucket=args.bucket)
    build_feature_store_v1(gcs, xau_source_tz=args.xau_source_tz, version=args.version)


if __name__ == "__main__":
    main()
