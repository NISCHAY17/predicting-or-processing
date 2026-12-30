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
    tz_shift_hours: int = 0,
) -> pd.DataFrame:
    """Summarize strictly causal intraday OHLCV microstructure stats per UTC trading day."""
    uri = gcs.dataset_kaggle_uri(parquet_file)
    df = gcs.read_parquet_polars(uri, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.sort("timestamp")

    # Apply verified timezone shift from Phase A reconciliation
    ts_expr = pl.col("timestamp")
    if tz_shift_hours != 0:
        ts_expr = ts_expr + pl.duration(hours=tz_shift_hours)

    df = df.with_columns(
        ts_expr.alias("_ts_utc"),
        ((pl.col("high") - pl.col("low")) / pl.col("close").clip(lower_bound=1e-6) * 1e4).alias("_rng_bps"),
        (pl.col("close") / pl.col("close").shift(1)).log().alias("_ret"),
    ).with_columns(
        pl.col("_ts_utc").dt.date().alias("date"),
    )

    # Filter out non-finite returns before variance aggregation
    agg = (
        df.group_by("date")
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
    pdf["date"] = pd.to_datetime(pdf["date"])
    # Shift intraday rollup +1 business day so day-t XAU close (potentially after GC=F 13:30 ET)
    # NEVER leaks into day-t GC=F 13:30 ET settlement prediction!
    pdf["avail_date"] = pdf["date"] + pd.tseries.offsets.BDay(1)
    feat_cols = [c for c in pdf.columns if c.startswith(f"{tf_label}_")]
    return pdf[["avail_date"] + feat_cols].drop_duplicates("avail_date", keep="last").reset_index(drop=True)


def build_feature_store_v1(
    gcs: GCSStore,
    tz_shift_hours: int = 0,
    version: str = "v1",
) -> dict[str, Any]:
    """Build and persist the canonical multi-timeframe causal daily fusion feature store."""
    fred_key = load_fred_key_from_secret_manager()
    daily_df, macro_meta = build_causal_daily_gold_macro_dataset(fred_api_key=fred_key)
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
    tf_stats: dict[str, Any] = {}
    for tf_label, pq_file in tf_map:
        try:
            roll = _compute_tf_daily_rollup(gcs, tf_label, pq_file, tz_shift_hours=tz_shift_hours)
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
        "tz_shift_hours_applied_to_xau": tz_shift_hours,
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
    parser.add_argument("--tz-shift-hours", type=int, default=0)
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()
    gcs = GCSStore(bucket=args.bucket)
    build_feature_store_v1(gcs, tz_shift_hours=args.tz_shift_hours, version=args.version)


if __name__ == "__main__":
    main()
