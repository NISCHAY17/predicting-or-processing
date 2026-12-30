"""Feature Store v4 — Adds causal 2015–2026 GDELT 2.0 Events tone/Goldstein/conflict signals.

Reads verified `datasets/feature_store/v3/daily_mtf_macro_har.parquet` and
`datasets/macro/gdelt_events_daily_2015_2026.parquet` (4,333 days, `avail_date = obs_date + 1 BDay`,
built in parallel via BigQuery free tier in `us-west1`). Joins strictly backward via `merge_asof`
with availability mask `is_avail_gdelt_ev`.

Outputs `datasets/feature_store/v4/daily_mtf_macro_har_gdelt.parquet` + `_SUCCESS.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from cloud.gcs_store import GCSStore


def build_feature_store_v4(gcs: GCSStore, src_version: str = "v3", dst_version: str = "v4") -> dict[str, Any]:
    src_uri = gcs.feature_store_uri("daily_mtf_macro_har.parquet", version=src_version)
    src_sha = gcs.sha256_of_uri(src_uri)
    df = gcs.read_parquet_polars(src_uri).to_pandas()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.sort_values("date").reset_index(drop=True)

    gdelt_uri = gcs.dataset_macro_uri("gdelt_events_daily_2015_2026.parquet")
    gdelt_sha = gcs.sha256_of_uri(gdelt_uri)
    gdf = gcs.read_parquet_polars(gdelt_uri).to_pandas()
    gdf["avail_date"] = pd.to_datetime(gdf["avail_date"]).astype("datetime64[ns]")
    keep_cols = [
        "avail_date",
        "gdelt_tone_mean",
        "gdelt_tone_std",
        "gdelt_goldstein_mean",
        "gdelt_conflict_share",
        "gdelt_force_share",
        "gdelt_log_mentions",
        "gdelt_major_tone_mean",
        "gdelt_tone_z60",
        "gdelt_conflict_z60",
    ]
    keep_cols = [c for c in keep_cols if c in gdf.columns]
    g_sub = gdf[keep_cols].rename(columns={"avail_date": "_av_gdelt_ev"}).sort_values("_av_gdelt_ev")

    merged = pd.merge_asof(
        df,
        g_sub,
        left_on="date",
        right_on="_av_gdelt_ev",
        direction="backward",
        tolerance=pd.Timedelta(days=5),
    )
    merged["is_avail_gdelt_ev"] = merged["_av_gdelt_ev"].notna().astype("int8")
    merged = merged.drop(columns=["_av_gdelt_ev"])

    dst_uri = gcs.feature_store_uri("daily_mtf_macro_har_gdelt.parquet", version=dst_version)
    gcs.write_parquet_pandas(merged, dst_uri)
    dst_sha = gcs.sha256_of_uri(dst_uri)
    schema_sig = json.dumps({c: str(dt) for c, dt in merged.dtypes.items()}, sort_keys=True)
    schema_sha = hashlib.sha256(schema_sig.encode("utf-8")).hexdigest().lower()

    manifest = {
        "feature_store_version": dst_version,
        "parent_v3_uri": src_uri,
        "parent_v3_sha256": src_sha,
        "gdelt_uri": gdelt_uri,
        "gdelt_sha256": gdelt_sha,
        "built_at_utc": datetime.now(UTC).isoformat(),
        "dataset_uri": dst_uri,
        "dataset_sha256": dst_sha,
        "schema_sha256": schema_sha,
        "rows": int(len(merged)),
        "n_columns": int(len(merged.columns)),
        "gdelt_avail_rows": int(merged["is_avail_gdelt_ev"].sum()),
    }
    gcs.write_json(gcs.feature_store_uri("_SUCCESS.json", version=dst_version), manifest)
    print(json.dumps({"status": "FS_V4_COMPLETED", "rows": len(merged), "cols": len(merged.columns), "gdelt_avail": manifest["gdelt_avail_rows"], "sha256": dst_sha}), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build feature store v4 adding GDELT 2.0 Events sentiment.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    parser.add_argument("--src-version", default="v3")
    parser.add_argument("--dst-version", default="v4")
    args = parser.parse_args()
    build_feature_store_v4(GCSStore(bucket=args.bucket), src_version=args.src_version, dst_version=args.dst_version)


if __name__ == "__main__":
    main()
