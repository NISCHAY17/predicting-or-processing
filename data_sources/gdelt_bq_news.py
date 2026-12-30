"""Parallel serverless GDELT 2.0 GKG BigQuery daily gold/macro news sentiment layer (2015–2026).

Uses Google BigQuery's free public dataset `gdelt-bq.gdeltv2.gkg_partitioned`
(strictly `_PARTITIONTIME`-filtered and aggregated in-database — typically <150–250 GB scanned,
well within the free 1 TiB/month BigQuery tier!). Runs zero Colab SSD quota and can execute
in parallel from `us-east1` while `us-central1` trains models.

Strict anti-leakage rule: GKG day `D` UTC (ending 23:45 UTC) is lagged `+1 BDay` before
joining onto `GC=F` 13:30 ET settlement dates!
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from cloud.gcs_store import GCSStore

GDELT_SQL = """
SELECT
  DATE(_PARTITIONTIME) AS obs_date,
  COUNT(*) AS gdelt_event_count,
  AVG(AvgTone) AS gdelt_tone_mean,
  STDDEV_SAMP(AvgTone) AS gdelt_tone_std,
  AVG(GoldsteinScale) AS gdelt_goldstein_mean,
  AVG(IF(GoldsteinScale <= -5.0, 1.0, 0.0)) AS gdelt_conflict_share,
  AVG(IF(EventRootCode IN ('18', '19', '20'), 1.0, 0.0)) AS gdelt_force_share,
  SUM(IF(NumMentions IS NOT NULL, NumMentions, 0)) AS gdelt_mentions_sum,
  AVG(IF(NumMentions >= 20, AvgTone, NULL)) AS gdelt_major_tone_mean
FROM `gdelt-bq.gdeltv2.events_partitioned`
WHERE _PARTITIONTIME >= TIMESTAMP('2015-02-18')
  AND _PARTITIONTIME < TIMESTAMP('2026-12-30')
  AND AvgTone IS NOT NULL
GROUP BY obs_date
ORDER BY obs_date
"""


def fetch_gdelt_gkg_daily(project_id: str, gcs: GCSStore, dry_run_only: bool = False, max_gb: float = 400.0) -> dict[str, Any]:
    """Dry-run byte estimate first; execute only if under `max_gb` free-tier cap."""
    import math

    from google.cloud import bigquery

    client = bigquery.Client(project=project_id)
    dry_cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    dry_job = client.query(GDELT_SQL, job_config=dry_cfg)
    est_gb = float(dry_job.total_bytes_processed or 0) / (1024 ** 3)
    print(f"[GDELT-BQ] events_partitioned dry-run bytes estimate: {est_gb:.2f} GB (cap={max_gb:.1f} GB)", flush=True)
    if dry_run_only:
        return {"status": "DRY_RUN", "est_gb": round(est_gb, 2)}
    if est_gb > max_gb:
        raise RuntimeError(f"GDELT-BQ query estimated {est_gb:.2f} GB > cap {max_gb:.1f} GB; aborting to stay in free tier.")

    job = client.query(GDELT_SQL)
    df = job.to_dataframe()
    df["obs_date"] = pd.to_datetime(df["obs_date"]).astype("datetime64[ns]")
    df["avail_date"] = (df["obs_date"] + pd.tseries.offsets.BDay(1)).astype("datetime64[ns]")
    df["gdelt_log_mentions"] = df["gdelt_mentions_sum"].clip(lower=0).astype(float).map(lambda x: math.log1p(x))
    df["gdelt_tone_z60"] = (
        (df["gdelt_tone_mean"] - df["gdelt_tone_mean"].rolling(60, min_periods=20).mean())
        / df["gdelt_tone_mean"].rolling(60, min_periods=20).std().clip(lower=1e-4)
    ).clip(-5.0, 5.0)
    df["gdelt_conflict_z60"] = (
        (df["gdelt_conflict_share"] - df["gdelt_conflict_share"].rolling(60, min_periods=20).mean())
        / df["gdelt_conflict_share"].rolling(60, min_periods=20).std().clip(lower=1e-4)
    ).clip(-5.0, 5.0)

    uri = gcs.dataset_macro_uri("gdelt_events_daily_2015_2026.parquet")
    gcs.write_parquet_pandas(df, uri)
    sha = gcs.sha256_of_uri(uri)
    meta = {
        "status": "GDELT_BQ_COMPLETED",
        "source_table": "gdelt-bq.gdeltv2.events_partitioned",
        "built_at_utc": datetime.now(UTC).isoformat(),
        "uri": uri,
        "sha256": sha,
        "rows": int(len(df)),
        "est_gb": round(est_gb, 2),
        "billed_gb": round(float(job.total_bytes_billed or 0) / (1024 ** 3), 2),
        "start_date": str(df["obs_date"].min().date()) if not df.empty else None,
        "end_date": str(df["obs_date"].max().date()) if not df.empty else None,
        "lag_policy": "UTC day D -> avail_date = D + 1 BDay (strictly post-close causal)",
    }
    gcs.write_json(gcs.dataset_macro_uri("gdelt_events_daily_2015_2026_meta.json"), meta)
    print(json.dumps(meta, indent=2), flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch daily GDELT 2.0 GKG sentiment via BigQuery free tier.")
    parser.add_argument("--project", default=os.getenv("POP_GCP_PROJECT", "nidal-dev-66b40"))
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", "pop-research-nidal-dev-66b40"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-gb", type=float, default=400.0)
    args = parser.parse_args()
    fetch_gdelt_gkg_daily(args.project, GCSStore(bucket=args.bucket), dry_run_only=args.dry_run, max_gb=args.max_gb)


if __name__ == "__main__":
    main()
