"""2001-2026 cloud-only Gold, Cross-Asset, Macro, Fear, COT, and News ingestion.

Uses:
- FRED API (key from GCP Secret Manager: FRED_API_KEY) for real yields, inflation,
  USD, Fed Funds, credit spreads, VIX, and GVZ (Gold Fear Index).
- CFTC Commitments of Traders (COT) Socrata API (zero key) with Friday release-lag
  to prevent Tuesday->Thursday look-ahead leakage.
- GDELT DOC 2.0 API (zero key) for global geopolitical/gold news tone & sentiment.
- Yahoo Finance daily OHLCV (zero key) for GC=F, SI=F, DX-Y.NYB, ^TNX, ^VIX, ^GVZ,
  GLD, TIP, and CL=F back to 2001.

All outputs are persisted directly to GCS (`gs://BUCKET/datasets/macro/...`).
"""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import requests

FRED_SERIES: dict[str, str] = {
    "GVZCLS": "fred_gvz",           # CBOE Gold ETF Volatility Index (Gold Fear)
    "VIXCLS": "fred_vix",           # CBOE Equity VIX (Broad Fear)
    "DFII10": "fred_real_yield_10y",  # 10Y TIPS Real Yield
    "T10YIE": "fred_breakeven_10y",   # 10Y Breakeven Inflation
    "DGS10": "fred_nom_yield_10y",    # 10Y Nominal Treasury Yield
    "T10Y2Y": "fred_curve_10y2y",     # 10Y-2Y Yield Curve
    "DTWEXBGS": "fred_usd_broad",     # Broad Trade-Weighted USD
    "FEDFUNDS": "fred_fedfunds",      # Effective Fed Funds Rate
    "BAMLH0A0HYM2": "fred_hy_oas",    # US High-Yield Credit Spread (Stress/Fear)
}

YF_TICKERS: dict[str, str] = {
    "GC=F": "gold",
    "SI=F": "silver",
    "DX-Y.NYB": "dxy",
    "^TNX": "us10y",
    "^VIX": "vix",
    "^GVZ": "gvz",
    "GLD": "gld",
    "TIP": "tip",
    "CL=F": "crude",
}


def load_fred_key_from_secret_manager(project_number: str = "533387433100") -> str | None:
    """Fetch FRED_API_KEY from GCP Secret Manager without printing it."""
    try:
        from google.cloud import secretmanager

        client = secretmanager.SecretManagerServiceClient()
        name = f"projects/{project_number}/secrets/FRED_API_KEY/versions/latest"
        return (
            client.access_secret_version(request={"name": name})
            .payload.data.decode("utf-8")
            .strip()
        )
    except Exception as exc:
        print(f"[warn] Could not load FRED_API_KEY from Secret Manager: {type(exc).__name__}", flush=True)
        return None


def fetch_fred_series(
    api_key: str,
    start_date: str = "2000-01-01",
    end_date: str = "2026-12-30",
) -> pd.DataFrame:
    """Download macro & fear series from FRED and shift +1 business day for causal alignment."""
    frames: list[pd.DataFrame] = []
    for sid, col_name in FRED_SERIES.items():
        url = "https://api.stlouisfed.org/fred/series/observations"
        params = {
            "series_id": sid,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": start_date,
            "observation_end": end_date,
        }
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            obs = r.json().get("observations", [])
            rows = []
            for o in obs:
                val = o.get("value", ".")
                if val in (".", "", None):
                    continue
                rows.append((pd.Timestamp(o["date"]), float(val)))
            if not rows:
                continue
            df_s = pd.DataFrame(rows, columns=["date", col_name]).sort_values("date")
            # Causal lag: daily close/macro release becomes available on the next trading day
            df_s[col_name] = df_s[col_name].shift(1)
            frames.append(df_s.dropna())
            print(f"[FRED] {sid} -> {col_name}: {len(df_s)} rows", flush=True)
        except Exception as exc:
            print(f"[FRED] {sid} failed: {exc}", flush=True)

    if not frames:
        return pd.DataFrame(columns=["date"])
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on="date", how="outer")
    return merged.sort_values("date").reset_index(drop=True)


def fetch_cftc_gold_cot(start_date: str = "2000-01-01") -> pd.DataFrame:
    """Fetch weekly CFTC Disaggregated Gold Futures-Only COT positioning (zero key).

    Anti-leakage rule: COT Tuesday snapshot is published Friday 15:30 ET, so we add
    +4 calendar days to align availability to the following trading session.
    """
    url = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
    params = {
        "$where": f"commodity_name='GOLD' AND report_date_as_yyyy_mm_dd>='{start_date}T00:00:00'",
        "$limit": 5000,
        "$order": "report_date_as_yyyy_mm_dd ASC",
    }
    try:
        r = requests.get(url, params=params, timeout=45)
        r.raise_for_status()
        data = r.json()
        if not data:
            # Fallback LIKE filter for legacy naming variations
            params["$where"] = (
                f"upper(market_and_exchange_names) LIKE '%GOLD - COMMODITY%' "
                f"AND report_date_as_yyyy_mm_dd>='{start_date}T00:00:00'"
            )
            r = requests.get(url, params=params, timeout=45)
            r.raise_for_status()
            data = r.json()
        rows = []
        for item in data:
            rd = item.get("report_date_as_yyyy_mm_dd")
            oi = float(item.get("open_interest_all", 0) or 0)
            mm_l = float(item.get("m_money_positions_long_all", 0) or 0)
            mm_s = float(item.get("m_money_positions_short_all", 0) or 0)
            pm_l = float(item.get("prod_merc_positions_long_all", 0) or 0)
            pm_s = float(item.get("prod_merc_positions_short_all", 0) or 0)
            if rd and oi > 0:
                avail_dt = pd.Timestamp(rd[:10]) + pd.Timedelta(days=4)
                rows.append(
                    {
                        "date": avail_dt,
                        "cot_mm_net_pct_oi": (mm_l - mm_s) / oi,
                        "cot_pm_net_pct_oi": (pm_l - pm_s) / oi,
                        "cot_open_interest": oi,
                    }
                )
        df = pd.DataFrame(rows).sort_values("date").drop_duplicates("date", keep="last")
        print(f"[CFTC COT] Gold disaggregated: {len(df)} weekly releases", flush=True)
        return df.reset_index(drop=True)
    except Exception as exc:
        print(f"[CFTC COT] failed: {exc}", flush=True)
        return pd.DataFrame(columns=["date"])


def fetch_gdelt_gold_tone(
    query: str = "gold inflation war fed recession",
    timespan: str = "1y",
) -> pd.DataFrame:
    """Fetch recent global news tone/sentiment from GDELT DOC 2.0 (zero key).

    Note: GDELT DOC 2.0 API returns rolling history (typically recent months to 1 year)
    for tonechart queries; earlier years are flagged missing rather than fabricated.
    """
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
        "mode": "tonechart",
        "timespan": timespan,
        "format": "json",
    }
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        payload = r.json()
        bins = payload.get("tonechart", [])
        rows = [
            {
                "tone_bin": float(b.get("bin", 0)),
                "article_count": int(b.get("count", 0)),
            }
            for b in bins
        ]
        # Fetch daily volume timeline as well for date-indexed news intensity
        params_vol = {
            "query": query,
            "mode": "timelinevolraw",
            "timespan": timespan,
            "format": "json",
        }
        rv = requests.get(url, params=params_vol, timeout=30)
        rv.raise_for_status()
        tl = rv.json().get("timeline", [])
        v_rows = []
        if tl and "data" in tl[0]:
            for pt in tl[0]["data"]:
                dt_raw = pt.get("date", "")
                if len(dt_raw) >= 8:
                    d = pd.Timestamp(f"{dt_raw[:4]}-{dt_raw[4:6]}-{dt_raw[6:8]}")
                    v_rows.append({"date": d, "gdelt_news_vol": float(pt.get("value", 0.0))})
        df = pd.DataFrame(v_rows)
        if not df.empty:
            df = df.groupby("date", as_index=False)["gdelt_news_vol"].mean()
            # Lag by +1 day for strict causality
            df["gdelt_news_vol"] = df["gdelt_news_vol"].shift(1)
            df = df.dropna()
        print(f"[GDELT] tone_bins={len(rows)}, daily_vol_rows={len(df)}", flush=True)
        return df
    except Exception as exc:
        print(f"[GDELT] unavailable ({exc}); proceeding without fabricated news.", flush=True)
        return pd.DataFrame(columns=["date"])


def fetch_yfinance_cross_assets(
    start_date: str = "2000-08-01",
    end_date: str = "2026-12-30",
) -> pd.DataFrame:
    """Download 2001-2026 daily Gold & cross-asset OHLCV via yfinance (zero key)."""
    import yfinance as yf

    merged: pd.DataFrame | None = None
    for ticker, alias in YF_TICKERS.items():
        try:
            hist = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                interval="1d",
                auto_adjust=False,
                progress=False,
            )
            if hist is None or hist.empty:
                continue
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)
            hist = hist.reset_index()
            dt_col = "Date" if "Date" in hist.columns else hist.columns[0]
            sub = pd.DataFrame({"date": pd.to_datetime(hist[dt_col]).dt.tz_localize(None)})
            if alias == "gold":
                sub["open"] = hist["Open"].astype(float).values
                sub["high"] = hist["High"].astype(float).values
                sub["low"] = hist["Low"].astype(float).values
                sub["close"] = hist["Close"].astype(float).values
                sub["volume"] = hist["Volume"].fillna(0.0).astype(float).values
            else:
                sub[f"{alias}_close"] = hist["Close"].astype(float).values
            print(f"[yfinance] {ticker} -> {alias}: {len(sub)} daily bars", flush=True)
            merged = sub if merged is None else merged.merge(sub, on="date", how="outer")
        except Exception as exc:
            print(f"[yfinance] {ticker} failed: {exc}", flush=True)

    if merged is None:
        raise RuntimeError("Failed to fetch gold baseline history from yfinance.")
    return merged.sort_values("date").reset_index(drop=True)


def build_causal_daily_gold_macro_dataset(
    fred_api_key: str | None = None,
    start_date: str = "2000-08-01",
    end_date: str = "2026-12-30",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build unified 2001-2026 causal daily dataset with technical + macro + fear + COT + news."""
    px = fetch_yfinance_cross_assets(start_date=start_date, end_date=end_date)
    px = px.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)

    # Forward-fill lagged cross-asset closes cleanly (causal only)
    for col in [c for c in px.columns if c.endswith("_close")]:
        px[col] = px[col].ffill()

    # Merge FRED (already shifted +1 day)
    if fred_api_key:
        fred_df = fetch_fred_series(fred_api_key, start_date="2000-01-01", end_date=end_date)
        if not fred_df.empty:
            px = pd.merge_asof(px, fred_df.sort_values("date"), on="date", direction="backward")
            for c in fred_df.columns:
                if c != "date":
                    px[c] = px[c].ffill()

    # Merge CFTC COT (already shifted +4 days for Friday release lag)
    cot_df = fetch_cftc_gold_cot(start_date="2000-01-01")
    if not cot_df.empty:
        px = pd.merge_asof(px, cot_df.sort_values("date"), on="date", direction="backward")
        for c in cot_df.columns:
            if c != "date":
                px[c] = px[c].ffill()

    # Merge GDELT recent news intensity (lagged +1 day)
    gdelt_df = fetch_gdelt_gold_tone()
    if not gdelt_df.empty:
        px = pd.merge_asof(px, gdelt_df.sort_values("date"), on="date", direction="backward")

    # Strictly causal multi-scale technical indicators (1d, 5d, 20d, 60d)
    close = px["close"].astype(float)
    ret_1d = np.log(close / close.shift(1))
    px["ret_1d"] = ret_1d
    px["ret_5d"] = ret_1d.rolling(5).sum()
    px["ret_20d"] = ret_1d.rolling(20).sum()
    px["ret_60d"] = ret_1d.rolling(60).sum()

    # RSI-14 (Wilder EMA)
    gain = ret_1d.clip(lower=0.0)
    loss = (-ret_1d).clip(lower=0.0)
    avg_g = gain.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    avg_l = loss.ewm(alpha=1.0 / 14.0, adjust=False).mean().clip(lower=1e-12)
    px["rsi_14"] = 100.0 - (100.0 / (1.0 + avg_g / avg_l))

    # ATR-14 (% of close)
    prev_c = close.shift(1)
    tr = pd.concat(
        [px["high"] - px["low"], (px["high"] - prev_c).abs(), (px["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    px["atr_14_bps"] = (tr.ewm(alpha=1.0 / 14.0, adjust=False).mean() / close) * 1e4

    # Rolling 20-day VWAP-proxy distance (price vs volume-weighted typical price)
    tp = (px["high"] + px["low"] + px["close"]) / 3.0
    vol = px["volume"].clip(lower=1.0)
    vwap_20 = (tp * vol).rolling(20).sum() / vol.rolling(20).sum()
    px["dist_vwap20_bps"] = ((close - vwap_20) / vwap_20) * 1e4

    # Realized volatility & volume z-score
    px["rvol_10d_bps"] = ret_1d.rolling(10).std() * 1e4
    px["rvol_30d_bps"] = ret_1d.rolling(30).std() * 1e4
    px["vol_ratio_10_30"] = px["rvol_10d_bps"] / px["rvol_30d_bps"].clip(lower=1e-6)
    px["vol_z_20"] = (px["volume"] - px["volume"].rolling(20).mean()) / px["volume"].rolling(20).std().clip(lower=1.0)

    # Cross-asset & macro fear features (all strictly causal)
    if "silver_close" in px.columns:
        px["gold_silver_ratio"] = close / px["silver_close"].clip(lower=1e-3)
        px["silver_ret_5d"] = np.log(px["silver_close"] / px["silver_close"].shift(5))
    if "dxy_close" in px.columns:
        px["dxy_ret_5d"] = np.log(px["dxy_close"] / px["dxy_close"].shift(5))
        px["dxy_ret_20d"] = np.log(px["dxy_close"] / px["dxy_close"].shift(20))
    if "us10y_close" in px.columns:
        px["us10y_chg_5d"] = px["us10y_close"] - px["us10y_close"].shift(5)
    if "vix_close" in px.columns:
        px["vix_z_60"] = (px["vix_close"] - px["vix_close"].rolling(60).mean()) / px["vix_close"].rolling(60).std().clip(lower=1e-3)
    if "gvz_close" in px.columns and "vix_close" in px.columns:
        px["gvz_vix_ratio"] = px["gvz_close"] / px["vix_close"].clip(lower=1e-3)
    if "crude_close" in px.columns:
        px["crude_ret_20d"] = np.log(px["crude_close"] / px["crude_close"].shift(20))
    if "fred_real_yield_10y" in px.columns:
        px["real_yield_chg_20d"] = px["fred_real_yield_10y"] - px["fred_real_yield_10y"].shift(20)
    if "fred_breakeven_10y" in px.columns:
        px["breakeven_chg_20d"] = px["fred_breakeven_10y"] - px["fred_breakeven_10y"].shift(20)

    # Targets: 1-day and 5-day strictly forward log returns (never in feature list!)
    px["target_fwd_ret_1d"] = np.log(close.shift(-1) / close)
    px["target_fwd_up_1d"] = (px["target_fwd_ret_1d"] > 0.0).astype(float)
    px["target_fwd_ret_5d"] = np.log(close.shift(-5) / close)
    px["target_fwd_up_5d"] = (px["target_fwd_ret_5d"] > 0.0).astype(float)
    px["year"] = px["date"].dt.year

    # Save provenance summary
    meta = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "start_date": str(px["date"].min().date()),
        "end_date": str(px["date"].max().date()),
        "rows": len(px),
        "columns": list(px.columns),
        "years": sorted(int(y) for y in px["year"].unique()),
        "fred_enabled": bool(fred_api_key),
        "cot_rows": int(px["cot_mm_net_pct_oi"].notna().sum()) if "cot_mm_net_pct_oi" in px.columns else 0,
        "gvz_rows": int(px["fred_gvz"].notna().sum()) if "fred_gvz" in px.columns else 0,
        "gdelt_rows": int(px["gdelt_news_vol"].notna().sum()) if "gdelt_news_vol" in px.columns else 0,
    }
    return px, meta


def save_macro_dataset_to_gcs(
    df: pd.DataFrame,
    meta: dict[str, Any],
    gcs_store: Any,
) -> tuple[str, str]:
    """Persist the unified 2001-2026 macro/gold Parquet + metadata JSON directly to GCS."""
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, compression="zstd")
    pq_uri = f"gs://{gcs_store.bucket}/datasets/macro/gold_macro_2001_2026.parquet"
    meta_uri = f"gs://{gcs_store.bucket}/datasets/macro/gold_macro_2001_2026_meta.json"
    gcs_store.write_bytes(pq_uri, buf.getvalue(), content_type="application/octet-stream")
    gcs_store.write_json(meta_uri, meta)
    return pq_uri, json.dumps(meta)
