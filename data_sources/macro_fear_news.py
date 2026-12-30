"""2001-2026 point-in-time Gold, Cross-Asset, Macro, Fear, COT, and News ingestion.

Remediations applied from independent Agents 01, 04, and 05 audits:
- Cross-assets (`SI=F`, `CL=F`, `^TNX`, `GLD`, `TIP`, `^VIX`, `^GVZ`, `DX-Y.NYB`)
  are shifted +1 trading day relative to `GC=F` 13:30 ET settlement (zero same-day look-ahead).
- `auto_adjust=True` for dividend-paying ETFs (`GLD`, `TIP`).
- Negative crude guard (`CL=F <= 0` in Apr 2020) avoids NaN/Inf log errors.
- Series-specific conservative FRED publication lags (DTWEXBGS weekly +7d, H.15 +2 bdays,
  FEDFUNDS next-month +3 bdays, VIX/GVZ +1 bday). Documented FRED ToS restriction applies
  for commercial ML deployment — plan public-domain primary publisher migration.
- CFTC COT strictly filtered to `cftc_contract_market_code='088691'` (COMEX 100-oz Gold),
  paginated via `$offset`, and lagged +7 calendar days for holiday-week safety.
- Tail `NaN` targets preserved as `NaN` (never cast to `0.0`).
- Per-series availability & staleness masks (`is_avail_*`, `age_days_*`).
- GDELT DOC 2.0 fixed (`OR` logic, `3m` window for tonechart, >=5s pacing) for recent monitoring.
"""

from __future__ import annotations

from datetime import UTC, datetime
import io
import json
import time
from typing import Any

import numpy as np
import pandas as pd
import requests


# (series_id, col_name, lag_kind, lag_amount)
FRED_SERIES_SPEC: list[tuple[str, str, str, int]] = [
    ("GVZCLS", "fred_gvz", "bday", 1),                # T+1 morning
    ("VIXCLS", "fred_vix", "bday", 1),                # T+1 morning
    ("DFII10", "fred_real_yield_10y", "bday", 2),     # H.15 publishes T+1 ~16:15 ET -> safe at T+2 13:30 ET
    ("T10YIE", "fred_breakeven_10y", "bday", 2),      # H.15
    ("DGS10", "fred_nom_yield_10y", "bday", 2),       # H.15
    ("T10Y2Y", "fred_curve_10y2y", "bday", 2),        # H.15
    ("BAMLH0A0HYM2", "fred_hy_oas", "bday", 2),       # T+1 afternoon -> safe at T+2
    ("DTWEXBGS", "fred_usd_broad", "cal_day", 7),     # H.10 weekly Mon release -> conservative +7d
    ("FEDFUNDS", "fred_fedfunds", "next_month_bday", 3),  # Monthly avg -> available 3rd bday of next month
]

YF_TICKERS: dict[str, tuple[str, bool]] = {
    "GC=F": ("gold", False),
    "SI=F": ("silver", False),
    "DX-Y.NYB": ("dxy", False),
    "^TNX": ("us10y", False),
    "^VIX": ("vix", False),
    "^GVZ": ("gvz", False),
    "GLD": ("gld", True),
    "TIP": ("tip", True),
    "CL=F": ("crude", False),
}


def load_fred_key_from_secret_manager(project_id: str | None = None) -> str | None:
    """Fetch FRED_API_KEY from GCP Secret Manager without printing it."""
    import os

    proj = project_id or os.getenv("POP_GCP_PROJECT", "533387433100")
    try:
        from google.cloud import secretmanager

        client = secretmanager.SecretManagerServiceClient()
        name = f"projects/{proj}/secrets/FRED_API_KEY/versions/latest"
        return (
            client.access_secret_version(request={"name": name})
            .payload.data.decode("utf-8")
            .strip()
        )
    except Exception as exc:
        print(f"[warn] Could not load FRED_API_KEY from Secret Manager: {type(exc).__name__}", flush=True)
        return None


def _apply_availability_date(dates: pd.Series, lag_kind: str, lag_amount: int) -> pd.Series:
    """Convert observation date into conservative earliest trading-date availability."""
    if lag_kind == "bday":
        return dates + pd.tseries.offsets.BDay(lag_amount)
    if lag_kind == "cal_day":
        return dates + pd.to_timedelta(lag_amount, unit="D")
    if lag_kind == "next_month_bday":
        return (dates + pd.offsets.MonthBegin(1)) + pd.tseries.offsets.BDay(lag_amount)
    raise ValueError(f"Unknown lag_kind: {lag_kind}")


def fetch_fred_series_pit(
    api_key: str,
    start_date: str = "2000-01-01",
    end_date: str = "2026-12-30",
) -> dict[str, pd.DataFrame]:
    """Fetch FRED series returning per-series DataFrames keyed by conservative `avail_date`."""
    out: dict[str, pd.DataFrame] = {}
    for sid, col_name, lag_kind, lag_amt in FRED_SERIES_SPEC:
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
            df_s = pd.DataFrame(rows, columns=["obs_date", col_name]).sort_values("obs_date")
            df_s["avail_date"] = _apply_availability_date(df_s["obs_date"], lag_kind, lag_amt)
            df_s = df_s.sort_values("avail_date").drop_duplicates("avail_date", keep="last").reset_index(drop=True)
            out[col_name] = df_s
            print(f"[FRED] {sid} -> {col_name} ({lag_kind}+{lag_amt}): {len(df_s)} obs", flush=True)
        except Exception as exc:
            print(f"[FRED] {sid} failed: {exc}", flush=True)
    return out


def _resolve_cot_keys(sample: dict[str, Any]) -> dict[str, str]:
    """Resolve exact CFTC Socrata 72hh-3qpy column names (handles `_all` suffix variations)."""
    keys = list(sample.keys())
    excluded = ("spread", "change", "pct", "traders", "_old", "_other", "conc_")

    def _find(exact_prefs: tuple[str, ...], must_have: tuple[str, ...]) -> str:
        for pref in exact_prefs:
            if pref in sample:
                return pref
        matches = [
            k for k in keys
            if all(tok in k for tok in must_have) and not any(ex in k for ex in excluded)
        ]
        # Prefer `_all` aggregate column if multiple match
        matches.sort(key=lambda k: (0 if k.endswith("_all") else 1, len(k)))
        if not matches:
            raise KeyError(
                f"Missing CFTC COT column for {must_have}; available matching keys: "
                f"{[k for k in keys if any(t in k for t in must_have)]}"
            )
        return matches[0]

    return {
        "oi": _find(("open_interest_all", "open_interest"), ("open_interest",)),
        "mm_l": _find(("m_money_positions_long_all", "m_money_positions_long"), ("m_money", "long")),
        "mm_s": _find(("m_money_positions_short_all", "m_money_positions_short"), ("m_money", "short")),
        "pm_l": _find(("prod_merc_positions_long_all", "prod_merc_positions_long"), ("prod_merc", "long")),
        "pm_s": _find(("prod_merc_positions_short_all", "prod_merc_positions_short"), ("prod_merc", "short")),
    }


def fetch_cftc_gold_cot(start_date: str = "2000-01-01") -> pd.DataFrame:
    """Fetch weekly CFTC Disaggregated COMEX Gold (`088691`) Futures-Only COT with pagination.

    Anti-leakage rule: normal release is Friday 15:30 ET (+3d), holiday release moves to
    Monday 15:30 ET (+6d). Using +7 calendar days guarantees safe availability even on US
    holiday weeks (shutdowns still flagged as potential delays in docs).
    """
    url = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
    all_rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 2000
    where_clause = (
        "cftc_contract_market_code='088691' "
        f"AND report_date_as_yyyy_mm_dd>='{start_date}T00:00:00'"
    )
    used_fallback = False
    skipped_null = 0
    skipped_code = 0
    schema_map: dict[str, str] | None = None

    try:
        while True:
            params = {
                "$where": where_clause,
                "$limit": page_size,
                "$offset": offset,
                "$order": "report_date_as_yyyy_mm_dd ASC",
            }
            r = requests.get(url, params=params, timeout=45)
            r.raise_for_status()
            batch = r.json()
            if not batch and offset == 0 and not used_fallback:
                used_fallback = True
                where_clause = (
                    "upper(market_and_exchange_names) LIKE '%GOLD - COMMODITY%' "
                    f"AND report_date_as_yyyy_mm_dd>='{start_date}T00:00:00'"
                )
                print("[CFTC COT] Exact code query returned 0 rows; trying COMEX market-name fallback.", flush=True)
                continue
            if not batch:
                break
            if schema_map is None:
                schema_map = _resolve_cot_keys(batch[0])
                print(f"[CFTC COT] Resolved schema: {json.dumps(schema_map)}", flush=True)
            for item in batch:
                code = str(item.get("cftc_contract_market_code", "")).strip()
                mkt = str(item.get("market_and_exchange_names", "")).upper()
                if code != "088691" and "GOLD - COMMODITY EXCHANGE" not in mkt:
                    skipped_code += 1
                    continue
                rd = item.get("report_date_as_yyyy_mm_dd")
                oi_raw = item.get(schema_map["oi"])
                mm_l_raw = item.get(schema_map["mm_l"])
                mm_s_raw = item.get(schema_map["mm_s"])
                pm_l_raw = item.get(schema_map["pm_l"])
                pm_s_raw = item.get(schema_map["pm_s"])
                if not rd or None in (oi_raw, mm_l_raw, mm_s_raw, pm_l_raw, pm_s_raw):
                    skipped_null += 1
                    continue
                oi = float(oi_raw)
                if oi <= 0:
                    continue
                obs_dt = pd.Timestamp(rd[:10])
                avail_dt = obs_dt + pd.Timedelta(days=7)
                all_rows.append(
                    {
                        "cot_obs_date": obs_dt,
                        "avail_date": avail_dt,
                        "cot_mm_net_pct_oi": (float(mm_l_raw) - float(mm_s_raw)) / oi,
                        "cot_pm_net_pct_oi": (float(pm_l_raw) - float(pm_s_raw)) / oi,
                        "cot_open_interest": oi,
                    }
                )
            if len(batch) < page_size:
                break
            offset += page_size
            time.sleep(0.25)

        if not all_rows:
            print(
                f"[CFTC COT] WARN 0 rows kept (fallback={used_fallback}, skipped_code={skipped_code}, skipped_null={skipped_null})",
                flush=True,
            )
            return pd.DataFrame(columns=["avail_date"])
        df = (
            pd.DataFrame(all_rows)
            .sort_values("avail_date")
            .drop_duplicates("cot_obs_date", keep="last")
            .reset_index(drop=True)
        )
        print(
            f"[CFTC COT] COMEX Gold 088691: {len(df)} weekly releases "
            f"(mm_std={df['cot_mm_net_pct_oi'].std():.4f}, pm_std={df['cot_pm_net_pct_oi'].std():.4f}, "
            f"fallback={used_fallback}, skipped_code={skipped_code}, skipped_null={skipped_null})",
            flush=True,
        )
        return df
    except Exception as exc:
        print(f"[CFTC COT] failed: {exc}", flush=True)
        return pd.DataFrame(columns=["avail_date"])


def fetch_gdelt_recent_gold_tone(
    query: str = "gold (inflation OR war OR fed OR recession)",
    timespan_tone: str = "3m",
    timespan_vol: str = "1y",
) -> pd.DataFrame:
    """Fetch recent global news volume from GDELT DOC 2.0 (live monitoring only).

    Uses explicit OR logic, <=3m cap for tonechart, and >=5s rate-limit pacing.
    """
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    try:
        r_vol = requests.get(
            url,
            params={"query": query, "mode": "timelinevolraw", "timespan": timespan_vol, "format": "json"},
            timeout=30,
        )
        r_vol.raise_for_status()
        tl = r_vol.json().get("timeline", []) if r_vol.text.strip().startswith("{") else []
        v_rows = []
        if tl and "data" in tl[0]:
            for pt in tl[0]["data"]:
                dt_raw = pt.get("date", "")
                if len(dt_raw) >= 8:
                    d = pd.Timestamp(f"{dt_raw[:4]}-{dt_raw[4:6]}-{dt_raw[6:8]}")
                    v_rows.append({"obs_date": d, "gdelt_news_vol": float(pt.get("value", 0.0))})
        time.sleep(5.5)  # Respect GDELT 1 req / 5s limit
        r_tone = requests.get(
            url,
            params={"query": query, "mode": "tonechart", "timespan": timespan_tone, "format": "json"},
            timeout=30,
        )
        n_bins = len(r_tone.json().get("tonechart", [])) if (r_tone.ok and r_tone.text.strip().startswith("{")) else 0
        df = pd.DataFrame(v_rows)
        if not df.empty:
            df = df.groupby("obs_date", as_index=False)["gdelt_news_vol"].mean()
            df["avail_date"] = df["obs_date"] + pd.Timedelta(days=1)
        print(f"[GDELT] tone_bins={n_bins}, daily_vol_rows={len(df)}", flush=True)
        return df.sort_values("avail_date").reset_index(drop=True) if not df.empty else pd.DataFrame(columns=["avail_date"])
    except Exception as exc:
        print(f"[GDELT] unavailable ({exc}); leaving null (never fabricated).", flush=True)
        return pd.DataFrame(columns=["avail_date"])


def fetch_yfinance_cross_assets(
    start_date: str = "2000-08-01",
    end_date: str = "2026-12-30",
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Fetch Gold baseline OHLCV + cross-assets (each cross-asset lagged +1 trading day)."""
    import yfinance as yf

    gold_df: pd.DataFrame | None = None
    cross_dfs: dict[str, pd.DataFrame] = {}

    for ticker, (alias, auto_adj) in YF_TICKERS.items():
        try:
            hist = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                interval="1d",
                auto_adjust=auto_adj,
                progress=False,
            )
            if hist is None or hist.empty:
                continue
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)
            hist = hist.reset_index()
            dt_col = "Date" if "Date" in hist.columns else hist.columns[0]
            ts = pd.to_datetime(hist[dt_col])
            if ts.dt.tz is not None:
                ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
            obs_date = ts.dt.normalize()

            if alias == "gold":
                gold_df = pd.DataFrame(
                    {
                        "date": obs_date,
                        "open": hist["Open"].astype(float).values,
                        "high": hist["High"].astype(float).values,
                        "low": hist["Low"].astype(float).values,
                        "close": hist["Close"].astype(float).values,
                        "volume": hist["Volume"].fillna(0.0).astype(float).values,
                    }
                ).dropna(subset=["close"]).sort_values("date").drop_duplicates("date", keep="last")
            else:
                cdf = pd.DataFrame(
                    {
                        "obs_date": obs_date,
                        f"{alias}_close": hist["Close"].astype(float).values,
                    }
                ).dropna().sort_values("obs_date")
                # Lag +1 business day so post-13:30-ET closes never leak into day-t GC=F settlement
                cdf["avail_date"] = cdf["obs_date"] + pd.tseries.offsets.BDay(1)
                cdf = cdf.drop_duplicates("avail_date", keep="last").reset_index(drop=True)
                cross_dfs[alias] = cdf
            print(f"[yfinance] {ticker} -> {alias} (auto_adjust={auto_adj}): {len(hist)} rows", flush=True)
        except Exception as exc:
            print(f"[yfinance] {ticker} failed: {exc}", flush=True)

    if gold_df is None or gold_df.empty:
        raise RuntimeError("Failed to fetch gold baseline history from yfinance.")
    return gold_df.reset_index(drop=True), cross_dfs


def _asof_join_with_masks(
    base: pd.DataFrame,
    right: pd.DataFrame,
    value_cols: list[str],
    prefix: str,
    max_age_days: int,
) -> pd.DataFrame:
    """Strictly causal backward asof join emitting availability & staleness masks."""
    if right.empty or "avail_date" not in right.columns:
        for c in value_cols:
            base[c] = np.nan
        base[f"is_avail_{prefix}"] = 0
        base[f"age_days_{prefix}"] = np.nan
        return base

    r_sub = right[["avail_date"] + value_cols].rename(columns={"avail_date": f"_avail_{prefix}"}).sort_values(f"_avail_{prefix}")
    merged = pd.merge_asof(
        base.sort_values("date"),
        r_sub,
        left_on="date",
        right_on=f"_avail_{prefix}",
        direction="backward",
        tolerance=pd.Timedelta(days=max_age_days),
    )
    age = (merged["date"] - merged[f"_avail_{prefix}"]).dt.total_seconds() / 86400.0
    merged[f"age_days_{prefix}"] = age
    merged[f"is_avail_{prefix}"] = merged[f"_avail_{prefix}"].notna().astype("int8")
    return merged.drop(columns=[f"_avail_{prefix}"])


def _safe_log_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    valid = (num > 0) & (den > 0) & np.isfinite(num) & np.isfinite(den)
    return pd.Series(np.where(valid, np.log(num.where(valid) / den.where(valid)), np.nan), index=num.index)


def build_causal_daily_gold_macro_dataset(
    fred_api_key: str | None = None,
    start_date: str = "2000-08-01",
    end_date: str = "2026-12-30",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build leakage-audited 2000-2026 causal daily dataset with availability masks."""
    px, cross_dfs = fetch_yfinance_cross_assets(start_date=start_date, end_date=end_date)

    # Cross-assets (each already lagged +1 bday relative to GC=F 13:30 ET!)
    for alias, cdf in cross_dfs.items():
        px = _asof_join_with_masks(px, cdf, [f"{alias}_close"], prefix=f"ca_{alias}", max_age_days=10)

    # FRED series (per-series conservative lags!)
    if fred_api_key:
        fred_map = fetch_fred_series_pit(fred_api_key, start_date="2000-01-01", end_date=end_date)
        for col_name, fdf in fred_map.items():
            max_age = 45 if col_name == "fred_fedfunds" else 14
            px = _asof_join_with_masks(px, fdf, [col_name], prefix=col_name, max_age_days=max_age)

    # CFTC COT (088691, paginated, +7d conservative lag!)
    cot_df = fetch_cftc_gold_cot(start_date="2000-01-01")
    if not cot_df.empty:
        px = _asof_join_with_masks(
            px,
            cot_df,
            ["cot_mm_net_pct_oi", "cot_pm_net_pct_oi", "cot_open_interest"],
            prefix="cot",
            max_age_days=21,
        )

    # GDELT (recent monitoring only)
    gdelt_df = fetch_gdelt_recent_gold_tone()
    if not gdelt_df.empty:
        px = _asof_join_with_masks(px, gdelt_df, ["gdelt_news_vol"], prefix="gdelt", max_age_days=7)

    # Strictly causal technical features on GC=F daily
    close = px["close"].astype(float)
    ret_1d = _safe_log_ratio(close, close.shift(1))
    px["ret_1d"] = ret_1d
    px["ret_5d"] = ret_1d.rolling(5).sum()
    px["ret_20d"] = ret_1d.rolling(20).sum()
    px["ret_60d"] = ret_1d.rolling(60).sum()

    gain = ret_1d.clip(lower=0.0)
    loss = (-ret_1d).clip(lower=0.0)
    avg_g = gain.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    avg_l = loss.ewm(alpha=1.0 / 14.0, adjust=False).mean().clip(lower=1e-12)
    px["rsi_14"] = 100.0 - (100.0 / (1.0 + avg_g / avg_l))

    prev_c = close.shift(1)
    tr = pd.concat(
        [px["high"] - px["low"], (px["high"] - prev_c).abs(), (px["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    px["atr_14_bps"] = (tr.ewm(alpha=1.0 / 14.0, adjust=False).mean() / close) * 1e4

    tp = (px["high"] + px["low"] + px["close"]) / 3.0
    vol = px["volume"].clip(lower=1.0)
    vwap_20 = (tp * vol).rolling(20).sum() / vol.rolling(20).sum()
    px["dist_vwap20_bps"] = ((close - vwap_20) / vwap_20) * 1e4

    px["rvol_10d_bps"] = ret_1d.rolling(10).std() * 1e4
    px["rvol_30d_bps"] = ret_1d.rolling(30).std() * 1e4
    px["vol_ratio_10_30"] = px["rvol_10d_bps"] / px["rvol_30d_bps"].clip(lower=1e-6)
    px["vol_z_20"] = (px["volume"] - px["volume"].rolling(20).mean()) / px["volume"].rolling(20).std().clip(lower=1.0)

    # Lagged cross-asset & macro derived features (safe log ratios!)
    if "silver_close" in px.columns:
        px["gold_silver_ratio"] = close / px["silver_close"].where(px["silver_close"] > 0)
        gsr = px["gold_silver_ratio"]
        px["gsr_z_60"] = (gsr - gsr.rolling(60).mean()) / gsr.rolling(60).std().clip(lower=1e-4)
        px["silver_ret_5d"] = _safe_log_ratio(px["silver_close"], px["silver_close"].shift(5))
    if "dxy_close" in px.columns:
        px["dxy_ret_5d"] = _safe_log_ratio(px["dxy_close"], px["dxy_close"].shift(5))
        px["dxy_ret_20d"] = _safe_log_ratio(px["dxy_close"], px["dxy_close"].shift(20))
    if "us10y_close" in px.columns:
        px["us10y_chg_5d"] = px["us10y_close"] - px["us10y_close"].shift(5)
    if "vix_close" in px.columns:
        px["vix_z_60"] = (px["vix_close"] - px["vix_close"].rolling(60).mean()) / px["vix_close"].rolling(60).std().clip(lower=1e-3)
    if "gvz_close" in px.columns and "vix_close" in px.columns:
        px["gvz_vix_ratio"] = px["gvz_close"] / px["vix_close"].where(px["vix_close"] > 0)
    if "crude_close" in px.columns:
        # Safe around April 2020 negative CL=F (-$37.63)
        px["crude_ret_20d"] = _safe_log_ratio(px["crude_close"], px["crude_close"].shift(20))
    if "fred_real_yield_10y" in px.columns:
        px["real_yield_chg_20d"] = px["fred_real_yield_10y"] - px["fred_real_yield_10y"].shift(20)
    if "fred_breakeven_10y" in px.columns:
        px["breakeven_chg_20d"] = px["fred_breakeven_10y"] - px["fred_breakeven_10y"].shift(20)
    if "cot_mm_net_pct_oi" in px.columns:
        cmm = px["cot_mm_net_pct_oi"]
        px["cot_mm_net_z_252d"] = (cmm - cmm.rolling(252, min_periods=60).mean()) / cmm.rolling(252, min_periods=60).std().clip(lower=1e-4)
        px["cot_oi_chg_20d"] = _safe_log_ratio(px["cot_open_interest"], px["cot_open_interest"].shift(20))

    # Forward targets (preserving NaN at tail — never coerce NaN to 0.0!)
    for h in (1, 5, 20):
        fwd = _safe_log_ratio(close.shift(-h), close)
        px[f"target_fwd_ret_{h}d"] = fwd
        px[f"target_fwd_up_{h}d"] = pd.Series(
            np.where(fwd.notna(), (fwd > 0.0).astype(float), np.nan), index=px.index
        )
    px["year"] = px["date"].dt.year

    meta = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "version": "v2_pit_remediated",
        "start_date": str(px["date"].min().date()),
        "end_date": str(px["date"].max().date()),
        "rows": int(len(px)),
        "columns": list(px.columns),
        "years": sorted(int(y) for y in px["year"].unique()),
        "fred_enabled": bool(fred_api_key),
        "cot_rows": int(px["cot_mm_net_pct_oi"].notna().sum()) if "cot_mm_net_pct_oi" in px.columns else 0,
        "gvz_rows": int(px["fred_gvz"].notna().sum()) if "fred_gvz" in px.columns else 0,
        "gdelt_rows": int(px["gdelt_news_vol"].notna().sum()) if "gdelt_news_vol" in px.columns else 0,
        "lag_policy": "cross_assets=+1bday, H.15=+2bday, H.10_weekly=+7d, FEDFUNDS=next_month+3bday, COT_088691=+7d",
        "fred_tos_note": "Research-only; plan direct public-domain migration (Treasury/Fed/BLS/BEA) for commercial ML.",
    }
    return px, meta


def save_macro_dataset_to_gcs(
    df: pd.DataFrame,
    meta: dict[str, Any],
    gcs_store: Any,
    version: str = "v2",
) -> tuple[str, str]:
    """Persist versioned macro+gold Parquet + metadata manifest directly to GCS."""
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, compression="zstd")
    pq_uri = gcs_store.dataset_macro_uri(f"gold_macro_2001_2026_{version}.parquet")
    meta_uri = gcs_store.dataset_macro_uri(f"gold_macro_2001_2026_{version}_meta.json")
    gcs_store.write_bytes(pq_uri, buf.getvalue(), content_type="application/octet-stream")
    gcs_store.write_json(meta_uri, meta)
    return pq_uri, json.dumps(meta)
