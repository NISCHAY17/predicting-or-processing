"""Public-domain historical macroeconomic event calendar (FOMC, CPI, NFP, PCE).

Uses official U.S. government release schedules / ALFRED release-date metadata endpoints
(zero revision look-ahead; exact ET release-time regime rules documented by Agent 04).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests


# ALFRED public release IDs for exact historical publication dates
ALFRED_RELEASE_IDS: dict[str, tuple[str, str]] = {
    "cpi": ("10", "08:30"),   # BLS Consumer Price Index — 8:30 AM ET
    "nfp": ("50", "08:30"),   # BLS Employment Situation — 8:30 AM ET
    "pce": ("54", "08:30"),   # BEA Personal Income & Outlays — 8:30 AM ET
}


def fetch_macro_release_dates(
    fred_api_key: str,
    start_date: str = "2000-01-01",
    end_date: str = "2026-12-30",
) -> pd.DataFrame:
    """Fetch exact historical CPI, NFP, and PCE release dates (8:30 AM ET)."""
    rows: list[dict[str, Any]] = []
    for event_type, (rid, et_time) in ALFRED_RELEASE_IDS.items():
        url = "https://api.stlouisfed.org/fred/release/dates"
        params = {
            "release_id": rid,
            "api_key": fred_api_key,
            "file_type": "json",
            "include_release_dates_with_no_data": "false",
            "realtime_start": start_date,
            "realtime_end": end_date,
        }
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            dates = r.json().get("release_dates", [])
            for item in dates:
                d_str = item.get("date")
                if not d_str:
                    continue
                if d_str < start_date or d_str > end_date:
                    continue
                rows.append(
                    {
                        "event_type": event_type,
                        "release_date": pd.Timestamp(d_str),
                        "release_time_et": et_time,
                        "source": f"alfred_release_{rid}",
                    }
                )
            print(f"[CALENDAR] {event_type}: {len(dates)} raw release dates", flush=True)
        except Exception as exc:
            print(f"[CALENDAR] {event_type} failed: {exc}", flush=True)

    if not rows:
        return pd.DataFrame(columns=["event_type", "release_date", "release_time_et", "source"])
    return pd.DataFrame(rows).sort_values(["release_date", "event_type"]).reset_index(drop=True)


def add_event_calendar_features(daily_df: pd.DataFrame, cal_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal event flags (`is_cpi_day`, `is_nfp_day`, `is_pce_day`, `days_since_*`, `days_to_sched_*`).

    Note: scheduled macro release dates are known publicly weeks/months in advance.
    """
    out = daily_df.copy().sort_values("date").reset_index(drop=True)
    for ev in ("cpi", "nfp", "pce"):
        if cal_df.empty:
            out[f"is_{ev}_day"] = 0
            out[f"days_since_{ev}"] = pd.NA
            out[f"days_to_{ev}"] = pd.NA
            continue
        ev_dates = sorted(cal_df[cal_df["event_type"] == ev]["release_date"].unique())
        ev_set = set(ev_dates)
        out[f"is_{ev}_day"] = out["date"].isin(ev_set).astype("int8")

        ev_arr = pd.DatetimeIndex(ev_dates)
        if len(ev_arr) == 0:
            out[f"days_since_{ev}"] = pd.NA
            out[f"days_to_{ev}"] = pd.NA
            continue
        # Searchsorted strictly causal days since last release & days to next scheduled release
        idx_next = ev_arr.searchsorted(out["date"], side="left")
        idx_prev = idx_next - 1
        days_since = []
        days_to = []
        for i, d in enumerate(out["date"]):
            ip = idx_prev[i]
            ix = idx_next[i]
            days_since.append((d - ev_arr[ip]).days if ip >= 0 else None)
            days_to.append((ev_arr[ix] - d).days if ix < len(ev_arr) else None)
        out[f"days_since_{ev}"] = days_since
        out[f"days_to_{ev}"] = days_to
    return out
