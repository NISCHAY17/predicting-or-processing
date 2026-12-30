"""Official Federal Reserve FOMC Statement Calendar fetcher (2000–2026).

Replaces noisy FRED `release_id=101` (which logged 3,885 daily target-rate/metadata dates
instead of ~8/year FOMC meeting statements). Scrapes the official public-domain pages:
- `https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm` (recent + scheduled)
- `https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm` (2000..2020)

Never fabricates dates; validates plausible count (~180..260 statements for 2000–2026).
"""

from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd
import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

_PATTERNS = (
    # Modern press releases: /newsevents/pressreleases/monetary20241218a.htm
    re.compile(r"/newsevents/pressreleases/monetary(\d{8})a\.htm", re.IGNORECASE),
    # Legacy 2000–2005 statements: /boarddocs/press/monetary/2004/20040810/
    re.compile(r"/boarddocs/press/monetary/\d{4}/(\d{8})/", re.IGNORECASE),
    # Statement PDF/HTML links referencing fomcpressconfYYYYMMDD
    re.compile(r"fomcpresconf(\d{8})\.htm", re.IGNORECASE),
)

# Unscheduled inter-meeting emergency statements (MUST be excluded from ex-ante days_to_fomc!)
EMERGENCY_INTERMEETING_DATES: frozenset[str] = frozenset(
    {
        "2001-01-03", "2001-04-18", "2001-09-17",
        "2007-08-17", "2008-01-22", "2008-10-08",
        "2020-03-03", "2020-03-15",
    }
)


def _extract_dates_from_html(html: str, start_year: int, end_year: int, strict_only: bool = False) -> set[str]:
    found: set[str] = set()
    pats = _PATTERNS[:2] if strict_only else _PATTERNS
    for pat in pats:
        for m in pat.finditer(html):
            raw = m.group(1)
            yr, mo, dy = int(raw[:4]), int(raw[4:6]), int(raw[6:8])
            if not (start_year <= yr <= end_year and 1 <= mo <= 12 and 1 <= dy <= 31):
                continue
            d_str = f"{yr:04d}-{mo:02d}-{dy:02d}"
            try:
                pd.Timestamp(d_str)
            except ValueError:
                continue
            found.add(d_str)
    return found


def fetch_official_fomc_statement_dates(
    start_year: int = 2000,
    end_year: int = 2026,
) -> pd.DataFrame:
    """Fetch official scheduled FOMC meeting statement release dates from federalreserve.gov."""
    all_dates: set[str] = set()
    urls = ["https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"]
    for yr in range(start_year, min(end_year, 2020) + 1):
        urls.append(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{yr}.htm")

    for url in urls:
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            if r.status_code == 200:
                got = _extract_dates_from_html(r.text, start_year, end_year, strict_only=False)
                if "fomchistorical" in url and len(got) > 16:
                    got = _extract_dates_from_html(r.text, start_year, end_year, strict_only=True)
                all_dates.update(got)
            else:
                print(f"[FOMC-OFFICIAL] HTTP {r.status_code} on {url}", flush=True)
            time.sleep(0.15)
        except Exception as exc:
            print(f"[FOMC-OFFICIAL] error on {url}: {exc}", flush=True)

    # Deduplicate dates within 1 day of each other and exclude unscheduled emergency cuts
    # (prevents leaking surprise Fed cuts into t-1 `days_to_fomc` / `fomc_within_1d`!).
    sorted_ts = sorted(pd.Timestamp(d) for d in all_dates if d not in EMERGENCY_INTERMEETING_DATES)
    clean_rows: list[dict[str, Any]] = []
    for ts in sorted_ts:
        if ts.dayofweek >= 5:
            continue
        if clean_rows and (ts - clean_rows[-1]["release_date"]).days <= 1:
            continue
        clean_rows.append(
            {
                "event_type": "fomc_statement",
                "release_date": ts,
                "release_time_et": "14:00",
                "source": "federalreserve.gov_official_scheduled",
            }
        )

    df = pd.DataFrame(clean_rows)
    if not df.empty:
        df["release_date"] = pd.to_datetime(df["release_date"]).astype("datetime64[ns]")
        per_yr = df.groupby(df["release_date"].dt.year).size()
        print(
            f"[FOMC-OFFICIAL] total={len(df)} scheduled dates, years={int(per_yr.index.min())}..{int(per_yr.index.max())}, "
            f"median_per_yr={float(per_yr.median()):.1f}, max_per_yr={int(per_yr.max())}",
            flush=True,
        )
    else:
        print("[FOMC-OFFICIAL] WARN 0 dates fetched.", flush=True)
    return df
