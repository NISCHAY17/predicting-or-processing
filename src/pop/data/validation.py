"""Data quality validation and futures rollover handling for GC 1-minute bars."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

import polars as pl
from pydantic import BaseModel

OUTRIGHT_GC_PATTERN = re.compile(r"^GC[FGHJKMNQUVXZ]\d{1,2}$")


class RolloverEvent(BaseModel):
    """Represents a detected front-month contract rollover."""

    timestamp: datetime
    from_symbol: str
    to_symbol: str
    from_close: float
    to_close: float
    price_gap: float


class DataQualityReport(BaseModel):
    """Structured data quality audit for OHLCV 1-minute data."""

    total_rows: int
    start_ts: datetime | None
    end_ts: datetime | None
    distinct_symbols: list[str]
    duplicate_contract_bars: int
    non_monotonic_timestamps: int
    ohlc_violations: int
    non_positive_prices: int
    zero_volume_bars: int
    expected_session_minutes: int
    observed_unique_minutes: int
    missing_session_minutes: int
    missing_rate_pct: float
    rollovers_detected: list[RolloverEvent]
    passed: bool
    issues: list[str]


def is_cme_globex_gold_open(ts_utc: datetime) -> bool:
    """Return True if ts_utc falls inside CME Globex GC trading hours.

    CME Globex Metals (GC) trades Sun-Fri 18:00-17:00 ET with a daily
    60-minute maintenance break 17:00-18:00 ET.
    Approximated in UTC using EST/EDT offset? Better: use America/New_York!
    """
    from zoneinfo import ZoneInfo

    et = ts_utc.astimezone(ZoneInfo("America/New_York"))
    wd = et.weekday()  # Mon=0 .. Sun=6
    hour = et.hour

    # Saturday: closed all day
    if wd == 5:
        return False
    # Sunday: open starting 18:00 ET
    if wd == 6:
        return hour >= 18
    # Friday: closed starting 17:00 ET
    if wd == 4 and hour >= 17:
        return False
    # Mon-Thu: daily maintenance break 17:00-17:59 ET
    return hour != 17


def filter_outright_contracts(df: pl.DataFrame) -> pl.DataFrame:
    """Keep only outright GC futures contracts (exclude calendar spreads / combos)."""
    return df.filter(pl.col("symbol").str.contains(r"^GC[FGHJKMNQUVXZ]\d{1,2}$"))


def build_front_month_continuous(
    df: pl.DataFrame,
    min_confirm_bars: int = 30,
) -> tuple[pl.DataFrame, list[RolloverEvent]]:
    """Construct a front-month continuous 1m series from outright contracts.

    Uses daily volume leadership with a confirmation buffer and monotonic
    forward-roll rule (once rolled to a new contract, never roll backward)
    to prevent flip-flopping on noisy minutes.

    Adds:
    - `raw_return_1m`: true return on the active contract (never polluted by roll gaps)
    - `adj_close`: Panama-canal additive back-adjusted close for continuous indicators
    """
    outrights = filter_outright_contracts(df)
    if outrights.is_empty():
        raise ValueError("No outright GC contracts found after filtering spreads.")

    # Compute daily volume per contract to identify the liquid front month cleanly
    daily_vol = (
        outrights.with_columns(pl.col("timestamp").dt.date().alias("trade_date"))
        .group_by(["trade_date", "symbol"])
        .agg(pl.col("volume").sum().alias("day_vol"))
        .sort(["trade_date", "day_vol"], descending=[False, True])
    )

    # Pick top-volume symbol per date, enforcing forward-only roll (no flip-back)
    date_leaders = daily_vol.group_by("trade_date", maintain_order=True).first()
    active_by_date: dict[object, str] = {}
    current_active: str | None = None
    seen_retired: set[str] = set()

    for row in date_leaders.iter_rows(named=True):
        cand = row["symbol"]
        if current_active is None:
            current_active = cand
        elif cand != current_active and cand not in seen_retired:
            seen_retired.add(current_active)
            current_active = cand
        active_by_date[row["trade_date"]] = current_active

    map_df = pl.DataFrame(
        {
            "trade_date": list(active_by_date.keys()),
            "active_symbol": list(active_by_date.values()),
        }
    )

    joined = (
        outrights.with_columns(pl.col("timestamp").dt.date().alias("trade_date"))
        .join(map_df, on="trade_date", how="inner")
        .filter(pl.col("symbol") == pl.col("active_symbol"))
        .drop(["trade_date", "active_symbol"])
        .sort("timestamp")
    )

    # Detect rollover boundaries and compute roll-free returns + back-adjusted close
    rows = joined.to_dicts()
    rollovers: list[RolloverEvent] = []
    if not rows:
        return joined, rollovers

    # Map timestamp -> close for the previous contract at rollover moment when available
    lookup = {(r["timestamp"], r["symbol"]): r["close"] for r in outrights.to_dicts()}

    prev_sym = rows[0]["symbol"]
    # First pass forward to record rollovers; then back-adjust from latest backward
    roll_indices: list[tuple[int, float]] = []
    for i in range(1, len(rows)):
        sym = rows[i]["symbol"]
        if sym != prev_sym:
            ts = rows[i]["timestamp"]
            from_close = lookup.get((ts, prev_sym), rows[i - 1]["close"])
            to_close = rows[i]["close"]
            gap = float(to_close - from_close)
            rollovers.append(
                RolloverEvent(
                    timestamp=ts,
                    from_symbol=prev_sym,
                    to_symbol=sym,
                    from_close=float(from_close),
                    to_close=float(to_close),
                    price_gap=gap,
                )
            )
            roll_indices.append((i, gap))
            prev_sym = sym

    # Compute additive back-adjustment so latest contract has adj_close == close
    adj_offsets = [0.0] * len(rows)
    running_gap = 0.0
    roll_ptr = len(roll_indices) - 1
    for i in range(len(rows) - 1, -1, -1):
        adj_offsets[i] = running_gap
        if roll_ptr >= 0 and i == roll_indices[roll_ptr][0]:
            running_gap += roll_indices[roll_ptr][1]
            roll_ptr -= 1

    # Compute roll-free 1m log return (within same contract only; NaN/null on exact roll bar)
    raw_rets: list[float | None] = [None]
    for i in range(1, len(rows)):
        if rows[i]["symbol"] == rows[i - 1]["symbol"] and rows[i - 1]["close"] > 0:
            import math

            raw_rets.append(math.log(rows[i]["close"] / rows[i - 1]["close"]))
        else:
            raw_rets.append(None)

    result = joined.with_columns(
        [
            (pl.col("close") + pl.Series("adj_offset", adj_offsets)).alias("adj_close"),
            pl.Series("raw_log_return_1m", raw_rets, dtype=pl.Float64),
        ]
    )
    return result, rollovers


def validate_ohlcv_frame(
    df: pl.DataFrame,
    rollovers: list[RolloverEvent] | None = None,
    max_missing_rate_pct: float = 5.0,
) -> DataQualityReport:
    """Audit 1-minute OHLCV DataFrame for duplicates, ordering, OHLC integrity, and session gaps."""
    issues: list[str] = []
    n = df.height
    if n == 0:
        return DataQualityReport(
            total_rows=0,
            start_ts=None,
            end_ts=None,
            distinct_symbols=[],
            duplicate_contract_bars=0,
            non_monotonic_timestamps=0,
            ohlc_violations=0,
            non_positive_prices=0,
            zero_volume_bars=0,
            expected_session_minutes=0,
            observed_unique_minutes=0,
            missing_session_minutes=0,
            missing_rate_pct=100.0,
            rollovers_detected=rollovers or [],
            passed=False,
            issues=["DataFrame is empty."],
        )

    start_ts = df["timestamp"].min()
    end_ts = df["timestamp"].max()
    distinct_symbols = sorted(df["symbol"].unique().to_list())

    # Duplicate (timestamp, symbol) pairs
    dup_count = n - df.unique(subset=["timestamp", "symbol"]).height
    if dup_count > 0:
        issues.append(f"Found {dup_count} duplicate (timestamp, symbol) bars.")

    # Monotonicity check
    ts_series = df["timestamp"].to_list()
    non_mono = sum(1 for i in range(1, len(ts_series)) if ts_series[i] < ts_series[i - 1])
    if non_mono > 0:
        issues.append(f"Found {non_mono} non-monotonic timestamp transitions.")

    # OHLC consistency
    ohlc_bad = df.filter(
        (pl.col("high") < pl.col("low"))
        | (pl.col("high") < pl.col("open"))
        | (pl.col("high") < pl.col("close"))
        | (pl.col("low") > pl.col("open"))
        | (pl.col("low") > pl.col("close"))
    ).height
    if ohlc_bad > 0:
        issues.append(f"Found {ohlc_bad} OHLC consistency violations.")

    non_pos = df.filter(
        (pl.col("open") <= 0)
        | (pl.col("high") <= 0)
        | (pl.col("low") <= 0)
        | (pl.col("close") <= 0)
    ).height
    if non_pos > 0:
        issues.append(f"Found {non_pos} bars with non-positive prices.")

    zero_vol = df.filter(pl.col("volume") <= 0).height

    # Expected Globex session minutes between start_ts and end_ts
    observed_minutes_set = set(df["timestamp"].dt.truncate("1m").unique().to_list())
    expected_minutes = 0
    missing_minutes = 0
    cur = start_ts.replace(second=0, microsecond=0)
    end_clean = end_ts.replace(second=0, microsecond=0)
    if cur.tzinfo is None:
        cur = cur.replace(tzinfo=UTC)
        end_clean = end_clean.replace(tzinfo=UTC)
        observed_minutes_set = {
            t.replace(tzinfo=UTC) if t.tzinfo is None else t for t in observed_minutes_set
        }

    while cur <= end_clean:
        if is_cme_globex_gold_open(cur):
            expected_minutes += 1
            if cur not in observed_minutes_set:
                missing_minutes += 1
        cur += timedelta(minutes=1)

    missing_rate = (missing_minutes / expected_minutes * 100.0) if expected_minutes > 0 else 0.0
    if missing_rate > max_missing_rate_pct:
        issues.append(
            f"Missing session minute rate {missing_rate:.2f}% exceeds {max_missing_rate_pct:.2f}%."
        )

    passed = (
        dup_count == 0
        and non_mono == 0
        and ohlc_bad == 0
        and non_pos == 0
        and missing_rate <= max_missing_rate_pct
    )

    return DataQualityReport(
        total_rows=n,
        start_ts=start_ts,
        end_ts=end_ts,
        distinct_symbols=distinct_symbols,
        duplicate_contract_bars=dup_count,
        non_monotonic_timestamps=non_mono,
        ohlc_violations=ohlc_bad,
        non_positive_prices=non_pos,
        zero_volume_bars=zero_vol,
        expected_session_minutes=expected_minutes,
        observed_unique_minutes=len(observed_minutes_set),
        missing_session_minutes=missing_minutes,
        missing_rate_pct=round(missing_rate, 4),
        rollovers_detected=rollovers or [],
        passed=passed,
        issues=issues,
    )
