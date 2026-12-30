"""Strictly causal market regime labeling and context vector construction."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

_ET = ZoneInfo("America/New_York")


def classify_globex_session(ts_utc: datetime) -> str:
    """Assign CME Globex Gold trading session from timestamp in America/New_York."""
    et = ts_utc.astimezone(_ET)
    hour = et.hour
    if hour >= 18 or hour < 3:
        return "asia"
    if 3 <= hour < 8:
        return "london"
    if 8 <= hour < 13:
        return "ny_comex"
    return "ny_late"


def classify_regime(
    ts_utc: datetime,
    features: dict[str, float],
    vol_low_thresh: float = 0.85,
    vol_high_thresh: float = 1.25,
    trend_thresh_bps: float = 15.0,
) -> str:
    """Classify the current market regime using ONLY causal bar-t features."""
    session = classify_globex_session(ts_utc)
    rvol_15 = float(features.get("rvol_15m_bps", 0.0))
    rvol_60 = max(float(features.get("rvol_60m_bps", 1.0)), 1e-6)
    vol_ratio = rvol_15 / rvol_60

    if vol_ratio < vol_low_thresh:
        vol_bucket = "low_vol"
    elif vol_ratio > vol_high_thresh:
        vol_bucket = "high_vol"
    else:
        vol_bucket = "normal_vol"

    ret_60_bps = float(features.get("ret_60m", 0.0)) * 1e4
    if ret_60_bps > trend_thresh_bps:
        trend_bucket = "uptrend"
    elif ret_60_bps < -trend_thresh_bps:
        trend_bucket = "downtrend"
    else:
        trend_bucket = "range"

    return f"{session}|{vol_bucket}|{trend_bucket}"


def build_context_vector(
    ts_utc: datetime,
    features: dict[str, float],
) -> np.ndarray:
    """Construct a fixed-length bounded causal context vector for the bandit.

    Dimensions (d = 10):
      [0] intercept = 1.0
      [1..4] session one-hot (asia, london, ny_comex, ny_late)
      [5] clipped vol ratio (rvol_15m / rvol_60m - 1)
      [6] clipped 60m return in 20bp units
      [7] clipped VWAP distance in 20bp units
      [8] scaled RSI-14 centered at 0 ((rsi - 50) / 25)
      [9] clipped volume z-score / 3
    """
    session = classify_globex_session(ts_utc)
    s_asia = 1.0 if session == "asia" else 0.0
    s_lon = 1.0 if session == "london" else 0.0
    s_ny = 1.0 if session == "ny_comex" else 0.0
    s_late = 1.0 if session == "ny_late" else 0.0

    rvol_15 = float(features.get("rvol_15m_bps", 0.0))
    rvol_60 = max(float(features.get("rvol_60m_bps", 1.0)), 1e-6)
    vol_ratio_c = float(np.clip((rvol_15 / rvol_60) - 1.0, -2.0, 2.0))

    ret_60_c = float(np.clip((float(features.get("ret_60m", 0.0)) * 1e4) / 20.0, -3.0, 3.0))
    vwap_c = float(np.clip(float(features.get("dist_vwap_bps", 0.0)) / 20.0, -3.0, 3.0))
    rsi_c = float(np.clip((float(features.get("rsi_14", 50.0)) - 50.0) / 25.0, -2.0, 2.0))
    vz_c = float(np.clip(float(features.get("vol_z_60", 0.0)) / 3.0, -3.0, 3.0))

    return np.array(
        [1.0, s_asia, s_lon, s_ny, s_late, vol_ratio_c, ret_60_c, vwap_c, rsi_c, vz_c],
        dtype=float,
    )


CONTEXT_DIM = 10
