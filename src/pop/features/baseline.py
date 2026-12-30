"""Strictly causal baseline feature engineering for 1-minute GC futures."""

from __future__ import annotations

import polars as pl

BASELINE_FEATURE_COLUMNS: list[str] = [
    "ret_1m",
    "ret_5m",
    "ret_15m",
    "ret_60m",
    "dist_vwap_bps",
    "rsi_14",
    "atr_14_bps",
    "vol_log1p",
    "vol_z_60",
    "rvol_15m_bps",
    "rvol_60m_bps",
]


def add_globex_session_id(df: pl.DataFrame) -> pl.DataFrame:
    """Assign CME Globex trade-session date (18:00 ET rollover -> next day)."""
    return df.with_columns(
        (
            pl.col("timestamp")
            .dt.convert_time_zone("America/New_York")
            + pl.duration(hours=6)
        )
        .dt.date()
        .alias("globex_session")
    )


def compute_baseline_features(
    df: pl.DataFrame,
    horizon_bars: int = 5,
) -> pl.DataFrame:
    """Compute causal baseline features and forward targets on continuous 1m bars.

    All features at row t use only information available at or before bar t close.
    Forward targets at row t use strictly bars t+1 .. t+horizon_bars.
    """
    if df.is_empty():
        return df

    work = df.sort("timestamp")

    # Ensure raw_log_return_1m exists
    if "raw_log_return_1m" not in work.columns:
        work = work.with_columns(
            (pl.col("close") / pl.col("close").shift(1)).log().alias("raw_log_return_1m")
        )

    work = add_globex_session_id(work)

    # Same-contract previous close for True Range (avoids artificial roll spikes)
    work = work.with_columns(
        pl.when(pl.col("symbol") == pl.col("symbol").shift(1))
        .then(pl.col("close").shift(1))
        .otherwise(None)
        .alias("_prev_close_same_contract"),
        ((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0).alias("_typical_price"),
    )

    # Session VWAP (causal cumulative sum within each Globex session)
    work = work.with_columns(
        (pl.col("_typical_price") * pl.col("volume").cast(pl.Float64)).alias("_tpv"),
    ).with_columns(
        (
            pl.col("_tpv").cum_sum().over("globex_session")
            / pl.col("volume").cast(pl.Float64).cum_sum().over("globex_session").clip(lower_bound=1.0)
        ).alias("vwap_session")
    )

    # True Range and ATR(14)
    work = work.with_columns(
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("_prev_close_same_contract")).abs(),
            (pl.col("low") - pl.col("_prev_close_same_contract")).abs(),
        ).alias("_true_range")
    )

    # Causal gains/losses for RSI(14) using roll-free 1m log returns
    work = work.with_columns(
        pl.when(pl.col("raw_log_return_1m") > 0)
        .then(pl.col("raw_log_return_1m"))
        .otherwise(0.0)
        .alias("_gain"),
        pl.when(pl.col("raw_log_return_1m") < 0)
        .then(-pl.col("raw_log_return_1m"))
        .otherwise(0.0)
        .alias("_loss"),
    )

    # Rolling features (all strictly causal)
    work = work.with_columns(
        pl.col("raw_log_return_1m").alias("ret_1m"),
        pl.col("raw_log_return_1m").rolling_sum(window_size=5).alias("ret_5m"),
        pl.col("raw_log_return_1m").rolling_sum(window_size=15).alias("ret_15m"),
        pl.col("raw_log_return_1m").rolling_sum(window_size=60).alias("ret_60m"),
        (((pl.col("close") - pl.col("vwap_session")) / pl.col("vwap_session")) * 1e4).alias(
            "dist_vwap_bps"
        ),
        (
            100.0
            - (
                100.0
                / (
                    1.0
                    + (
                        pl.col("_gain").ewm_mean(alpha=1.0 / 14.0, adjust=False)
                        / pl.col("_loss")
                        .ewm_mean(alpha=1.0 / 14.0, adjust=False)
                        .clip(lower_bound=1e-12)
                    )
                )
            )
        ).alias("rsi_14"),
        (
            (pl.col("_true_range").ewm_mean(alpha=1.0 / 14.0, adjust=False) / pl.col("close"))
            * 1e4
        ).alias("atr_14_bps"),
        pl.col("volume").cast(pl.Float64).log1p().alias("vol_log1p"),
        (
            (
                pl.col("volume").cast(pl.Float64)
                - pl.col("volume").cast(pl.Float64).rolling_mean(window_size=60)
            )
            / pl.col("volume").cast(pl.Float64).rolling_std(window_size=60).clip(lower_bound=1e-6)
        ).alias("vol_z_60"),
        (pl.col("raw_log_return_1m").rolling_std(window_size=15) * 1e4).alias("rvol_15m_bps"),
        (pl.col("raw_log_return_1m").rolling_std(window_size=60) * 1e4).alias("rvol_60m_bps"),
    )

    # Forward target: sum of raw_log_return_1m over t+1 .. t+horizon_bars
    fwd_expr = pl.sum_horizontal(
        [pl.col("raw_log_return_1m").shift(-k) for k in range(1, horizon_bars + 1)]
    )
    target_ret_col = f"target_fwd_ret_{horizon_bars}m"
    target_up_col = f"target_fwd_up_{horizon_bars}m"

    work = work.with_columns(fwd_expr.alias(target_ret_col)).with_columns(
        pl.when(pl.col(target_ret_col).is_not_null())
        .then((pl.col(target_ret_col) > 0.0).cast(pl.Int8))
        .otherwise(None)
        .alias(target_up_col)
    )

    # Drop temporary helper columns
    drop_cols = [c for c in work.columns if c.startswith("_")]
    return work.drop(drop_cols)
