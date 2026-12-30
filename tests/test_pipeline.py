"""Unit tests for data validation, rollovers, causal features, splitting, and registry."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from pop.backtest.chronological import evaluate_predictions, split_chronological
from pop.config import BacktestConfig, SplitConfig
from pop.data.storage import load_parquet, save_parquet
from pop.data.validation import (
    build_front_month_continuous,
    filter_outright_contracts,
    validate_ohlcv_frame,
)
from pop.features.baseline import BASELINE_FEATURE_COLUMNS, compute_baseline_features
from pop.models.baseline import (
    ClimatologyBaseline,
    LogisticDirectionBaseline,
    RidgeReturnBaseline,
)
from pop.registry.experiment_registry import ExperimentRecord, ExperimentRegistry


def _make_synthetic_gc_data(n_bars: int = 600) -> pl.DataFrame:
    """Create synthetic 1-minute outright + spread GC bars with a clean contract roll across days."""
    rng = np.random.default_rng(42)
    # Start Monday 21:00 UTC so 400+ minutes naturally span two UTC calendar dates
    start = datetime(2025, 1, 6, 21, 0, tzinfo=UTC)
    rows = []
    p1 = 2650.0
    p2 = 2665.0  # $15 roll spread between GCG5 and GCJ5

    for i in range(n_bars):
        ts = start + timedelta(minutes=i)
        r = float(rng.normal(0.0, 0.0004))
        p1 *= np.exp(r)
        p2 *= np.exp(r)

        # Day 1 (2025-01-06): GCG5 has higher volume; Day 2 (2025-01-07): GCJ5 has higher volume
        is_day1 = ts.date() == start.date()
        vol1 = int(rng.integers(80, 200)) if is_day1 else int(rng.integers(5, 20))
        vol2 = int(rng.integers(5, 20)) if is_day1 else int(rng.integers(100, 250))

        for sym, px, vol in [("GCG5", p1, vol1), ("GCJ5", p2, vol2), ("GCG5-GCJ5", p2 - p1, 10)]:
            hi = px * 1.0005
            lo = px * 0.9995
            rows.append(
                {
                    "timestamp": ts,
                    "symbol": sym,
                    "open": round(px, 2),
                    "high": round(hi, 2),
                    "low": round(lo, 2),
                    "close": round(px, 2),
                    "volume": vol,
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))


def test_filter_outrights_and_rollover_continuity() -> None:
    raw = _make_synthetic_gc_data(400)
    outrights = filter_outright_contracts(raw)
    assert "GCG5-GCJ5" not in outrights["symbol"].unique().to_list()

    cont, rollovers = build_front_month_continuous(raw)
    assert cont.height == 400
    assert len(rollovers) == 1
    assert rollovers[0].from_symbol == "GCG5"
    assert rollovers[0].to_symbol == "GCJ5"
    # On the exact rollover bar, raw_log_return_1m must be null (no artificial $15 spike!)
    roll_ts = rollovers[0].timestamp
    roll_row = cont.filter(pl.col("timestamp") == roll_ts)
    assert roll_row["raw_log_return_1m"][0] is None


def test_data_quality_validator_passes_clean_data() -> None:
    raw = _make_synthetic_gc_data(300)
    cont, rollovers = build_front_month_continuous(raw)
    report = validate_ohlcv_frame(cont, rollovers=rollovers)
    assert report.passed is True
    assert report.duplicate_contract_bars == 0
    assert report.ohlc_violations == 0


def test_features_causal_and_no_future_leakage() -> None:
    raw = _make_synthetic_gc_data(300)
    cont, _ = build_front_month_continuous(raw)
    feat_full = compute_baseline_features(cont, horizon_bars=5)
    # Perturb the last 20 rows' close prices and recompute; earlier features at row 150 must not change!
    cont_mod = cont.with_columns(
        pl.when(pl.int_range(0, pl.len()) >= 250)
        .then(pl.col("close") * 1.10)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    feat_mod = compute_baseline_features(cont_mod, horizon_bars=5)
    for col in BASELINE_FEATURE_COLUMNS:
        v1 = feat_full[col][150]
        v2 = feat_mod[col][150]
        if v1 is not None and v2 is not None:
            assert abs(v1 - v2) < 1e-12, f"Feature {col} leaked future data!"


def test_chronological_split_and_models_and_registry(tmp_path: Path) -> None:
    raw = _make_synthetic_gc_data(500)
    cont, _ = build_front_month_continuous(raw)
    feat = compute_baseline_features(cont, horizon_bars=5)

    parquet_path = save_parquet(feat, tmp_path / "gc.parquet")
    loaded = load_parquet(parquet_path)
    assert loaded.height == feat.height

    clean = loaded.drop_nulls(subset=BASELINE_FEATURE_COLUMNS + ["target_fwd_ret_5m", "target_fwd_up_5m"])
    splits = split_chronological(clean, SplitConfig(embargo_bars=15))
    assert splits.train_range[1] < splits.val_range[0]
    assert splits.val_range[1] < splits.test_range[0]

    X_tr = splits.train.select(BASELINE_FEATURE_COLUMNS).to_numpy()
    y_r_tr = splits.train["target_fwd_ret_5m"].to_numpy()
    y_u_tr = splits.train["target_fwd_up_5m"].to_numpy()

    X_te = splits.test.select(BASELINE_FEATURE_COLUMNS).to_numpy()
    y_r_te = splits.test["target_fwd_ret_5m"].to_numpy()
    y_u_te = splits.test["target_fwd_up_5m"].to_numpy()

    bt_cfg = BacktestConfig(horizon_bars=5)
    reg = ExperimentRegistry(tmp_path / "experiments")

    for model in [ClimatologyBaseline(), LogisticDirectionBaseline(), RidgeReturnBaseline()]:
        model.fit(X_tr, y_r_tr, y_u_tr)
        pred = model.predict(X_te)
        metrics = evaluate_predictions("test", y_r_te, y_u_te, pred.prob_up, pred.pred_ret, bt_cfg)
        rec = ExperimentRecord(
            experiment_name=f"test_{model.name}",
            hypothesis="Unit test run",
            dataset="SYNTHETIC",
            symbol="GC.FUT",
            data_quality_passed=True,
            model_name=model.name,
            metrics_test=metrics,
        )
        reg.log_run(rec)

    all_runs = reg.load_all()
    assert len(all_runs) == 3
