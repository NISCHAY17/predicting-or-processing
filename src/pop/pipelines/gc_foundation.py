"""Foundational COMEX Gold Futures (GC) research pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from pop.backtest.chronological import evaluate_predictions, split_chronological
from pop.config import BacktestConfig, DatabentoConfig, ProjectPaths, SplitConfig
from pop.data.databento_client import DatabentoResearchClient
from pop.data.storage import save_parquet
from pop.data.validation import build_front_month_continuous, validate_ohlcv_frame
from pop.features.baseline import BASELINE_FEATURE_COLUMNS, compute_baseline_features
from pop.models.baseline import (
    ClimatologyBaseline,
    LogisticDirectionBaseline,
    RidgeReturnBaseline,
)
from pop.registry.experiment_registry import ExperimentRecord, ExperimentRegistry


def run_gc_foundation_pipeline(
    sample_days: int = 45,
    horizon_bars: int = 5,
    env_path: Path | None = None,
) -> dict[str, object]:
    """Run the full foundational GC pipeline: fetch -> validate -> features -> backtest -> log."""
    paths = ProjectPaths()
    paths.ensure_dirs()

    db_cfg = DatabentoConfig()
    api_key = db_cfg.load_api_key(env_path or (paths.root / ".env"))
    if not api_key:
        raise RuntimeError(
            "DATABENTO_API_KEY is not set. Add it to .env or set it in your environment."
        )

    client = DatabentoResearchClient(api_key=api_key, config=db_cfg)
    coverage = client.get_dataset_coverage()

    # Use a settled window ending 2 days before coverage.end
    end_dt = datetime.fromisoformat(coverage.end) - timedelta(days=2)
    start_dt = end_dt - timedelta(days=sample_days)
    start_str = start_dt.strftime("%Y-%m-%dT%H:%M:%S")
    end_str = end_dt.strftime("%Y-%m-%dT%H:%M:%S")

    parent_map = client.validate_symbol_mapping(
        symbols=[db_cfg.parent_symbol],
        stype_in="parent",
        start=start_str,
        end=end_str,
    )
    cont_map = client.validate_symbol_mapping(
        symbols=[db_cfg.continuous_symbol],
        stype_in="continuous",
        start=start_str,
        end=end_str,
    )

    est_cost = client.estimate_cost_usd(
        symbols=[db_cfg.parent_symbol],
        stype_in="parent",
        start=start_str,
        end=end_str,
    )

    raw_dbn_path = paths.data_raw / f"gc_fut_ohlcv1m_{start_dt:%Y%m%d}_{end_dt:%Y%m%d}.dbn.zst"
    raw_df = client.fetch_ohlcv_1m(
        symbols=[db_cfg.parent_symbol],
        stype_in="parent",
        start=start_str,
        end=end_str,
        raw_dbn_path=raw_dbn_path,
    )
    save_parquet(raw_df, paths.data_raw / "gc_fut_raw_1m.parquet")

    continuous_df, rollovers = build_front_month_continuous(raw_df)
    dq_report = validate_ohlcv_frame(continuous_df, rollovers=rollovers)
    save_parquet(continuous_df, paths.data_processed / "gc_1m_continuous.parquet")

    feat_df = compute_baseline_features(continuous_df, horizon_bars=horizon_bars)
    save_parquet(feat_df, paths.data_processed / "gc_1m_features.parquet")

    target_ret_col = f"target_fwd_ret_{horizon_bars}m"
    target_up_col = f"target_fwd_up_{horizon_bars}m"
    model_cols = BASELINE_FEATURE_COLUMNS + [target_ret_col, target_up_col]
    clean_df = feat_df.drop_nulls(subset=model_cols)

    split_cfg = SplitConfig(embargo_bars=max(15, horizon_bars * 3))
    bt_cfg = BacktestConfig(horizon_bars=horizon_bars)
    splits = split_chronological(clean_df, split_config=split_cfg)

    def to_xy(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = frame.select(BASELINE_FEATURE_COLUMNS).to_numpy()
        y_ret = frame[target_ret_col].to_numpy()
        y_up = frame[target_up_col].to_numpy()
        return X, y_ret, y_up

    X_train, y_ret_train, y_up_train = to_xy(splits.train)
    X_val, y_ret_val, y_up_val = to_xy(splits.val)
    X_test, y_ret_test, y_up_test = to_xy(splits.test)

    registry = ExperimentRegistry(paths.experiments_dir)
    models = [
        (ClimatologyBaseline(), {}, "Null benchmark: constant training base rate"),
        (
            LogisticDirectionBaseline(c_reg=0.1),
            {"C": 0.1},
            "Baseline L2 logistic regression on causal 1m features",
        ),
        (
            RidgeReturnBaseline(alpha=100.0),
            {"alpha": 100.0},
            "Baseline L2 Ridge regression on causal 1m features",
        ),
    ]

    results = []
    for model, hparams, hypothesis in models:
        model.fit(X_train, y_ret_train, y_up_train)
        p_tr = model.predict(X_train)
        p_va = model.predict(X_val)
        p_te = model.predict(X_test)

        m_tr = evaluate_predictions("train", y_ret_train, y_up_train, p_tr.prob_up, p_tr.pred_ret, bt_cfg)
        m_va = evaluate_predictions("val", y_ret_val, y_up_val, p_va.prob_up, p_va.pred_ret, bt_cfg)
        m_te = evaluate_predictions("test", y_ret_test, y_up_test, p_te.prob_up, p_te.pred_ret, bt_cfg)

        rec = ExperimentRecord(
            experiment_name=f"gc_1m_baseline_{model.name}",
            hypothesis=hypothesis,
            dataset=db_cfg.dataset,
            symbol=db_cfg.parent_symbol,
            data_cutoff_start=dq_report.start_ts,
            data_cutoff_end=dq_report.end_ts,
            data_quality_passed=dq_report.passed,
            model_name=model.name,
            hyperparams=hparams,
            features=BASELINE_FEATURE_COLUMNS,
            horizon_bars=horizon_bars,
            metrics_train=m_tr,
            metrics_val=m_va,
            metrics_test=m_te,
            status="completed",
            notes=f"Sample window {start_str} to {end_str}, cost_usd={est_cost:.4f}",
        )
        registry.log_run(rec)
        results.append(rec.model_dump(mode="json"))

    summary = {
        "coverage": {"dataset": coverage.dataset, "schema": coverage.schema, "start": coverage.start, "end": coverage.end},
        "window": {"start": start_str, "end": end_str, "estimated_cost_usd": est_cost},
        "symbol_mapping": {
            "parent_resolved_count": parent_map.resolved_count,
            "parent_sample": parent_map.sample_symbols,
            "continuous_resolved_count": cont_map.resolved_count,
        },
        "data_quality": dq_report.model_dump(mode="json"),
        "splits": {
            "train_rows": splits.train.height,
            "val_rows": splits.val.height,
            "test_rows": splits.test.height,
            "train_range": [splits.train_range[0].isoformat(), splits.train_range[1].isoformat()],
            "val_range": [splits.val_range[0].isoformat(), splits.val_range[1].isoformat()],
            "test_range": [splits.test_range[0].isoformat(), splits.test_range[1].isoformat()],
        },
        "experiments": results,
    }
    (paths.reports_dir / "gc_foundation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_gc_foundation_pipeline()
    print(json.dumps(out, indent=2))
