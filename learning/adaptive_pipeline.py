"""Cloud-only outcome-driven adaptive learning simulation pipeline for 15m and 60m GC.

STRICT COMPLIANCE:
- Reads exclusively from GCS (`gs://BUCKET/datasets/processed/gc_1m_features.parquet`).
- Zero Databento API calls.
- Zero local dataset fallback.
- Persists model weights, optimizer state, replay buffers, bandit state, governance audit
  logs, configs, checksums, and markdown report immediately to GCS.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from cloud.gcs_store import GCSStore
from feedback.replay_buffer import ExperienceReplayBuffer
from feedback.reward_engine import (
    HorizonLabel,
    PredictionOutcomeRecord,
    RewardEngine,
    compute_brier,
    compute_ece,
    compute_huber,
    compute_log_loss,
)
from learning.baselines import (
    ClimatologyLearner,
    ForecastOutput,
    LogisticBaselineLearner,
    LogisticRidgePairLearner,
    RidgeBaselineLearner,
)
from learning.champion_challenger import (
    ChampionChallengerManager,
    ModelRegistryEntry,
    PromotionPolicy,
)
from learning.chronos_benchmark import Chronos3TinyBenchmark
from learning.contextual_bandit import LinUCBBandit
from learning.online_update_scheduler import (
    DEFAULT_SCHEDULE_CONFIGS,
    OnlineUpdateScheduler,
)
from learning.regimes import CONTEXT_DIM, build_context_vector, classify_regime
from learning.ttm_trainer import TTMConfig, TTMTrainer, build_causal_ttm_windows
from learning.xgb_model import XGBoostLearner

BASELINE_FEATURES: list[str] = [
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


def _add_horizon_targets(df: pl.DataFrame, horizon_bars: int) -> pl.DataFrame:
    """Compute strictly forward roll-free log return target over t+1..t+horizon_bars.

    Null-propagating: if ANY bar in t+1..t+horizon_bars is null (e.g., rollover or tail),
    the cumulative target is set to null rather than silently summing as 0.0.
    """
    shifted = [pl.col("raw_log_return_1m").shift(-k) for k in range(1, horizon_bars + 1)]
    all_valid = pl.all_horizontal([s.is_not_null() & s.is_finite() for s in shifted])
    fwd_expr = pl.when(all_valid).then(pl.sum_horizontal(shifted)).otherwise(None)
    ret_col = f"target_fwd_ret_{horizon_bars}m"
    up_col = f"target_fwd_up_{horizon_bars}m"
    return df.with_columns(fwd_expr.alias(ret_col)).with_columns(
        pl.when(pl.col(ret_col).is_not_null())
        .then((pl.col(ret_col) > 0.0).cast(pl.Int8))
        .otherwise(None)
        .alias(up_col)
    )


def _eval_forecasts_non_overlapping(
    horizon: HorizonLabel,
    horizon_bars: int,
    huber_delta_bps: float,
    forecasts: list[ForecastOutput],
    actual_rets: np.ndarray,
) -> dict[str, Any]:
    """Evaluate forecasts on non-overlapping horizon steps to avoid autocorrelation inflation."""
    step = max(1, horizon_bars)
    idx = np.arange(0, len(actual_rets), step)
    if len(idx) == 0:
        return {"n_obs_non_overlapping": 0}
    probs = np.array([forecasts[i].prob_up for i in idx], dtype=float)
    preds = np.array([forecasts[i].pred_return for i in idx], dtype=float)
    y_r = np.asarray(actual_rets[idx], dtype=float)
    y_u = (y_r > 0.0).astype(int)
    delta = huber_delta_bps * 1e-4

    briers = [compute_brier(float(probs[k]), int(y_u[k])) for k in range(len(idx))]
    lls = [compute_log_loss(float(probs[k]), int(y_u[k])) for k in range(len(idx))]
    hubers = [compute_huber(float(preds[k]), float(y_r[k]), delta) for k in range(len(idx))]
    return {
        "horizon": horizon,
        "n_obs_raw": len(actual_rets),
        "n_obs_non_overlapping": len(idx),
        "base_rate_up": float(np.mean(y_u)),
        "brier_score": float(np.mean(briers)),
        "log_loss": float(np.mean(lls)),
        "huber_loss": float(np.mean(hubers)),
        "ece_10bin": compute_ece(probs, y_u, n_bins=10),
    }


def _run_horizon_cycle(
    df_raw: pl.DataFrame,
    horizon: HorizonLabel,
    horizon_bars: int,
    gcs_store: GCSStore,
    run_tag: str,
    enable_ttm: bool = True,
    enable_chronos: bool = True,
    chronos_eval_stride: int = 30,
) -> dict[str, Any]:
    """Run one complete closed-loop feedback simulation for either 15m or 60m."""
    df = _add_horizon_targets(df_raw.sort("timestamp"), horizon_bars=horizon_bars)
    ret_col = f"target_fwd_ret_{horizon_bars}m"
    up_col = f"target_fwd_up_{horizon_bars}m"

    # Keep index mapping into full raw_log_return_1m array for causal TTM/Chronos windows
    df = df.with_row_index("_row_idx")
    full_returns = df["raw_log_return_1m"].to_numpy().astype(float)
    full_timestamps = df["timestamp"].to_list()

    clean = df.drop_nulls(subset=BASELINE_FEATURES + [ret_col, up_col])
    n = clean.height
    embargo = max(horizon_bars, 60)  # Purge >= horizon_bars between every split

    train_end = int(n * 0.50)
    val_start = train_end + embargo
    val_end = val_start + int(n * 0.30)
    test_start = val_end + embargo

    train_df = clean.slice(0, train_end)
    val_df = clean.slice(val_start, val_end - val_start)
    test_df = clean.slice(test_start, n - test_start)

    # Hard temporal anti-leakage guards (never use `assert`, which is stripped by python -O)
    if train_df.is_empty() or val_df.is_empty() or test_df.is_empty():
        raise ValueError("One or more chronological splits are empty.")
    if train_df["timestamp"].max() >= val_df["timestamp"].min():
        raise ValueError("Temporal leakage detected between train and val.")
    if val_df["timestamp"].max() >= test_df["timestamp"].min():
        raise ValueError("Temporal leakage detected between val and test.")

    X_tr = train_df.select(BASELINE_FEATURES).to_numpy()
    y_r_tr = train_df[ret_col].to_numpy().astype(float)
    y_u_tr = train_df[up_col].to_numpy().astype(int)
    idx_tr = train_df["_row_idx"].to_list()

    X_te = test_df.select(BASELINE_FEATURES).to_numpy()
    y_r_te = test_df[ret_col].to_numpy().astype(float)
    idx_te = test_df["_row_idx"].to_list()

    # 1. Fit initial frozen baselines strictly on Train
    clim = ClimatologyLearner().fit(X_tr, y_r_tr, y_u_tr)
    log_base = LogisticBaselineLearner(c_reg=0.1).fit(X_tr, y_r_tr, y_u_tr)
    ridge_base = RidgeBaselineLearner(alpha=100.0).fit(X_tr, y_r_tr, y_u_tr)
    log_ridge = LogisticRidgePairLearner().fit(X_tr, y_r_tr, y_u_tr)
    xgb_frozen = XGBoostLearner(name=f"xgb_frozen_{horizon}", version=f"xgb-v0-{run_tag}").fit(
        X_tr, y_r_tr, y_u_tr
    )

    # Persist initial baseline artifact (XGBoost) to GCS
    xgb_init_uri = gcs_store.champion_uri(horizon, f"xgb_frozen_{run_tag}.pkl")
    gcs_store.write_bytes(xgb_init_uri, xgb_frozen.serialize_bytes())

    # 2. Optional IBM Granite TTM-R2 primary learner (zero-shot + train fine-tune)
    ttm_trainer: TTMTrainer | None = None
    ttm_status = "disabled"
    if enable_ttm:
        ttm_cfg = TTMConfig(
            context_length=512,
            prediction_length=96,
            horizon_bars=horizon_bars,
            epochs=2,
            freeze_backbone=True,
        )
        ttm_trainer = TTMTrainer(ttm_cfg, version=f"ttm-r2-v0-{run_tag}")
        X_ttm_tr, Y_ttm_tr, ycum_tr = build_causal_ttm_windows(
            full_returns, idx_tr, ttm_cfg.context_length, horizon_bars
        )
        if X_ttm_tr.shape[0] >= 32:
            # Fine-tune initial head on Train windows and checkpoint immediately to GCS
            ttm_train_info = ttm_trainer.fine_tune_on_windows(
                X_ttm_tr[-2048:], Y_ttm_tr[-2048:], ycum_tr[-2048:]
            )
            ttm_uri = ttm_trainer.save_checkpoint_to_gcs(gcs_store, f"init_{run_tag}")
            ttm_status = f"trained ({ttm_train_info['n_windows']} windows, uri={ttm_uri})"
        else:
            ttm_trainer = None
            ttm_status = "insufficient_windows"

    # 3. Optional Amazon Chronos-3 Tiny frozen probabilistic benchmark
    chronos_bench: Chronos3TinyBenchmark | None = None
    chronos_status = "disabled"
    if enable_chronos:
        chronos_bench = Chronos3TinyBenchmark(context_length=512)
        chronos_bench.load()
        chronos_status = f"loaded ({chronos_bench.model_id})"

    # 4. Initialize horizon-isolated feedback infrastructure
    reward_engine = RewardEngine.for_horizon(horizon)
    replay_buf = ExperienceReplayBuffer(horizon=horizon, reward_engine=reward_engine)
    governance = ChampionChallengerManager(
        horizon=horizon,
        horizon_bars=horizon_bars,
        policy=PromotionPolicy(min_non_overlapping_obs=25),
        huber_delta_bps=reward_engine.config.huber_delta_bps,
    )
    governance.register_initial_champion(
        ModelRegistryEntry(
            model_name=xgb_frozen.name,
            version=xgb_frozen.version,
            horizon=horizon,
            artifact_uri=xgb_init_uri,
            param_config=xgb_frozen.param_config,
        )
    )
    scheduler = OnlineUpdateScheduler(
        config=DEFAULT_SCHEDULE_CONFIGS[horizon],
        replay_buffer=replay_buf,
        governance=governance,
    )

    arms = ["logistic_ridge_baseline", "xgb_adaptive", "ridge_return_baseline"]
    if ttm_trainer is not None:
        arms.append("ttm_r2_adaptive")
    bandit = LinUCBBandit(horizon=horizon, arms=arms, context_dim=CONTEXT_DIM, alpha=0.5)

    # 5. Simulated chronological online feedback loop strictly inside Validation slice
    active_xgb = xgb_frozen
    val_rows = val_df.to_dicts()
    actual_lookup: dict[str, float] = {}
    bandit_context_by_pid: dict[str, tuple[str, np.ndarray]] = {}
    val_adaptive_outputs: list[ForecastOutput] = []

    for i, row in enumerate(val_rows):
        ts = row["timestamp"]
        r_idx = int(row["_row_idx"])
        feats = {k: float(row[k]) for k in BASELINE_FEATURES}
        x_vec = np.array([feats[k] for k in BASELINE_FEATURES], dtype=float).reshape(1, -1)
        regime = classify_regime(ts, feats)
        ctx_vec = build_context_vector(ts, feats)

        # Mature ONLY predictions whose outcome timestamp <= current bar timestamp
        def _lookup(rec: PredictionOutcomeRecord) -> float | None:
            return actual_lookup.get(rec.prediction_id)

        newly_matured = replay_buf.mature_due(current_ts=ts, actual_return_lookup=_lookup)
        for mrec in newly_matured:
            arm_info = bandit_context_by_pid.pop(mrec.prediction_id, None)
            if arm_info is not None and mrec.reward is not None:
                bandit.update(arm_info[0], arm_info[1], mrec.reward)

        # Baseline reference forecast
        base_out = clim.predict_one(x_vec[0])

        # Contextual bandit selects arm using strictly causal context
        sel = bandit.select(ts=ts, regime=regime, context=ctx_vec)
        if sel.selected_arm == "logistic_ridge_baseline":
            chosen = log_ridge.predict_batch(x_vec)[0]
        elif sel.selected_arm == "ridge_return_baseline":
            chosen = ridge_base.predict_batch(x_vec)[0]
        elif sel.selected_arm == "ttm_r2_adaptive" and ttm_trainer is not None:
            xw, _, _ = build_causal_ttm_windows(
                full_returns, [r_idx], ttm_trainer.config.context_length, horizon_bars
            )
            chosen = (
                ttm_trainer.predict_batch(xw)[0]
                if xw.shape[0] == 1
                else active_xgb.predict_batch(x_vec)[0]
            )
        else:
            chosen = active_xgb.predict_batch(x_vec)[0]

        val_adaptive_outputs.append(chosen)
        pid = f"{horizon}_{run_tag}_{i:06d}"
        # Use exact timestamp of the (r_idx + horizon_bars)-th bar so maintenance breaks
        # and weekends can never cause premature maturation (hard anti-leakage fix).
        matured_ts = full_timestamps[r_idx + horizon_bars]
        actual_lookup[pid] = float(row[ret_col])
        bandit_context_by_pid[pid] = (sel.selected_arm, ctx_vec)

        replay_buf.add_pending(
            PredictionOutcomeRecord(
                prediction_id=pid,
                prediction_ts=ts,
                matured_at_ts=matured_ts,
                horizon=horizon,
                horizon_bars=horizon_bars,
                features=feats,
                regime=regime,
                context_vector=ctx_vec.tolist(),
                model_name=chosen.model_name,
                model_version=chosen.model_version,
                param_config=chosen.param_config,
                pred_prob_up=chosen.prob_up,
                pred_return=chosen.pred_return,
                pred_quantiles=chosen.quantiles,
                baseline_model_name=base_out.model_name,
                baseline_prob_up=base_out.prob_up,
                baseline_return=base_out.pred_return,
            )
        )

        # Controlled batched update (never retrains on a single outcome!)
        if scheduler.should_update(i):
            event, batch = scheduler.prepare_update_cycle(current_ts=ts, current_bar_index=i)
            split_cut = max(int(len(batch) * (1.0 - scheduler.config.eval_tail_fraction)), 1)
            fit_recs = batch[:split_cut]
            # Purge any eval record whose prediction occurred before the last fit outcome matured
            purge_cutoff = fit_recs[-1].matured_at_ts
            eval_recs = [r for r in batch[split_cut:] if r.prediction_ts >= purge_cutoff]

            if len(fit_recs) >= 60 and len(eval_recs) >= horizon_bars * 2:
                X_fit = np.array(
                    [[r.features[k] for k in BASELINE_FEATURES] for r in fit_recs], dtype=float
                )
                y_r_fit = np.array([r.actual_return for r in fit_recs], dtype=float)
                y_u_fit = np.array([r.actual_up for r in fit_recs], dtype=int)

                # Apply hypothesis-driven hyperparameters when diagnosed
                cand_depth = 3
                cand_lambda = 5.0
                if event.hypotheses_generated:
                    prop = event.hypotheses_generated[0].proposed_change
                    if prop.get("model_family") == "xgboost":
                        cand_depth = int(prop.get("max_depth", cand_depth))
                        cand_lambda = float(prop.get("reg_lambda", cand_lambda))

                cand_ver = f"xgb-v{event.update_id}-{run_tag}"
                challenger_xgb = XGBoostLearner(
                    name=f"xgb_adaptive_{horizon}",
                    version=cand_ver,
                    max_depth=cand_depth,
                    reg_lambda=cand_lambda,
                ).fit(X_fit, y_r_fit, y_u_fit)

                X_ev = np.array(
                    [[r.features[k] for k in BASELINE_FEATURES] for r in eval_recs], dtype=float
                )
                y_r_ev = np.array([r.actual_return for r in eval_recs], dtype=float)
                champ_outs = active_xgb.predict_batch(X_ev)
                chall_outs = challenger_xgb.predict_batch(X_ev)

                chall_uri = gcs_store.challenger_uri(horizon, f"{cand_ver}.pkl")
                gcs_store.write_bytes(chall_uri, challenger_xgb.serialize_bytes())

                decision = governance.evaluate_and_decide(
                    challenger=ModelRegistryEntry(
                        model_name=challenger_xgb.name,
                        version=cand_ver,
                        horizon=horizon,
                        artifact_uri=chall_uri,
                        param_config=challenger_xgb.param_config,
                    ),
                    champion_probs=np.array([o.prob_up for o in champ_outs]),
                    champion_rets=np.array([o.pred_return for o in champ_outs]),
                    challenger_probs=np.array([o.prob_up for o in chall_outs]),
                    challenger_rets=np.array([o.pred_return for o in chall_outs]),
                    actual_rets=y_r_ev,
                )
                scheduler.attach_decision(event, decision)
                if decision.action == "PROMOTE":
                    active_xgb = challenger_xgb
                    champ_uri = gcs_store.champion_uri(horizon, f"{cand_ver}.pkl")
                    gcs_store.write_bytes(champ_uri, challenger_xgb.serialize_bytes())

            # Checkpoint replay buffer immediately after each update cycle
            replay_buf.save_to_gcs(gcs_store, f"{run_tag}_u{event.update_id:03d}")

    # Finalize remaining matured val records (still strictly <= val_end timestamp)
    val_max_ts = val_df["timestamp"].max()
    replay_buf.mature_due(current_ts=val_max_ts, actual_return_lookup=lambda r: actual_lookup.get(r.prediction_id))

    # 6. UNTOUCHED HOLDOUT TEST EVALUATION (read-only! zero tuning or updates!)
    print(f"[{horizon}] Starting untouched holdout test evaluation...", flush=True)
    huber_delta_bps = reward_engine.config.huber_delta_bps
    test_results: dict[str, Any] = {
        "climatology_null": _eval_forecasts_non_overlapping(
            horizon, horizon_bars, huber_delta_bps, clim.predict_batch(X_te), y_r_te
        ),
        "logistic_l2_baseline": _eval_forecasts_non_overlapping(
            horizon, horizon_bars, huber_delta_bps, log_base.predict_batch(X_te), y_r_te
        ),
        "ridge_return_baseline": _eval_forecasts_non_overlapping(
            horizon, horizon_bars, huber_delta_bps, ridge_base.predict_batch(X_te), y_r_te
        ),
        "xgb_frozen_baseline": _eval_forecasts_non_overlapping(
            horizon, horizon_bars, huber_delta_bps, xgb_frozen.predict_batch(X_te), y_r_te
        ),
        "active_champion_adaptive": _eval_forecasts_non_overlapping(
            horizon, horizon_bars, huber_delta_bps, active_xgb.predict_batch(X_te), y_r_te
        ),
    }

    if ttm_trainer is not None:
        X_ttm_te, _, ycum_te = build_causal_ttm_windows(
            full_returns, idx_te, ttm_trainer.config.context_length, horizon_bars
        )
        if X_ttm_te.shape[0] > 0:
            test_results["ttm_r2_primary"] = _eval_forecasts_non_overlapping(
                horizon,
                horizon_bars,
                huber_delta_bps,
                ttm_trainer.predict_batch(X_ttm_te),
                ycum_te,
            )

    if chronos_bench is not None:
        # Evaluate Chronos-3 Tiny on strided non-overlapping holdout checkpoints (capped for CPU speed)
        c_outs: list[ForecastOutput] = []
        c_actuals: list[float] = []
        stride = max(chronos_eval_stride, horizon_bars)
        eval_positions = list(range(0, len(idx_te), stride))
        print(
            f"[{horizon}] Running Chronos-3 Tiny on {len(eval_positions)} non-overlapping holdout points...",
            flush=True,
        )
        for k_pos, pos in enumerate(eval_positions):
            if k_pos > 0 and k_pos % 50 == 0:
                print(f"[{horizon}] Chronos-3 progress: {k_pos}/{len(eval_positions)}", flush=True)
            r_idx = int(idx_te[pos])
            if r_idx < 64:
                continue
            out = chronos_bench.predict_from_return_context(
                full_timestamps[: r_idx + 1],
                full_returns[: r_idx + 1],
                horizon_bars=horizon_bars,
            )
            c_outs.append(out)
            c_actuals.append(float(y_r_te[pos]))
        if c_outs:
            test_results["chronos3_tiny_frozen"] = _eval_forecasts_non_overlapping(
                horizon,
                1,  # Already strided non-overlapping
                huber_delta_bps,
                c_outs,
                np.asarray(c_actuals, dtype=float),
            )

    # 7. Persist ALL final horizon artifacts to GCS immediately
    replay_uri = replay_buf.save_to_gcs(gcs_store, run_tag)
    bandit_uri = bandit.save_to_gcs(gcs_store, run_tag)
    gov_uri = governance.save_audit_to_gcs(gcs_store, run_tag)
    sched_uri = scheduler.save_log_to_gcs(gcs_store, run_tag)

    horizon_summary = {
        "horizon": horizon,
        "horizon_bars": horizon_bars,
        "embargo_bars": embargo,
        "splits": {
            "train_rows": train_df.height,
            "val_rows": val_df.height,
            "test_rows": test_df.height,
            "train_range": [str(train_df["timestamp"].min()), str(train_df["timestamp"].max())],
            "val_range": [str(val_df["timestamp"].min()), str(val_df["timestamp"].max())],
            "test_range": [str(test_df["timestamp"].min()), str(test_df["timestamp"].max())],
        },
        "ttm_status": ttm_status,
        "chronos_status": chronos_status,
        "replay_summary": reward_engine.summarize_matured(replay_buf.matured_records),
        "bandit_summary": bandit.summarize(),
        "active_champion": (
            governance.active_champion.model_dump(mode="json")
            if governance.active_champion is not None
            else None
        ),
        "n_update_cycles": len(scheduler.update_events),
        "test_results_non_overlapping": test_results,
        "gcs_artifacts": {
            "replay_buffer_uri": replay_uri,
            "bandit_state_uri": bandit_uri,
            "governance_uri": gov_uri,
            "update_schedule_uri": sched_uri,
        },
    }
    summary_uri = gcs_store.experiment_uri(horizon, f"summary_{run_tag}.json")
    gcs_store.write_json(summary_uri, horizon_summary)
    return horizon_summary


def render_markdown_report(run_summary: dict[str, Any]) -> str:
    """Render honest markdown report exclusively from measured cloud execution outputs."""
    lines = [
        "# Adaptive Outcome-Driven Learning Report — COMEX Gold Futures (`GC`)",
        "",
        f"**Run Tag:** `{run_summary['run_tag']}`  ",
        f"**Executed At (UTC):** `{run_summary['executed_at_utc']}`  ",
        f"**Dataset URI:** `{run_summary['dataset_uri']}` (`SHA-256: {run_summary['dataset_sha256']}`)  ",
        "**Status:** `COMPLETED_IN_CLOUD`",
        "",
    ]
    for h_key in ("15m", "60m"):
        h_sum = run_summary["horizons"][h_key]
        lines.extend(
            [
                f"## {h_key} Forecasting Learner",
                "",
                f"- **Active Champion:** `{h_sum['active_champion']['version'] if h_sum['active_champion'] else 'NONE'}`",
                f"- **TTM-R2 Status:** {h_sum['ttm_status']}",
                f"- **Chronos-3 Tiny Status:** {h_sum['chronos_status']}",
                f"- **Batched Update Cycles:** `{h_sum['n_update_cycles']}`",
                f"- **Matured Replay Records (Val):** `{h_sum['replay_summary'].get('n_obs', 0)}`",
                "",
                "### Untouched Holdout Test Results (Non-Overlapping Horizon Steps)",
                "",
                "| Model | n_eff | Brier | Log Loss | Huber | ECE (10-bin) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m_name, metrics in h_sum["test_results_non_overlapping"].items():
            if metrics.get("n_obs_non_overlapping", 0) == 0:
                continue
            lines.append(
                f"| `{m_name}` | `{metrics['n_obs_non_overlapping']}` "
                f"| `{metrics['brier_score']:.6f}` | `{metrics['log_loss']:.6f}` "
                f"| `{metrics['huber_loss']:.8f}` | `{metrics['ece_10bin']:.4f}` |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud-only GC adaptive learning pipeline.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    parser.add_argument("--dataset-file", default="gc_1m_features.parquet")
    parser.add_argument("--disable-ttm", action="store_true")
    parser.add_argument("--disable-chronos", action="store_true")
    args = parser.parse_args()

    gcs = GCSStore(bucket=args.bucket)
    dataset_uri = gcs.dataset_processed_uri(args.dataset_file)
    if not gcs.exists(dataset_uri):
        raise FileNotFoundError(
            f"Canonical GCS dataset not found at {dataset_uri}. "
            "Migrate cached Parquet to GCS first; local fallback is prohibited."
        )

    sha256 = gcs.sha256_of_uri(dataset_uri)
    df = gcs.read_parquet_polars(dataset_uri)
    run_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    horizons_out: dict[str, Any] = {}
    for horizon, h_bars in (("15m", 15), ("60m", 60)):
        print(f"[{horizon}] Starting closed-loop adaptive cycle...", flush=True)
        horizons_out[horizon] = _run_horizon_cycle(
            df_raw=df,
            horizon=horizon,
            horizon_bars=h_bars,
            gcs_store=gcs,
            run_tag=run_tag,
            enable_ttm=not args.disable_ttm,
            enable_chronos=not args.disable_chronos,
        )
        print(f"[{horizon}] Completed and persisted to GCS.", flush=True)

    full_summary = {
        "run_tag": run_tag,
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "dataset_uri": dataset_uri,
        "dataset_sha256": sha256,
        "horizons": horizons_out,
    }
    gcs.write_json(gcs.report_uri(f"adaptive_learning_{run_tag}.json"), full_summary)
    report_md = render_markdown_report(full_summary)
    gcs.write_text(gcs.report_uri("adaptive_learning_report.md"), report_md)
    print(json.dumps({"status": "COMPLETED_IN_CLOUD", "run_tag": run_tag, "dataset_uri": dataset_uri}))


if __name__ == "__main__":
    main()
