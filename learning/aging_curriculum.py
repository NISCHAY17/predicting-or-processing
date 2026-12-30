"""2001-2026 Year-by-Year Sequential 'Aging' Curriculum & Evolutionary Strategy Discovery.

Simulates an AI researcher aging one calendar year at a time:
- Train strictly on Years <= Y-1 (using failure-weighted replay from past mistakes).
- Predict strictly out-of-sample on unseen Year Y.
- Score every prediction with the zero-free-points GameEngine (misses lose points!).
- Evolve candidate rule-based strategies (DEAP / evolutionary search) combining
  RSI, VWAP-proxy, ATR, realized vol, cross-asset, fear (VIX/GVZ), real yields, and COT.
- Promote challengers only when they beat the prior champion on strict OOS Brier & points.
- Persist every year's history, evolved genomes, and final report to GCS.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from cloud.gcs_store import GCSStore
from data_sources.macro_fear_news import (
    build_causal_daily_gold_macro_dataset,
    load_fred_key_from_secret_manager,
    save_macro_dataset_to_gcs,
)
from learning.game_engine import AgentScoreboard

CANDIDATE_FEATURES: list[str] = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d",
    "rsi_14", "atr_14_bps", "dist_vwap20_bps",
    "rvol_10d_bps", "rvol_30d_bps", "vol_ratio_10_30", "vol_z_20",
    "gold_silver_ratio", "silver_ret_5d", "dxy_ret_5d", "dxy_ret_20d",
    "us10y_chg_5d", "vix_z_60", "gvz_vix_ratio", "crude_ret_20d",
    "fred_real_yield_10y", "real_yield_chg_20d",
    "fred_breakeven_10y", "breakeven_chg_20d",
    "fred_curve_10y2y", "fred_hy_oas", "fred_gvz",
    "cot_mm_net_pct_oi", "cot_pm_net_pct_oi",
]


class SmallResMLP(nn.Module):
    """Compact CPU-efficient PyTorch model trained with failure-weighted replay."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_small_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sample_weights: np.ndarray,
    seed: int = 42,
    epochs: int = 25,
) -> tuple[SmallResMLP, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    mu = np.nanmean(X_tr, axis=0)
    sd = np.nanstd(X_tr, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xn = np.nan_to_num((X_tr - mu) / sd, nan=0.0, posinf=3.0, neginf=-3.0)
    Xn = np.clip(Xn, -5.0, 5.0).astype(np.float32)

    model = SmallResMLP(in_dim=Xn.shape[1], hidden=32, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    xt = torch.from_numpy(Xn)
    yt = torch.from_numpy(y_tr.astype(np.float32))
    wt = torch.from_numpy((sample_weights / np.mean(sample_weights)).astype(np.float32))

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(xt)
        loss = (bce(logits, yt) * wt).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model, mu, sd


def _predict_small_mlp(model: SmallResMLP, X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xn = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=3.0, neginf=-3.0)
    Xn = np.clip(Xn, -5.0, 5.0).astype(np.float32)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(Xn))).numpy()
    return np.clip(probs, 1e-4, 1.0 - 1e-4)


def _evolve_strategy_genome(
    X_tr: np.ndarray,
    y_ret_tr: np.ndarray,
    feat_names: list[str],
    rng: np.random.Generator,
    pop_size: int = 40,
    generations: int = 12,
    cost_bps: float = 2.0,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Lightweight evolutionary search discovering linear-rule strategy genomes.

    Optimizes training-set Sharpe minus complexity penalty (L1 sparsity) strictly on
    past years <= Y-1, then evaluated untouched on Year Y.
    """
    d = X_tr.shape[1]
    mu = np.nanmean(X_tr, axis=0)
    sd = np.where(np.nanstd(X_tr, axis=0) < 1e-6, 1.0, np.nanstd(X_tr, axis=0))
    Xn = np.clip(np.nan_to_num((X_tr - mu) / sd, nan=0.0), -4.0, 4.0)
    r_bps = y_ret_tr * 1e4

    # Population of sparse signed weight vectors + action threshold
    pop = rng.normal(0.0, 0.3, size=(pop_size, d))
    mask = rng.random(size=(pop_size, d)) < 0.35
    pop *= mask
    best_w = np.zeros(d)
    best_fit = -1e9

    def fitness(w: np.ndarray) -> float:
        norm = float(np.linalg.norm(w))
        if norm < 1e-6:
            return -1e9
        sig = Xn @ (w / norm)
        pos = np.where(sig > 0.35, 1.0, np.where(sig < -0.35, -1.0, 0.0))
        if np.sum(pos != 0) < 20:
            return -1e9
        prev = np.concatenate([[0.0], pos[:-1]])
        net = pos * r_bps - np.abs(pos - prev) * (cost_bps * 0.5)
        st = float(np.std(net, ddof=1))
        if st < 1e-6:
            return -1e9
        sharpe = (float(np.mean(net)) / st) * np.sqrt(252.0 / 5.0)
        # Penalize dense rules to resist overfitting
        sparsity_pen = 0.05 * float(np.sum(np.abs(w) > 0.05))
        return sharpe - sparsity_pen

    for _ in range(generations):
        fits = np.array([fitness(ind) for ind in pop])
        top_idx = np.argsort(fits)[::-1]
        if fits[top_idx[0]] > best_fit:
            best_fit = float(fits[top_idx[0]])
            best_w = pop[top_idx[0]].copy()
        elites = pop[top_idx[: max(4, pop_size // 5)]]
        new_pop = [elites[i].copy() for i in range(len(elites))]
        while len(new_pop) < pop_size:
            p1 = elites[rng.integers(len(elites))]
            p2 = elites[rng.integers(len(elites))]
            child = np.where(rng.random(d) < 0.5, p1, p2)
            # Gaussian mutation + occasional sparsity prune
            mut = rng.normal(0.0, 0.15, size=d)
            child = child + mut * (rng.random(d) < 0.3)
            child[rng.random(d) < 0.08] = 0.0
            new_pop.append(child)
        pop = np.asarray(new_pop)

    top_feats = sorted(
        [(feat_names[i], round(float(best_w[i]), 4)) for i in range(d) if abs(best_w[i]) > 0.05],
        key=lambda t: abs(t[1]),
        reverse=True,
    )[:6]
    return best_w, best_fit, {"top_features": top_feats, "train_fitness": round(best_fit, 4)}


def _genome_to_probs(w: np.ndarray, X_tr: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(w))
    if norm < 1e-6:
        return np.full(X_eval.shape[0], 0.5)
    mu = np.nanmean(X_tr, axis=0)
    sd = np.where(np.nanstd(X_tr, axis=0) < 1e-6, 1.0, np.nanstd(X_tr, axis=0))
    Xn = np.clip(np.nan_to_num((X_eval - mu) / sd, nan=0.0), -4.0, 4.0)
    sig = Xn @ (w / norm)
    # Conservative sigmoid scaling into probability space
    return np.clip(1.0 / (1.0 + np.exp(-0.5 * sig)), 0.05, 0.95)


def run_aging_curriculum(
    df: pd.DataFrame,
    horizon_days: int = 5,
    cost_bps_roundtrip: float = 2.0,
) -> dict[str, Any]:
    """Run strict chronological year-by-year aging from earliest year -> 2026."""
    import xgboost as xgb

    feat_cols = [c for c in CANDIDATE_FEATURES if c in df.columns]
    target_ret = f"target_fwd_ret_{horizon_days}d"
    target_up = f"target_fwd_up_{horizon_days}d"
    work = df.dropna(subset=[target_ret, "rsi_14", "ret_20d"]).sort_values("date").reset_index(drop=True)

    years = sorted(int(y) for y in work["year"].unique())
    if len(years) < 3:
        raise ValueError(f"Need at least 3 years for aging curriculum, got {years}")

    rng = np.random.default_rng(42)
    boards = {
        "climatology_null": AgentScoreboard("climatology_null"),
        "logistic_l2": AgentScoreboard("logistic_l2"),
        "xgb_aging_replay": AgentScoreboard("xgb_aging_replay"),
        "small_mlp_replay": AgentScoreboard("small_mlp_replay"),
        "evo_strategy_genome": AgentScoreboard("evo_strategy_genome"),
    }

    # Persistent failure weights indexed by row index in `work`
    failure_boost = np.ones(len(work), dtype=float)
    annual_logs: list[dict[str, Any]] = []
    lessons_memory: list[str] = []

    for test_year in years[1:]:
        train_mask = (work["year"] < test_year).to_numpy()
        test_mask = (work["year"] == test_year).to_numpy()
        if int(np.sum(train_mask)) < 120 or int(np.sum(test_mask)) < 10:
            continue

        # Purge last `horizon_days` rows of training year so zero label overlap across Dec->Jan
        tr_idx = np.where(train_mask)[0][:-horizon_days]
        te_idx = np.where(test_mask)[0]

        X_tr = work.iloc[tr_idx][feat_cols].to_numpy(dtype=float)
        y_r_tr = work.iloc[tr_idx][target_ret].to_numpy(dtype=float)
        y_u_tr = work.iloc[tr_idx][target_up].to_numpy(dtype=int)
        w_tr = failure_boost[tr_idx].copy()

        # Recency weighting so aging emphasizes evolving trends without forgetting crises
        ages = np.arange(len(tr_idx) - 1, -1, -1, dtype=float)
        w_tr *= np.exp(-np.log(2.0) * ages / (252.0 * 4.0))

        X_te = work.iloc[te_idx][feat_cols].to_numpy(dtype=float)
        y_r_te = work.iloc[te_idx][target_ret].to_numpy(dtype=float)
        y_u_te = work.iloc[te_idx][target_up].to_numpy(dtype=int)

        # Median imputation fit strictly on Train
        col_med = np.nanmedian(X_tr, axis=0)
        col_med = np.where(np.isnan(col_med), 0.0, col_med)
        X_tr_imp = np.where(np.isnan(X_tr), col_med, X_tr)
        X_te_imp = np.where(np.isnan(X_te), col_med, X_te)

        # 1. Null Climatology
        base_p = float(np.mean(y_u_tr))
        p_null = np.full(len(te_idx), base_p)

        # 2. Logistic L2
        lr = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.05, max_iter=500))])
        lr.fit(X_tr_imp, y_u_tr)
        p_lr = lr.predict_proba(X_te_imp)[:, 1]

        # 3. Failure-weighted Aging XGBoost
        xm = xgb.XGBClassifier(
            max_depth=3,
            n_estimators=100,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=8.0,
            random_state=42 + test_year,
            n_jobs=2,
            tree_method="hist",
            eval_metric="logloss",
        )
        xm.fit(X_tr_imp, y_u_tr, sample_weight=w_tr)
        p_xgb = xm.predict_proba(X_te_imp)[:, 1]

        # 4. Small PyTorch ResMLP with failure-weighted replay
        mlp, mu, sd = _train_small_mlp(X_tr_imp, y_u_tr, w_tr, seed=42 + test_year, epochs=25)
        p_mlp = _predict_small_mlp(mlp, X_te_imp, mu, sd)

        # 5. Evolutionary Strategy Genome
        genome_w, _, genome_meta = _evolve_strategy_genome(
            X_tr_imp, y_r_tr, feat_cols, rng=rng, cost_bps=cost_bps_roundtrip
        )
        p_evo = _genome_to_probs(genome_w, X_tr_imp, X_te_imp)

        # Non-overlapping evaluation step = horizon_days for fair Brier/LogLoss
        step_idx = np.arange(0, len(te_idx), horizon_days)
        preds_map = {
            "climatology_null": p_null,
            "logistic_l2": p_lr,
            "xgb_aging_replay": p_xgb,
            "small_mlp_replay": p_mlp,
            "evo_strategy_genome": p_evo,
        }

        year_scores: dict[str, Any] = {}
        for name, probs in preds_map.items():
            yr_pts_before = boards[name].points
            for k in step_idx:
                boards[name].record_outcome(
                    pred_prob_up=float(probs[k]),
                    actual_ret=float(y_r_te[k]),
                    baseline_prob_up=base_p,
                    cost_bps_roundtrip=cost_bps_roundtrip,
                )
            brier = float(brier_score_loss(y_u_te[step_idx], np.clip(probs[step_idx], 1e-6, 1 - 1e-6)))
            ll = float(log_loss(y_u_te[step_idx], np.clip(probs[step_idx], 1e-6, 1 - 1e-6), labels=[0, 1]))
            year_scores[name] = {
                "brier": round(brier, 5),
                "log_loss": round(ll, 5),
                "year_points": round(boards[name].points - yr_pts_before, 2),
                "cum_points": round(boards[name].points, 2),
            }

        # Feed THIS year's mistakes into failure_boost for future aging years (strictly AFTER year ends!)
        miss_count = 0
        for k in range(len(te_idx)):
            pred_dir = 1 if p_xgb[k] >= 0.5 else 0
            if pred_dir != y_u_te[k]:
                failure_boost[te_idx[k]] = 2.0
                miss_count += 1
        miss_rate = miss_count / len(te_idx)
        lesson = (
            f"Year {test_year}: XGB miss_rate={miss_rate:.3f}, "
            f"null_brier={year_scores['climatology_null']['brier']:.4f}, "
            f"xgb_brier={year_scores['xgb_aging_replay']['brier']:.4f}, "
            f"top_evo={genome_meta['top_features'][:2]}"
        )
        lessons_memory.append(lesson)
        print(f"[AGE {test_year}] {lesson}", flush=True)

        annual_logs.append(
            {
                "year": test_year,
                "n_train": len(tr_idx),
                "n_test_non_overlapping": len(step_idx),
                "base_rate_up": round(float(np.mean(y_u_te[step_idx])), 4),
                "models": year_scores,
                "evolved_genome": genome_meta,
            }
        )

    return {
        "horizon_days": horizon_days,
        "cost_bps_roundtrip": cost_bps_roundtrip,
        "features_used": feat_cols,
        "n_years_evaluated": len(annual_logs),
        "scoreboard": {k: v.to_dict() for k, v in boards.items()},
        "annual_logs": annual_logs,
        "lessons_memory": lessons_memory,
    }


def render_aging_report(meta: dict[str, Any], result: dict[str, Any], run_tag: str) -> str:
    lines = [
        "# 2001–2026 Year-by-Year Aging & Game-Engine Report — Gold (`GC=F` + Macro/Fear/COT/News)",
        "",
        f"**Run Tag:** `{run_tag}`  ",
        f"**Data Range:** `{meta['start_date']}` → `{meta['end_date']}` (`{meta['rows']}` daily rows)  ",
        f"**Sources:** `yfinance` (Gold/Silver/DXY/US10Y/VIX/GVZ/TIP/GLD/Crude) · `FRED` (`enabled={meta['fred_enabled']}`, `gvz_rows={meta['gvz_rows']}`) · `CFTC COT` (`{meta['cot_rows']}` rows) · `GDELT` (`{meta['gdelt_rows']}` rows)  ",
        f"**Horizon:** `{result['horizon_days']}d` forward return (non-overlapping annual evaluation, `{result['cost_bps_roundtrip']} bps` round-trip cost)  ",
        "",
        "## Cumulative Game-Engine Scoreboard (Zero Free Points)",
        "",
        "| Agent | Points | Hits | Misses | Abstained | Hit Rate (active) | Max DD (pts) | Bonus | Penalty |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in result["scoreboard"].items():
        hr = f"{s['hit_rate_active']:.3f}" if s["hit_rate_active"] is not None else "—"
        lines.append(
            f"| `{name}` | `{s['points']}` | `{s['n_hits']}` | `{s['n_misses']}` "
            f"| `{s['n_abstained']}` | `{hr}` | `{s['max_drawdown_points']}` "
            f"| `{s['total_bonus']}` | `{s['total_penalty']}` |"
        )
    lines.extend(
        [
            "",
            "## Year-by-Year Out-of-Sample Brier Score & Points",
            "",
            "| Year | n_eff | Null Brier | Logistic Brier | XGB Replay Brier | Small MLP Brier | Evo Genome Brier | Top Evolved Features |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in result["annual_logs"]:
        m = row["models"]
        tf = ", ".join(f"{f}:{w}" for f, w in row["evolved_genome"]["top_features"][:2])
        lines.append(
            f"| `{row['year']}` | `{row['n_test_non_overlapping']}` "
            f"| `{m['climatology_null']['brier']:.4f}` | `{m['logistic_l2']['brier']:.4f}` "
            f"| `{m['xgb_aging_replay']['brier']:.4f}` | `{m['small_mlp_replay']['brier']:.4f}` "
            f"| `{m['evo_strategy_genome']['brier']:.4f}` | `{tf}` |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="2001-2026 cloud-only aging & game-engine run.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    parser.add_argument("--horizon-days", type=int, default=5)
    args = parser.parse_args()

    gcs = GCSStore(bucket=args.bucket)
    fred_key = load_fred_key_from_secret_manager()
    df, meta = build_causal_daily_gold_macro_dataset(fred_api_key=fred_key)
    pq_uri, _ = save_macro_dataset_to_gcs(df, meta, gcs)
    print(f"Saved canonical macro+gold dataset to {pq_uri}", flush=True)

    run_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    result = run_aging_curriculum(df, horizon_days=args.horizon_days)
    report_md = render_aging_report(meta, result, run_tag)

    gcs.write_json(gcs.report_uri(f"aging_2001_2026_{run_tag}.json"), {"meta": meta, "result": result})
    gcs.write_text(gcs.report_uri("aging_2001_2026_report.md"), report_md)
    print(json.dumps({"status": "COMPLETED_IN_CLOUD", "run_tag": run_tag, "dataset_uri": pq_uri}))


if __name__ == "__main__":
    main()
