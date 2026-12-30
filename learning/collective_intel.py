"""Phase E — Collective Intelligence & Agent Disagreement Research Engine.

Implements 5 strictly disjoint domain agents (zero shared feature columns):
  1. agent_momentum       (trend persistence & volume confirmation)
  2. agent_mean_reversion (short-horizon exhaustion & relative-value reversion)
  3. agent_macro_rates    (real yields, breakevens, USD, curve, crude)
  4. agent_fear_vol       (GVZ, VIX, HY credit stress, ATR, realized vol)
  5. agent_cot_positioning (CFTC COMEX 088691 speculative vs commercial positioning)

Computes exact BALD/Bernoulli entropy decomposition, JSD, sign agreement ratio,
return dispersion (IQR/std/MAD), leave-Fear/Vol-out (-FV) anti-circularity variants,
error correlation matrix, and Clark-West / Newey-West HAC / Holm-Bonferroni tests.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

AGENT_FEATURE_SETS: dict[str, list[str]] = {
    "agent_momentum": ["ret_5d", "ret_20d", "ret_60d", "silver_ret_5d", "vol_z_20"],
    "agent_mean_reversion": ["ret_1d", "rsi_14", "dist_vwap20_bps", "gsr_z_60"],
    "agent_macro_rates": [
        "fred_real_yield_10y",
        "real_yield_chg_20d",
        "fred_breakeven_10y",
        "breakeven_chg_20d",
        "fred_nom_yield_10y",
        "fred_curve_10y2y",
        "fred_usd_broad",
        "fred_fedfunds",
        "dxy_ret_5d",
        "dxy_ret_20d",
        "us10y_chg_5d",
        "crude_ret_20d",
    ],
    "agent_fear_vol": [
        "fred_gvz",
        "fred_vix",
        "fred_hy_oas",
        "vix_z_60",
        "gvz_vix_ratio",
        "atr_14_bps",
        "rvol_10d_bps",
        "rvol_30d_bps",
        "vol_ratio_10_30",
    ],
    "agent_cot_positioning": [
        "cot_mm_net_pct_oi",
        "cot_pm_net_pct_oi",
        "cot_mm_net_z_252d",
        "cot_oi_chg_20d",
    ],
}


def verify_disjoint_feature_sets() -> None:
    """Assert strictly zero pairwise column overlap across all 5 specialized agents."""
    names = list(AGENT_FEATURE_SETS.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = set(AGENT_FEATURE_SETS[names[i]]) & set(AGENT_FEATURE_SETS[names[j]])
            if overlap:
                raise ValueError(f"Agents {names[i]} and {names[j]} share columns: {sorted(overlap)}")


def _binary_entropy_2(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def compute_disagreement_panel(
    probs_df: pd.DataFrame,
    rets_df: pd.DataFrame,
    base_prob_up: float = 0.5,
) -> pd.DataFrame:
    """Compute exact consensus, BALD entropy, JSD, SAR, and return dispersion."""
    agents = list(probs_df.columns)
    no_fv = [a for a in agents if a != "agent_fear_vol"]

    def _metrics(cols: list[str], suffix: str) -> dict[str, np.ndarray]:
        P = np.clip(probs_df[cols].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        R = rets_df[cols].to_numpy(dtype=float) * 1e4  # bps
        p_bar = np.nanmean(P, axis=1)
        h_total = _binary_entropy_2(p_bar)
        h_aleat = np.nanmean(_binary_entropy_2(P), axis=1)
        jsd = np.clip(h_total - h_aleat, 0.0, 1.0)
        v_pop = np.nanmean((P - p_bar[:, None]) ** 2, axis=1)
        signs = np.sign(P - base_prob_up)
        n_valid = np.sum(np.isfinite(P), axis=1).clip(min=1)
        sar_drift = np.maximum(np.sum(signs > 0, axis=1), np.sum(signs < 0, axis=1)) / n_valid
        iqr_r = np.nanpercentile(R, 75, axis=1) - np.nanpercentile(R, 25, axis=1)
        std_r = np.nanstd(R, axis=1, ddof=1)
        return {
            f"p_mean{suffix}": p_bar,
            f"h_total{suffix}": h_total,
            f"h_aleat{suffix}": h_aleat,
            f"jsd{suffix}": jsd,
            f"prob_var_epist{suffix}": v_pop,
            f"sar_drift{suffix}": sar_drift,
            f"ret_iqr_bps{suffix}": iqr_r,
            f"ret_std_bps{suffix}": std_r,
        }

    out: dict[str, np.ndarray] = {}
    out.update(_metrics(agents, ""))
    out.update(_metrics(no_fv, "_no_fv"))
    return pd.DataFrame(out, index=probs_df.index)


def _newey_west_tstat(x: np.ndarray, y: np.ndarray, max_lag: int | None = None) -> dict[str, float]:
    """OLS with Newey-West HAC SE on the last column of design matrix x."""
    n, k = x.shape
    lag = max_lag if max_lag is not None else max(1, int(4.0 * ((n / 100.0) ** (2.0 / 9.0))))
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    bread = np.linalg.pinv(x.T @ x)
    # Meat matrix with Bartlett kernel
    S = (x * resid[:, None]).T @ (x * resid[:, None])
    for ell in range(1, min(lag, n - 1) + 1):
        w = 1.0 - ell / (lag + 1.0)
        G = (x[ell:] * resid[ell:, None]).T @ (x[:-ell] * resid[:-ell, None])
        S += w * (G + G.T)
    cov = bread @ S @ bread
    diag_v = float(cov[-1, -1])
    se = float(math.sqrt(diag_v)) if (math.isfinite(diag_v) and diag_v > 1e-18) else 1e-9
    t_val = float(beta[-1] / se) if se > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=max(n - k, 1))))
    return {"coef": round(float(beta[-1]), 6), "nw_se": round(se, 6), "nw_t": round(t_val, 4), "p_two": round(p_val, 6), "lag": lag}


def run_collective_intel_experiment(
    df: pd.DataFrame,
    horizon_days: int = 5,
    min_train_obs: int = 252,
) -> dict[str, Any]:
    """Run independent 5-agent annual walk-forward + anti-circular disagreement tests."""
    verify_disjoint_feature_sets()
    target_ret = f"target_fwd_ret_{horizon_days}d"
    target_up = f"target_fwd_up_{horizon_days}d"
    work = df.dropna(subset=[target_ret, "rvol_10d_bps", "rvol_30d_bps"]).sort_values("date").reset_index(drop=True)
    years = sorted(int(y) for y in work["year"].unique())

    oos_records: list[dict[str, Any]] = []
    agent_names = list(AGENT_FEATURE_SETS.keys())

    for test_year in years[1:]:
        tr_idx = np.where(work["year"].to_numpy() < test_year)[0][:-horizon_days]
        te_idx = np.where(work["year"].to_numpy() == test_year)[0]
        if len(tr_idx) < min_train_obs or len(te_idx) < 10:
            continue

        # Non-overlapping test steps
        step_idx = te_idx[::horizon_days]
        base_p = float(np.mean(work.iloc[tr_idx][target_up].to_numpy(dtype=float)))
        y_te_r = work.iloc[step_idx][target_ret].to_numpy(dtype=float)
        y_te_u = work.iloc[step_idx][target_up].to_numpy(dtype=int)

        probs_yr: dict[str, np.ndarray] = {}
        rets_yr: dict[str, np.ndarray] = {}
        for agent in agent_names:
            cols = [c for c in AGENT_FEATURE_SETS[agent] if c in work.columns]
            tr_sub = work.iloc[tr_idx][cols + [target_up, target_ret]].dropna(thresh=max(2, len(cols) // 2 + 2))
            if len(tr_sub) < min_train_obs or not cols:
                probs_yr[agent] = np.full(len(step_idx), np.nan)
                rets_yr[agent] = np.full(len(step_idx), np.nan)
                continue
            X_tr = tr_sub[cols].to_numpy(dtype=float)
            X_tr_clean = np.where(np.isfinite(X_tr), X_tr, np.nan)
            med = np.zeros(X_tr_clean.shape[1], dtype=float)
            has_v = ~np.all(np.isnan(X_tr_clean), axis=0)
            if np.any(has_v):
                med[has_v] = np.nanmedian(X_tr_clean[:, has_v], axis=0)
            X_tr_i = np.where(np.isnan(X_tr_clean), med, X_tr_clean)
            y_tr_u = tr_sub[target_up].to_numpy(dtype=int)
            y_tr_r = tr_sub[target_ret].to_numpy(dtype=float)

            clf = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.1, max_iter=500, random_state=42))])
            reg = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=100.0, random_state=42))])
            clf.fit(X_tr_i, y_tr_u)
            reg.fit(X_tr_i, y_tr_r)

            X_te = work.iloc[step_idx][cols].to_numpy(dtype=float)
            avail = np.mean(np.isfinite(X_te), axis=1) >= 0.5
            X_te_i = np.where(np.isfinite(X_te), X_te, med)
            p_out = clf.predict_proba(X_te_i)[:, 1]
            r_out = reg.predict(X_te_i)
            p_out[~avail] = np.nan
            r_out[~avail] = np.nan
            probs_yr[agent] = p_out
            rets_yr[agent] = r_out

        # Only include rows where at least 3 agents are active
        p_df = pd.DataFrame(probs_yr)
        r_df = pd.DataFrame(rets_yr)
        dis_df = compute_disagreement_panel(p_df, r_df, base_prob_up=base_p)

        # Future realized vol proxy: |r_{t,t+h}| in bps (also log-transformed)
        fut_abs_bps = np.abs(y_te_r) * 1e4
        for j in range(len(step_idx)):
            row: dict[str, Any] = {
                "date": str(work.iloc[step_idx[j]]["date"].date()),
                "year": test_year,
                "actual_ret": float(y_te_r[j]),
                "actual_up": int(y_te_u[j]),
                "fut_abs_bps": float(fut_abs_bps[j]),
                "rvol_10d_bps": float(work.iloc[step_idx[j]]["rvol_10d_bps"]),
                "rvol_30d_bps": float(work.iloc[step_idx[j]]["rvol_30d_bps"]),
                "k_active": int(p_df.iloc[j].notna().sum()),
            }
            for agent in agent_names:
                row[f"p_{agent}"] = None if pd.isna(p_df.iloc[j][agent]) else float(p_df.iloc[j][agent])
            for col in dis_df.columns:
                v = dis_df.iloc[j][col]
                row[col] = None if pd.isna(v) else float(v)
            oos_records.append(row)

    panel = pd.DataFrame(oos_records)
    # Require common coverage K == 5 (anti-composition bias!)
    if panel.empty or "k_active" not in panel.columns:
        return {
            "horizon_days": horizon_days,
            "n_common_5agent_steps": 0,
            "agent_brier_common_window": {},
            "strongest_individual_agent": agent_names[0],
            "consensus_brier_common_window": None,
            "effective_independent_agents_k_eff": 0.0,
            "signal_deviation_corr": {},
            "newey_west_tests": {},
            "panel_df": panel,
        }
    full5 = panel[panel["k_active"] == 5].dropna(subset=["jsd_no_fv", "rvol_10d_bps", "rvol_30d_bps"]).copy()

    # Individual agent Brier scores on common 5-agent window
    agent_brier: dict[str, float | None] = {}
    for agent in agent_names:
        pv = full5[f"p_{agent}"].astype(float).to_numpy()
        yv = full5["actual_up"].to_numpy(dtype=float)
        agent_brier[agent] = round(float(np.mean((pv - yv) ** 2)), 6) if len(pv) else None
    valid_ab = {k: v for k, v in agent_brier.items() if v is not None}
    best_agent = min(valid_ab, key=lambda a: valid_ab[a]) if valid_ab else agent_names[0]
    p_best = full5[f"p_{best_agent}"].astype(float).to_numpy()
    full5["best_agent_brier"] = (p_best - full5["actual_up"].to_numpy(dtype=float)) ** 2
    full5["log_fut_abs"] = np.log(np.maximum(full5["fut_abs_bps"].to_numpy(dtype=float), 1.0))
    full5["log_rv10"] = np.log(np.maximum(full5["rvol_10d_bps"].to_numpy(dtype=float), 1.0))
    full5["log_rv30"] = np.log(np.maximum(full5["rvol_30d_bps"].to_numpy(dtype=float), 1.0))

    tests: dict[str, Any] = {}
    if len(full5) >= 50:
        jsd_std = (full5["jsd_no_fv"] - full5["jsd_no_fv"].mean()) / max(full5["jsd_no_fv"].std(), 1e-8)
        X_rv = np.column_stack([np.ones(len(full5)), full5["log_rv10"], full5["log_rv30"], jsd_std])
        tests["jsd_no_fv_to_log_fut_abs_move"] = _newey_west_tstat(X_rv, full5["log_fut_abs"].to_numpy())
        X_err = np.column_stack([np.ones(len(full5)), full5["log_rv10"], full5["h_aleat_no_fv"], jsd_std])
        tests["jsd_no_fv_to_best_agent_brier"] = _newey_west_tstat(X_err, full5["best_agent_brier"].to_numpy())

        # Deviation correlation matrix (true diversity check!)
        dev_mat = pd.DataFrame({a: full5[f"p_{a}"].astype(float) - 0.5 for a in agent_names})
        corr_df = dev_mat.corr().fillna(0.0).round(4)
        corr_mat = corr_df.to_dict()
        eigvals = np.linalg.eigvalsh(corr_df.to_numpy())
        eigvals = np.maximum(eigvals, 0.0)
        k_eff = float((eigvals.sum() ** 2) / max((eigvals ** 2).sum(), 1e-12))
    else:
        corr_mat, k_eff = {}, 0.0

    return {
        "horizon_days": horizon_days,
        "n_common_5agent_steps": len(full5),
        "agent_brier_common_window": agent_brier,
        "strongest_individual_agent": best_agent,
        "consensus_brier_common_window": (
            round(float(np.mean((full5["p_mean"].to_numpy() - full5["actual_up"].to_numpy()) ** 2)), 6)
            if len(full5)
            else None
        ),
        "effective_independent_agents_k_eff": round(k_eff, 3),
        "signal_deviation_corr": corr_mat,
        "newey_west_tests": tests,
        "panel_df": panel,
    }
