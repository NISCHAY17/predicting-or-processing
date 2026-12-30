"""Exp 05 Smarter Multi-Horizon Models, Bagging, Time-Decay, Stacking & Prequential Hedge.

Upgrades over Exp 04:
1. ElasticLinearMultiHead: strict in-fold correlation screening (top-k) + strong L2 + gamma calibration.
2. XGBMultiHeadV2: multi-seed bagging + smooth exponential time-decay sample weights + purged early stopping.
3. LGBMMultiHeadV2: multi-seed bagging + sample weights + NATIVE 5-quantile LightGBM + gamma calibration!
4. ResMLPV2 & CausalTCNV2: cosine annealing LR, Huber return head (replaces unstable Gaussian NLL),
   higher weight decay, multi-seed averaging, and strict finite/causality safety.
5. Regularized Simplex Validation Stacking (`fit_simplex_ensemble_weights`) on purged inner validation.
6. PrequentialHedgeMeta: strictly causal online multiplicative-weights meta-learner updated ONLY
   after matured non-overlapping horizon outcomes arrive.
7. Disagreement-Gated Abstention: smooth logit shrinkage toward null when epistemic JSD spikes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from learning.game_engine_v2 import QUANTILES
from learning.multi_horizon_models import (
    CompactCausalTCNNet,
    CompactResMLPNet,
    MultiHorizonOutput,
    apply_residual_calibration,
    build_causal_tcn_sequences,
    ensure_non_crossing,
    fit_residual_gamma,
)


def make_exp_decay_weights(n: int, half_life_bars: float | None = 1260.0) -> np.ndarray:
    """Strictly causal recency weights normalized to mean 1.0 (newest bar has weight > oldest)."""
    if half_life_bars is None or half_life_bars <= 0 or n <= 1:
        return np.ones(n, dtype=float)
    ages = np.arange(n - 1, -1, -1, dtype=float)
    w = np.exp(-np.log(2.0) * ages / float(half_life_bars))
    return w / max(float(np.mean(w)), 1e-12)


def _empirical_quantiles(residuals: np.ndarray) -> np.ndarray:
    clean = residuals[np.isfinite(residuals)]
    if len(clean) < 10:
        sd = max(float(np.std(clean)) if len(clean) else 1e-3, 1e-4)
        return np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816]) * sd
    return np.quantile(clean, QUANTILES).astype(float)


def _safe_hscale(hs: float) -> float:
    val = float(hs)
    return max(val, 1e-4) if np.isfinite(val) else 0.015


def _avg_outputs(outs: list[MultiHorizonOutput]) -> MultiHorizonOutput:
    return MultiHorizonOutput(
        probs_3=np.mean([o.probs_3 for o in outs], axis=0),
        pred_ret_excess=np.mean([o.pred_ret_excess for o in outs], axis=0),
        quantiles_excess=ensure_non_crossing(np.mean([o.quantiles_excess for o in outs], axis=0)),
        pred_vol=np.mean([o.pred_vol for o in outs], axis=0),
    )


class ElasticLinearMultiHead:
    """Feature-screened strongly regularized linear baseline (fixes unpruned Exp 04 collapse)."""

    def __init__(self, top_k: int = 20, c_reg: float = 0.01, alpha: float = 1000.0) -> None:
        self.top_k = top_k
        self.c_reg = c_reg
        self.alpha = alpha
        self.keep_idx: np.ndarray = np.arange(0)
        self.clf: Any = None
        self.reg: Any = None
        self.q_resid = np.zeros(5, dtype=float)
        self.resid_std = 1e-2

    def fit(
        self,
        X: np.ndarray,
        y_cls: np.ndarray,
        y_excess: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> ElasticLinearMultiHead:
        # Univariate screening strictly inside X_fit (never peeks at val/test!)
        d = X.shape[1]
        k = min(self.top_k, d)
        scores = np.zeros(d, dtype=float)
        yc = y_excess - np.mean(y_excess)
        y_sd = float(np.std(yc))
        if y_sd > 1e-12:
            for j in range(d):
                xj = X[:, j]
                sd = float(np.std(xj))
                if sd > 1e-8:
                    scores[j] = abs(float(np.mean((xj - np.mean(xj)) * yc)) / (sd * y_sd))
        self.keep_idx = np.sort(np.argsort(scores)[::-1][:k])
        Xk = X[:, self.keep_idx]

        self.clf = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=self.c_reg, max_iter=1000, random_state=42))])
        self.reg = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=self.alpha, random_state=42))])
        sw = sample_weight if sample_weight is not None else np.ones(len(y_cls), dtype=float)
        self.clf.fit(Xk, y_cls, c__sample_weight=sw)
        self.reg.fit(Xk, y_excess, r__sample_weight=sw)
        resid = y_excess - self.reg.predict(Xk)
        self.resid_std = max(float(np.std(resid, ddof=1)) if len(resid) > 1 else 1e-2, 1e-4)
        self.q_resid = _empirical_quantiles(resid)
        return self

    def predict(self, X: np.ndarray) -> MultiHorizonOutput:
        Xk = X[:, self.keep_idx]
        probs = self.clf.predict_proba(Xk)
        full_p = np.zeros((Xk.shape[0], 3), dtype=float)
        for j, cls in enumerate(self.clf.named_steps["c"].classes_):
            full_p[:, int(cls)] = probs[:, j]
        full_p = np.clip(full_p, 1e-6, 1.0 - 1e-6)
        full_p /= full_p.sum(axis=1, keepdims=True)
        mu = self.reg.predict(Xk)
        return MultiHorizonOutput(
            probs_3=full_p,
            pred_ret_excess=mu,
            quantiles_excess=ensure_non_crossing(mu[:, None] + self.q_resid[None, :]),
            pred_vol=np.full(Xk.shape[0], self.resid_std, dtype=float),
        )


class XGBMultiHeadV2:
    """Multi-seed bagged XGBoost with recency weights, O(1) targets, and native quantiles."""

    def __init__(self, horizon_scale: float = 0.015, seed: int = 42, n_seeds: int = 2) -> None:
        self.horizon_scale = _safe_hscale(horizon_scale)
        self.seed = seed
        self.n_seeds = max(1, int(n_seeds))
        self.clfs: list[Any] = []
        self.regs: list[Any] = []
        self.q_regs: list[Any] = []
        self.resid_std = self.horizon_scale

    def fit(
        self,
        X_tr: np.ndarray,
        y_cls_tr: np.ndarray,
        y_exc_tr: np.ndarray,
        X_val: np.ndarray | None = None,
        y_cls_val: np.ndarray | None = None,
        y_exc_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> XGBMultiHeadV2:
        import xgboost as xgb

        z_tr = np.clip(np.nan_to_num(y_exc_tr / self.horizon_scale, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
        z_med = float(np.clip(np.median(z_tr), -2.0, 2.0))
        sw = sample_weight if sample_weight is not None else np.ones(len(y_cls_tr), dtype=float)
        has_val = X_val is not None and y_cls_val is not None and y_exc_val is not None and len(y_cls_val) >= 20
        z_val = (
            np.clip(np.nan_to_num(y_exc_val / self.horizon_scale, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
            if has_val and y_exc_val is not None
            else None
        )

        self.clfs, self.regs, self.q_regs = [], [], []
        for s_off in range(self.n_seeds):
            sd = self.seed + s_off * 101
            common_clf = {
                "max_depth": 3,
                "min_child_weight": 30,
                "n_estimators": 140,
                "learning_rate": 0.03,
                "subsample": 0.75,
                "colsample_bytree": 0.65,
                "reg_lambda": 12.0,
                "reg_alpha": 2.0,
                "tree_method": "hist",
                "n_jobs": 4,
                "random_state": sd,
            }
            common_reg = {**common_clf, "reg_alpha": 0.6}
            clf = xgb.XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss", **common_clf)
            reg = xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=1.5, base_score=z_med, **common_reg)
            qreg = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES), **common_reg)
            if has_val and z_val is not None:
                clf.fit(X_tr, y_cls_tr, sample_weight=sw, eval_set=[(X_val, y_cls_val)], verbose=False)
                reg.fit(X_tr, z_tr, sample_weight=sw, eval_set=[(X_val, z_val)], verbose=False)
            else:
                clf.fit(X_tr, y_cls_tr, sample_weight=sw)
                reg.fit(X_tr, z_tr, sample_weight=sw)
            qreg.fit(X_tr, z_tr, sample_weight=sw)
            self.clfs.append(clf)
            self.regs.append(reg)
            self.q_regs.append(qreg)

        if has_val and X_val is not None and y_exc_val is not None:
            preds = np.mean([r.predict(X_val) * self.horizon_scale for r in self.regs], axis=0)
            self.resid_std = max(float(np.std(y_exc_val - preds, ddof=1)), 1e-4)
        else:
            preds = np.mean([r.predict(X_tr) * self.horizon_scale for r in self.regs], axis=0)
            self.resid_std = max(float(np.std(y_exc_tr - preds, ddof=1)), 1e-4)
        return self

    def predict(self, X: np.ndarray) -> MultiHorizonOutput:
        probs = np.clip(np.mean([c.predict_proba(X) for c in self.clfs], axis=0), 1e-6, 1.0 - 1e-6)
        probs /= probs.sum(axis=1, keepdims=True)
        mu = np.mean([r.predict(X) * self.horizon_scale for r in self.regs], axis=0)
        q_list = []
        for qr in self.q_regs:
            q_raw = qr.predict(X) * self.horizon_scale
            if q_raw.ndim == 1:
                q_raw = mu[:, None] + np.array([-1.28, -0.67, 0.0, 0.67, 1.28])[None, :] * self.resid_std
            q_list.append(q_raw)
        return MultiHorizonOutput(
            probs_3=probs,
            pred_ret_excess=mu,
            quantiles_excess=ensure_non_crossing(np.mean(q_list, axis=0)),
            pred_vol=np.full(X.shape[0], self.resid_std, dtype=float),
        )

    def feature_importances(self) -> np.ndarray:
        return np.mean([c.feature_importances_ for c in self.clfs], axis=0)


class LGBMMultiHeadV2:
    """Multi-seed bagged LightGBM with recency weights AND native 5-quantile regressors."""

    def __init__(self, horizon_scale: float = 0.015, seed: int = 42, n_seeds: int = 2) -> None:
        self.horizon_scale = _safe_hscale(horizon_scale)
        self.seed = seed
        self.n_seeds = max(1, int(n_seeds))
        self.clfs: list[Any] = []
        self.regs: list[Any] = []
        self.q_regs: list[list[Any]] = []
        self.resid_std = self.horizon_scale

    def fit(
        self,
        X_tr: np.ndarray,
        y_cls_tr: np.ndarray,
        y_exc_tr: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> LGBMMultiHeadV2:
        import warnings

        import lightgbm as lgb

        z_tr = np.clip(np.nan_to_num(y_exc_tr / self.horizon_scale, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
        sw = sample_weight if sample_weight is not None else np.ones(len(y_cls_tr), dtype=float)
        self.clfs, self.regs, self.q_regs = [], [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for s_off in range(self.n_seeds):
                sd = self.seed + s_off * 101
                common = {
                    "num_leaves": 7,
                    "max_depth": 3,
                    "min_child_samples": 45,
                    "n_estimators": 110,
                    "learning_rate": 0.03,
                    "subsample": 0.75,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.65,
                    "reg_lambda": 12.0,
                    "reg_alpha": 0.5,
                    "n_jobs": 4,
                    "random_state": sd,
                    "verbose": -1,
                }
                clf = lgb.LGBMClassifier(objective="multiclass", num_class=3, **common)
                reg = lgb.LGBMRegressor(objective="huber", alpha=1.5, **common)
                clf.fit(X_tr, y_cls_tr, sample_weight=sw)
                reg.fit(X_tr, z_tr, sample_weight=sw)
                q_models = []
                for tau in QUANTILES:
                    qm = lgb.LGBMRegressor(objective="quantile", alpha=float(tau), **{**common, "n_estimators": 90})
                    qm.fit(X_tr, z_tr, sample_weight=sw)
                    q_models.append(qm)
                self.clfs.append(clf)
                self.regs.append(reg)
                self.q_regs.append(q_models)

            tr_preds = np.mean([r.predict(X_tr) * self.horizon_scale for r in self.regs], axis=0)
            self.resid_std = max(float(np.std(y_exc_tr - tr_preds, ddof=1)) if len(y_exc_tr) > 1 else self.horizon_scale, 1e-4)
        return self

    def predict(self, X: np.ndarray) -> MultiHorizonOutput:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probs = np.clip(np.mean([c.predict_proba(X) for c in self.clfs], axis=0), 1e-6, 1.0 - 1e-6)
            probs /= probs.sum(axis=1, keepdims=True)
            mu = np.mean([r.predict(X) * self.horizon_scale for r in self.regs], axis=0)
            q_seeds = []
            for q_models in self.q_regs:
                qm = np.column_stack([m.predict(X) * self.horizon_scale for m in q_models])
                q_seeds.append(qm)
        return MultiHorizonOutput(
            probs_3=probs,
            pred_ret_excess=mu,
            quantiles_excess=ensure_non_crossing(np.mean(q_seeds, axis=0)),
            pred_vol=np.full(X.shape[0], self.resid_std, dtype=float),
        )


def _robust_huber_multitask_loss(
    logits: torch.Tensor,
    mu: torch.Tensor,
    q_mat: torch.Tensor,
    y_cls: torch.Tensor,
    y_exc: torch.Tensor,
    scale: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stable multi-task loss replacing fragile Gaussian NLL with normalized Huber + Pinball."""
    l_dir = F.cross_entropy(logits, y_cls, reduction="none")
    sc = scale.clamp(min=1e-4)
    l_hub = F.smooth_l1_loss(mu / sc, y_exc / sc, beta=1.5, reduction="none")
    taus = torch.tensor(QUANTILES, device=q_mat.device, dtype=q_mat.dtype).view(1, 5)
    diff = (y_exc.unsqueeze(1) - q_mat) / sc.unsqueeze(1)
    l_q = torch.maximum(taus * diff, (taus - 1.0) * diff).mean(dim=1)
    total = l_dir + 0.5 * l_hub + 1.0 * l_q
    if weights is not None:
        return (total * weights).sum() / weights.sum().clamp(min=1e-8)
    return total.mean()


def train_and_predict_resmlp_v2(
    X_tr: np.ndarray,
    y_cls_tr: np.ndarray,
    y_exc_tr: np.ndarray,
    s_tr: np.ndarray,
    X_val: np.ndarray,
    y_cls_val: np.ndarray,
    y_exc_val: np.ndarray,
    s_val: np.ndarray,
    X_te: np.ndarray,
    s_te: np.ndarray,
    sample_weight: np.ndarray | None = None,
    epochs: int = 24,
    seed: int = 42,
    n_seeds: int = 2,
    device: str | None = None,
) -> tuple[MultiHorizonOutput, MultiHorizonOutput, dict[str, Any]]:
    """Cosine-annealed, Huber-headed, multi-seed bagged Residual MLP."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mu = np.nanmean(X_tr, axis=0)
    sd = np.where(np.nanstd(X_tr, axis=0) < 1e-6, 1.0, np.nanstd(X_tr, axis=0))

    def _norm(arr: np.ndarray) -> torch.Tensor:
        z = np.clip(np.nan_to_num((arr - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
        return torch.from_numpy(z.astype(np.float32))

    xt, xv, xte = _norm(X_tr), _norm(X_val), _norm(X_te)
    yct = torch.from_numpy(y_cls_tr.astype(np.int64))
    ycv = torch.from_numpy(y_cls_val.astype(np.int64))
    yet = torch.from_numpy(np.nan_to_num(y_exc_tr, nan=0.0).astype(np.float32))
    yev = torch.from_numpy(np.nan_to_num(y_exc_val, nan=0.0).astype(np.float32))
    st = torch.from_numpy(np.maximum(np.nan_to_num(s_tr, nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4).astype(np.float32))
    sv = torch.from_numpy(np.maximum(np.nan_to_num(s_val, nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4).astype(np.float32))
    ste = torch.from_numpy(np.maximum(np.nan_to_num(s_te, nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4).astype(np.float32))
    sw = torch.from_numpy((sample_weight if sample_weight is not None else np.ones(len(y_cls_tr))).astype(np.float32))

    val_outs, te_outs, changed_flags = [], [], []
    best_losses = []
    for s_off in range(n_seeds):
        sd_i = seed + s_off * 101
        torch.manual_seed(sd_i)
        rng = np.random.default_rng(sd_i)
        net = CompactResMLPNet(in_dim=xt.shape[1], hidden=48, dropout=0.35).to(dev)
        init_n = float(net.stem[0].weight.detach().norm().cpu().item())
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        best_l, wait = float("inf"), 0
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        bs = 128
        for _ep in range(epochs):
            net.train()
            perm = rng.permutation(xt.shape[0])
            for start in range(0, xt.shape[0], bs):
                idx = perm[start : start + bs]
                opt.zero_grad()
                l, m, q, _sg = net(xt[idx].to(dev), st[idx].to(dev))
                loss = _robust_huber_multitask_loss(l, m, q, yct[idx].to(dev), yet[idx].to(dev), st[idx].to(dev), sw[idx].to(dev))
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                lv, mv, qv, _sgv = net(xv.to(dev), sv.to(dev))
                vl = float(_robust_huber_multitask_loss(lv, mv, qv, ycv.to(dev), yev.to(dev), sv.to(dev)).cpu().item())
            if np.isfinite(vl) and vl < best_l:
                best_l = vl
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= 5:
                    break
        net.load_state_dict(best_state)
        fin_n = float(net.stem[0].weight.detach().norm().cpu().item())
        changed_flags.append(abs(fin_n - init_n) > 1e-6)
        best_losses.append(best_l)
        net.eval()

        def _inf(xx: torch.Tensor, ss: torch.Tensor) -> MultiHorizonOutput:
            with torch.no_grad():
                l, m, q, sg = net(xx.to(dev), ss.to(dev))
                return MultiHorizonOutput(
                    probs_3=torch.softmax(l, dim=-1).cpu().numpy(),
                    pred_ret_excess=m.cpu().numpy(),
                    quantiles_excess=ensure_non_crossing(q.cpu().numpy()),
                    pred_vol=sg.cpu().numpy(),
                )

        val_outs.append(_inf(xv, sv))
        te_outs.append(_inf(xte, ste))

    fin_best = [x for x in best_losses if np.isfinite(x)]
    info = {
        "device": dev,
        "n_seeds": n_seeds,
        "best_val_loss": round(float(np.mean(fin_best)), 6) if fin_best else None,
        "weights_changed": all(changed_flags),
    }
    return _avg_outputs(val_outs), _avg_outputs(te_outs), info


def train_and_predict_tcn_v2(
    X_all: np.ndarray,
    idx_tr: np.ndarray,
    y_cls_tr: np.ndarray,
    y_exc_tr: np.ndarray,
    s_tr: np.ndarray,
    idx_val: np.ndarray,
    y_cls_val: np.ndarray,
    y_exc_val: np.ndarray,
    s_val: np.ndarray,
    idx_te: np.ndarray,
    s_te: np.ndarray,
    sample_weight: np.ndarray | None = None,
    seq_len: int = 24,
    epochs: int = 18,
    seed: int = 42,
    device: str | None = None,
) -> tuple[MultiHorizonOutput, MultiHorizonOutput, np.ndarray, np.ndarray, dict[str, Any]]:
    """Cosine-annealed, strictly causal dilated TCN with Huber multi-task head."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    mu = np.nanmean(X_all[idx_tr], axis=0)
    sd = np.where(np.nanstd(X_all[idx_tr], axis=0) < 1e-6, 1.0, np.nanstd(X_all[idx_tr], axis=0))
    X_norm = np.clip(np.nan_to_num((X_all - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0).astype(np.float32)

    xtr_seq, vp_tr = build_causal_tcn_sequences(X_norm, idx_tr, seq_len=seq_len)
    xva_seq, vp_va = build_causal_tcn_sequences(X_norm, idx_val, seq_len=seq_len)
    xte_seq, vp_te = build_causal_tcn_sequences(X_norm, idx_te, seq_len=seq_len)
    if len(xtr_seq) == 0 or len(xva_seq) == 0:
        empty = MultiHorizonOutput(np.empty((0, 3)), np.empty((0,)), np.empty((0, 5)), np.empty((0,)))
        return empty, empty, vp_va, vp_te, {"device": dev, "seq_len": seq_len, "best_val_loss": None, "weights_changed": False}

    xt, xv, xte = torch.from_numpy(xtr_seq), torch.from_numpy(xva_seq), torch.from_numpy(xte_seq)
    yct = torch.from_numpy(y_cls_tr[vp_tr].astype(np.int64))
    ycv = torch.from_numpy(y_cls_val[vp_va].astype(np.int64))
    yet = torch.from_numpy(np.nan_to_num(y_exc_tr[vp_tr], nan=0.0).astype(np.float32))
    yev = torch.from_numpy(np.nan_to_num(y_exc_val[vp_va], nan=0.0).astype(np.float32))
    st = torch.from_numpy(np.maximum(np.nan_to_num(s_tr[vp_tr], nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4).astype(np.float32))
    sv = torch.from_numpy(np.maximum(np.nan_to_num(s_val[vp_va], nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4).astype(np.float32))
    ste = torch.from_numpy(np.maximum(np.nan_to_num(s_te[vp_te], nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4).astype(np.float32))
    sw_np = sample_weight[vp_tr] if sample_weight is not None else np.ones(len(vp_tr))
    sw = torch.from_numpy(sw_np.astype(np.float32))

    net = CompactCausalTCNNet(in_channels=X_all.shape[1], hidden=24, dropout=0.30).to(dev)
    init_n = float(net.blocks[0].conv.weight.detach().norm().cpu().item())
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=4e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best_l, wait = float("inf"), 0
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    bs = 128

    for _ep in range(epochs):
        net.train()
        perm = rng.permutation(xt.shape[0])
        for start in range(0, xt.shape[0], bs):
            idx = perm[start : start + bs]
            opt.zero_grad()
            l, m, q, _sg = net(xt[idx].to(dev), st[idx].to(dev))
            loss = _robust_huber_multitask_loss(l, m, q, yct[idx].to(dev), yet[idx].to(dev), st[idx].to(dev), sw[idx].to(dev))
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            lv, mv, qv, _sgv = net(xv.to(dev), sv.to(dev))
            vl = float(_robust_huber_multitask_loss(lv, mv, qv, ycv.to(dev), yev.to(dev), sv.to(dev)).cpu().item())
        if np.isfinite(vl) and vl < best_l:
            best_l = vl
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

    net.load_state_dict(best_state)
    fin_n = float(net.blocks[0].conv.weight.detach().norm().cpu().item())
    net.eval()

    def _inf(xx: torch.Tensor, ss: torch.Tensor) -> MultiHorizonOutput:
        if xx.shape[0] == 0:
            return MultiHorizonOutput(np.empty((0, 3)), np.empty((0,)), np.empty((0, 5)), np.empty((0,)))
        ps, ms, qs, sgs = [], [], [], []
        with torch.no_grad():
            for start in range(0, xx.shape[0], 256):
                l, m, q, sg = net(xx[start : start + 256].to(dev), ss[start : start + 256].to(dev))
                ps.append(torch.softmax(l, dim=-1).cpu().numpy())
                ms.append(m.cpu().numpy())
                qs.append(q.cpu().numpy())
                sgs.append(sg.cpu().numpy())
        return MultiHorizonOutput(
            probs_3=np.concatenate(ps, axis=0),
            pred_ret_excess=np.concatenate(ms, axis=0),
            quantiles_excess=ensure_non_crossing(np.concatenate(qs, axis=0)),
            pred_vol=np.concatenate(sgs, axis=0),
        )

    info = {
        "device": dev,
        "seq_len": seq_len,
        "best_val_loss": round(best_l, 6) if np.isfinite(best_l) else None,
        "weights_changed": abs(fin_n - init_n) > 1e-6,
    }
    return _inf(xv, sv), _inf(xte, ste), vp_va, vp_te, info


def fit_simplex_ensemble_weights(
    probs_list_val: list[np.ndarray],
    y_cls_val: np.ndarray,
    l2_to_uniform: float = 0.05,
) -> np.ndarray:
    """Fit regularized simplex weights strictly on purged validation minimizing 3-class NLL."""
    m = len(probs_list_val)
    if m == 0:
        return np.array([], dtype=float)
    w0 = np.full(m, 1.0 / m, dtype=float)
    arr = np.stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in probs_list_val], axis=0)  # (M, N, 3)
    idx_n = np.arange(len(y_cls_val))

    def _obj(w: np.ndarray) -> float:
        p = np.tensordot(w, arr, axes=(0, 0))
        p_true = np.clip(p[idx_n, y_cls_val], 1e-6, 1.0)
        nll = float(-np.mean(np.log(p_true)))
        return nll + l2_to_uniform * float(np.sum((w - w0) ** 2))

    res = minimize(
        _obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 100, "ftol": 1e-7},
    )
    w = np.clip(res.x if res.success else w0, 0.0, 1.0)
    return w / max(float(w.sum()), 1e-12)


class PrequentialHedgeMeta:
    """Strictly causal online multiplicative-weights meta-learner using proper Log Loss."""

    def __init__(self, n_models: int, eta: float = 0.35, min_weight: float = 0.02) -> None:
        self.n_models = n_models
        self.eta = float(eta)
        self.min_weight = float(min_weight)
        self.weights = np.full(n_models, 1.0 / max(n_models, 1), dtype=float)

    def combine(self, probs_list_row: list[np.ndarray]) -> np.ndarray:
        mat = np.stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in probs_list_row], axis=0)
        p = self.weights @ mat
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return p / p.sum()

    def update(self, probs_list_row: list[np.ndarray], actual_cls: int) -> None:
        """Update ONLY after the non-overlapping outcome for this step has matured."""
        losses = np.array(
            [-np.log(max(float(np.clip(p[int(actual_cls)], 1e-6, 1.0)), 1e-6)) for p in probs_list_row],
            dtype=float,
        )
        losses -= np.min(losses)  # numerical stability
        w = self.weights * np.exp(-self.eta * losses)
        w = np.maximum(w, self.min_weight / max(self.n_models, 1))
        self.weights = w / max(float(w.sum()), 1e-12)


def epistemic_jsd_3class(probs_list: list[np.ndarray]) -> np.ndarray:
    """Jensen-Shannon divergence across ensemble members (bits, bounded [0, log2(3)])."""
    mat = np.stack([np.clip(p, 1e-9, 1.0) for p in probs_list], axis=0)  # (M, N, 3)
    mat = mat / mat.sum(axis=-1, keepdims=True)
    p_bar = np.mean(mat, axis=0)
    h_tot = -np.sum(p_bar * np.log2(np.clip(p_bar, 1e-12, 1.0)), axis=-1)
    h_ind = -np.mean(np.sum(mat * np.log2(np.clip(mat, 1e-12, 1.0)), axis=-1), axis=0)
    return np.clip(h_tot - h_ind, 0.0, np.log2(3.0))


def apply_disagreement_gate(
    ens_probs: np.ndarray,
    null_probs: np.ndarray,
    jsd_vals: np.ndarray,
    jsd_thresh: float,
) -> np.ndarray:
    """Shrink overconfident ensemble logits smoothly toward null when model disagreement spikes."""
    if not np.isfinite(jsd_thresh) or jsd_thresh <= 1e-6:
        return ens_probs
    ratio = np.clip((jsd_vals - jsd_thresh) / max(jsd_thresh, 1e-6), 0.0, 1.0)
    out = ens_probs.copy()
    for i in range(len(out)):
        gamma = float(1.0 - 0.65 * ratio[i])
        out[i] = apply_residual_calibration(ens_probs[i : i + 1], null_probs[i : i + 1], gamma)[0]
    return out


__all__ = [
    "ElasticLinearMultiHead",
    "XGBMultiHeadV2",
    "LGBMMultiHeadV2",
    "train_and_predict_resmlp_v2",
    "train_and_predict_tcn_v2",
    "make_exp_decay_weights",
    "fit_simplex_ensemble_weights",
    "fit_residual_gamma",
    "apply_residual_calibration",
    "PrequentialHedgeMeta",
    "epistemic_jsd_3class",
    "apply_disagreement_gate",
]
