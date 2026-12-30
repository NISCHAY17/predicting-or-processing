"""Exp 06 Advanced Probabilistic Forecasting Components (HAR-RV, CQR, CatBoost, PatchTST, Dirichlet, Soft MoE).

Implements every P1–P3 upgrade recommended by the Exp 06 Quant Architect:
1. HARVolForecaster: strictly in-fold Ridge HAR-RV predicting h-day forward log volatility.
2. apply_cqr_calibration: Split-Conformalized Quantile Regression (Romano et al. 2019) on purged D_val.
3. CatBoostMultiHead: oblivious-tree MultiClass + Huber + native MultiQuantile (1 fit, low variance!).
4. PriorAnchoredDirichletCal: regularized 6-param diagonal Dirichlet recalibration around null prior.
5. DiscountedPrequentialHedge: forgetting factor zeta=0.985 multiplicative-weights meta-learner.
6. TwoRegimeSoftMoE: volatility/decoupling-conditioned smooth mixture of experts on purged D_val.
7. CompactPatchTSTNet: multi-task patch-transformer temporal baseline (`d_model=32, n_heads=2, patch=5`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from learning.game_engine_v2 import QUANTILES
from learning.multi_horizon_models import MultiHorizonOutput, _MultiTaskHead, ensure_non_crossing
from learning.smarter_models import _robust_huber_multitask_loss, _safe_hscale


class HARVolForecaster:
    """Strictly causal Corsi (2009) HAR-RV volatility forecaster fit only on `fit_idx`."""

    def __init__(self, alpha: float = 20.0) -> None:
        self.alpha = alpha
        self.model: Any = None
        self.col_medians: np.ndarray = np.array([])
        self.fallback_log_rv = math.log(1e-4)

    def fit(self, X_har: np.ndarray, target_fwd_log_rv: np.ndarray) -> HARVolForecaster:
        Xc = np.where(np.isfinite(X_har), X_har, np.nan)
        med = np.full(Xc.shape[1], 0.0, dtype=float)
        has_v = ~np.all(np.isnan(Xc), axis=0)
        if np.any(has_v):
            med[has_v] = np.nanmedian(Xc[:, has_v], axis=0)
        self.col_medians = med
        mask = np.isfinite(target_fwd_log_rv) & np.any(np.isfinite(Xc), axis=1)
        if int(mask.sum()) < 50:
            fin = target_fwd_log_rv[np.isfinite(target_fwd_log_rv)]
            self.fallback_log_rv = float(np.median(fin)) if len(fin) else math.log(1e-4)
            self.model = None
            return self
        self.fallback_log_rv = float(np.median(target_fwd_log_rv[mask]))
        Xi = np.where(np.isnan(Xc[mask]), med, Xc[mask])
        self.model = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=self.alpha, random_state=42))])
        self.model.fit(Xi, target_fwd_log_rv[mask])
        return self

    def predict_sigma(self, X_har: np.ndarray, horizon_days: int) -> np.ndarray:
        if self.model is None or len(self.col_medians) != X_har.shape[1]:
            return np.full(X_har.shape[0], math.sqrt(horizon_days * math.exp(self.fallback_log_rv)), dtype=float)
        Xc = np.where(np.isfinite(X_har), X_har, np.nan)
        Xi = np.where(np.isnan(Xc), self.col_medians, Xc)
        log_rv = np.clip(self.model.predict(Xi), -11.5, -3.0)
        return np.clip(np.sqrt(float(horizon_days) * np.exp(log_rv)), 1e-4, 0.25)


def fit_return_shrinkage_alpha(
    mu_val: np.ndarray,
    null_mu_val: np.ndarray,
    y_val: np.ndarray,
    sigma_val: np.ndarray,
    delta: float = 1.5,
) -> float:
    """Grid-search Huber-optimal return shrinkage alpha in [0, 1] on purged `D_val`.

    Directly fixes Exp 05's negative `huber_skill` where raw point-return forecasts were
    over-dispersed relative to the trailing drift null.
    """
    sig = np.maximum(np.nan_to_num(sigma_val, nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4)
    yv = np.nan_to_num(y_val, nan=0.0) / sig
    mv = np.nan_to_num(mu_val, nan=0.0) / sig
    nv = np.nan_to_num(null_mu_val, nan=0.0) / sig
    best_a, best_l = 0.0, float("inf")
    for a in np.linspace(0.0, 1.0, 21):
        pred = nv + float(a) * (mv - nv)
        err = np.abs(yv - pred)
        loss = float(np.mean(np.where(err <= delta, 0.5 * err * err, delta * (err - 0.5 * delta))))
        if np.isfinite(loss) and loss < best_l:
            best_l, best_a = loss, float(a)
    return best_a


def fit_cqr_offsets(
    q_val: np.ndarray,
    y_val: np.ndarray,
    sigma_val: np.ndarray,
) -> dict[str, float]:
    """Fit Split-Conformalized Quantile Regression offsets strictly on purged `D_val`."""
    sig = np.maximum(np.nan_to_num(sigma_val, nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4)
    n = len(y_val)
    if n < 20:
        return {"q_pad_80": 0.0, "q_pad_50": 0.0, "med_shift": 0.0}

    def _conf_q(lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
        e = np.maximum((lo - y_val) / sig, (y_val - hi) / sig)
        e = e[np.isfinite(e)]
        if len(e) == 0:
            return 0.0
        level = min(1.0, max(0.0, (1.0 - alpha) * (1.0 + 1.0 / len(e))))
        return float(np.clip(np.quantile(e, level), -1.0, 2.5))

    pad80 = _conf_q(q_val[:, 0], q_val[:, 4], alpha=0.20)
    pad50 = _conf_q(q_val[:, 1], q_val[:, 3], alpha=0.50)
    med_res = (y_val - q_val[:, 2]) / sig
    med_res = med_res[np.isfinite(med_res)]
    m_shift = float(np.clip(np.median(med_res), -0.5, 0.5)) if len(med_res) else 0.0
    return {"q_pad_80": pad80, "q_pad_50": pad50, "med_shift": m_shift}


def apply_cqr_calibration(
    q_mat: np.ndarray,
    sigma_h: np.ndarray,
    offsets: dict[str, float],
) -> np.ndarray:
    """Apply conformal quantile padding + median recentering, guaranteeing monotonicity."""
    sig = np.maximum(np.nan_to_num(sigma_h, nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4)
    out = q_mat.copy().astype(float)
    out[:, 0] -= offsets["q_pad_80"] * sig
    out[:, 4] += offsets["q_pad_80"] * sig
    out[:, 1] -= offsets["q_pad_50"] * sig
    out[:, 3] += offsets["q_pad_50"] * sig
    out[:, 2] += offsets["med_shift"] * sig
    return ensure_non_crossing(out)


class CatBoostMultiHead:
    """Oblivious-tree CatBoost with MultiClass + Huber + native joint MultiQuantile."""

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
        sample_weight: np.ndarray | None = None,
    ) -> CatBoostMultiHead:
        from catboost import CatBoostClassifier, CatBoostRegressor

        z_tr = np.clip(np.nan_to_num(y_exc_tr / self.horizon_scale, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
        sw = sample_weight if sample_weight is not None else np.ones(len(y_cls_tr), dtype=float)
        q_str = ",".join(f"{q:.2f}" for q in QUANTILES)
        self.clfs, self.regs, self.q_regs = [], [], []
        for s_off in range(self.n_seeds):
            sd = self.seed + s_off * 101
            common = {
                "iterations": 220,
                "depth": 4,
                "learning_rate": 0.035,
                "l2_leaf_reg": 15.0,
                "random_seed": sd,
                "thread_count": 4,
                "verbose": 0,
                "allow_writing_files": False,
            }
            clf = CatBoostClassifier(loss_function="MultiClass", **common)
            reg = CatBoostRegressor(loss_function="Huber:delta=1.5", **common)
            qreg = CatBoostRegressor(loss_function=f"MultiQuantile:alpha={q_str}", **{**common, "iterations": 180})
            clf.fit(X_tr, y_cls_tr, sample_weight=sw)
            reg.fit(X_tr, z_tr, sample_weight=sw)
            qreg.fit(X_tr, z_tr, sample_weight=sw)
            self.clfs.append(clf)
            self.regs.append(reg)
            self.q_regs.append(qreg)

        preds = np.mean([r.predict(X_tr) * self.horizon_scale for r in self.regs], axis=0)
        self.resid_std = max(float(np.std(y_exc_tr - preds, ddof=1)) if len(y_exc_tr) > 1 else self.horizon_scale, 1e-4)
        return self

    def predict(self, X: np.ndarray) -> MultiHorizonOutput:
        probs = np.clip(np.mean([c.predict_proba(X) for c in self.clfs], axis=0), 1e-6, 1.0 - 1e-6)
        probs /= probs.sum(axis=1, keepdims=True)
        mu = np.mean([r.predict(X) * self.horizon_scale for r in self.regs], axis=0)
        qs = np.mean([np.asarray(qr.predict(X)) * self.horizon_scale for qr in self.q_regs], axis=0)
        return MultiHorizonOutput(
            probs_3=probs,
            pred_ret_excess=mu,
            quantiles_excess=ensure_non_crossing(qs),
            pred_vol=np.full(X.shape[0], self.resid_std, dtype=float),
        )


def fit_dirichlet_diagonal_cal(
    raw_probs_val: np.ndarray,
    null_probs_val: np.ndarray,
    y_cls_val: np.ndarray,
    l2_penalty: float = 0.08,
) -> dict[str, np.ndarray]:
    """Fit 6-parameter prior-anchored diagonal Dirichlet calibrator on purged `D_val`.

    z' = ln p_null + diag(gamma) * (ln p - ln p_null) + b
    """
    eps = 1e-6
    lr = np.log(np.clip(np.nan_to_num(raw_probs_val, nan=1.0 / 3.0), eps, 1.0 - eps))
    ln = np.log(np.clip(np.nan_to_num(null_probs_val, nan=1.0 / 3.0), eps, 1.0 - eps))
    delta = lr - ln
    n = len(y_cls_val)
    idx_n = np.arange(n)

    def _obj(theta: np.ndarray) -> float:
        gamma = theta[:3]
        b = theta[3:]
        z = ln + delta * gamma[None, :] + b[None, :]
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(axis=1, keepdims=True)
        nll = float(-np.mean(np.log(np.clip(p[idx_n, y_cls_val], eps, 1.0))))
        g_bar = float(np.mean(gamma))
        reg = l2_penalty * (float(np.sum((gamma - g_bar) ** 2)) + float(np.sum(b ** 2)) + 0.05 * float(np.sum(gamma ** 2)))
        return nll + reg

    res = minimize(_obj, np.array([0.2, 0.2, 0.2, 0.0, 0.0, 0.0]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 3 + [(-0.5, 0.5)] * 3)
    th = res.x if res.success else np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return {"gamma": th[:3].copy(), "b": th[3:].copy()}


def apply_dirichlet_diagonal_cal(
    raw_probs: np.ndarray,
    null_probs: np.ndarray,
    params: dict[str, np.ndarray],
) -> np.ndarray:
    eps = 1e-6
    lr = np.log(np.clip(np.nan_to_num(raw_probs, nan=1.0 / 3.0), eps, 1.0 - eps))
    ln = np.log(np.clip(np.nan_to_num(null_probs, nan=1.0 / 3.0), eps, 1.0 - eps))
    z = ln + (lr - ln) * params["gamma"][None, :] + params["b"][None, :]
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class DiscountedPrequentialHedge:
    """Discounted online Hedge (`w <- w^zeta * exp(-eta * NLL)`) updated only after maturity."""

    def __init__(self, n_models: int, eta: float = 0.35, zeta: float = 0.985, min_weight: float = 0.02) -> None:
        self.n_models = n_models
        self.eta = float(eta)
        self.zeta = float(zeta)
        self.min_weight = float(min_weight)
        self.weights = np.full(n_models, 1.0 / max(n_models, 1), dtype=float)

    def combine(self, probs_list_row: list[np.ndarray]) -> np.ndarray:
        mat = np.stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in probs_list_row], axis=0)
        p = self.weights @ mat
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return p / p.sum()

    def update(self, probs_list_row: list[np.ndarray], actual_cls: int) -> None:
        losses = np.array([-math.log(max(float(np.clip(p[int(actual_cls)], 1e-6, 1.0)), 1e-6)) for p in probs_list_row], dtype=float)
        losses -= np.min(losses)
        w = (np.maximum(self.weights, 1e-12) ** self.zeta) * np.exp(-self.eta * losses)
        w = np.maximum(w, self.min_weight / max(self.n_models, 1))
        self.weights = w / max(float(w.sum()), 1e-12)


class TwoRegimeSoftMoE:
    """Smooth 2-regime Mixture-of-Experts gated by standardized ex-ante vol & decoupling correlation."""

    def __init__(self, l2_to_static: float = 0.12) -> None:
        self.l2_to_static = l2_to_static
        self.w_lo = np.array([])
        self.w_hi = np.array([])
        self.gate_mu = np.zeros(2)
        self.gate_sd = np.ones(2)
        self.a = np.zeros(3)

    def fit(
        self,
        probs_list_val: list[np.ndarray],
        gate_feats_val: np.ndarray,
        y_cls_val: np.ndarray,
        w_static: np.ndarray,
    ) -> TwoRegimeSoftMoE:
        m = len(probs_list_val)
        n = len(y_cls_val)
        if n < 60 or m == 0:
            self.w_lo = w_static.copy()
            self.w_hi = w_static.copy()
            return self
        gf = np.nan_to_num(gate_feats_val, nan=0.0, posinf=0.0, neginf=0.0)
        self.gate_mu = np.mean(gf, axis=0)
        self.gate_sd = np.where(np.std(gf, axis=0) < 1e-6, 1.0, np.std(gf, axis=0))
        Z = np.clip((gf - self.gate_mu) / self.gate_sd, -3.0, 3.0)
        arr = np.stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in probs_list_val], axis=0)  # (M, N, 3)
        idx_n = np.arange(n)

        def _softmax(v: np.ndarray) -> np.ndarray:
            vc = v - np.max(v)
            e = np.exp(vc)
            return e / np.sum(e)

        def _obj(theta: np.ndarray) -> float:
            w_lo = _softmax(theta[:m])
            w_hi = _softmax(theta[m : 2 * m])
            a = theta[2 * m :]
            logits = np.clip(a[0] + Z @ a[1:], -6.0, 6.0)
            g = 1.0 / (1.0 + np.exp(-logits))  # (N,)
            p_lo = np.tensordot(w_lo, arr, axes=(0, 0))
            p_hi = np.tensordot(w_hi, arr, axes=(0, 0))
            p = (1.0 - g[:, None]) * p_lo + g[:, None] * p_hi
            nll = float(-np.mean(np.log(np.clip(p[idx_n, y_cls_val], 1e-6, 1.0))))
            reg = self.l2_to_static * (float(np.sum((w_lo - w_static) ** 2)) + float(np.sum((w_hi - w_static) ** 2))) + 0.02 * float(np.sum(a ** 2))
            return nll + reg

        init_logits = np.log(np.clip(w_static, 1e-4, 1.0))
        theta0 = np.concatenate([init_logits, init_logits, np.zeros(3)])
        res = minimize(_obj, theta0, method="L-BFGS-B", options={"maxiter": 80})
        th = res.x if res.success else theta0
        self.w_lo = _softmax(th[:m])
        self.w_hi = _softmax(th[m : 2 * m])
        self.a = th[2 * m :]
        return self

    def predict(self, probs_list_te: list[np.ndarray], gate_feats_te: np.ndarray) -> np.ndarray:
        arr = np.stack([np.clip(p, 1e-6, 1.0 - 1e-6) for p in probs_list_te], axis=0)
        gf = np.nan_to_num(gate_feats_te, nan=0.0, posinf=0.0, neginf=0.0)
        Z = np.clip((gf - self.gate_mu) / self.gate_sd, -3.0, 3.0)
        logits = np.clip(self.a[0] + Z @ self.a[1:], -6.0, 6.0)
        g = 1.0 / (1.0 + np.exp(-logits))
        p_lo = np.tensordot(self.w_lo, arr, axes=(0, 0))
        p_hi = np.tensordot(self.w_hi, arr, axes=(0, 0))
        p = (1.0 - g[:, None]) * p_lo + g[:, None] * p_hi
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return p / p.sum(axis=1, keepdims=True)

    def predict_scalar(self, mats_list_te: list[np.ndarray], gate_feats_te: np.ndarray) -> np.ndarray:
        arr = np.stack([np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0) for m in mats_list_te], axis=0)
        gf = np.nan_to_num(gate_feats_te, nan=0.0, posinf=0.0, neginf=0.0)
        Z = np.clip((gf - self.gate_mu) / self.gate_sd, -3.0, 3.0)
        logits = np.clip(self.a[0] + Z @ self.a[1:], -6.0, 6.0)
        g = 1.0 / (1.0 + np.exp(-logits))
        if arr.ndim == 2:
            lo = np.tensordot(self.w_lo, arr, axes=(0, 0))
            hi = np.tensordot(self.w_hi, arr, axes=(0, 0))
            return (1.0 - g) * lo + g * hi
        lo = np.tensordot(self.w_lo, arr, axes=(0, 0))
        hi = np.tensordot(self.w_hi, arr, axes=(0, 0))
        return (1.0 - g[:, None]) * lo + g[:, None] * hi


class CompactPatchTSTNet(nn.Module):
    """Lightweight causal multivariate PatchTST (`patch=5`, `d_model=32`, `n_heads=2`, 1 layer)."""

    def __init__(self, n_features: int, seq_len: int = 30, patch_len: int = 5, d_model: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = seq_len // patch_len
        self.proj = nn.Linear(n_features * patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=2, dim_feedforward=64, dropout=dropout, activation="gelu", batch_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.norm = nn.LayerNorm(d_model)
        self.head = _MultiTaskHead(d_model)

    def forward(self, x: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, F, L) -> reshape tail (n_patches * patch_len) into patches
        bsz, n_f, seq_l = x.shape
        usable = self.n_patches * self.patch_len
        xt = x[:, :, seq_l - usable :].transpose(1, 2).reshape(bsz, self.n_patches, self.patch_len * n_f)
        h = self.proj(xt) + self.pos
        h = self.norm(self.enc(h)[:, -1, :])
        return self.head(h, scale)


def train_and_predict_patchtst(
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
    seq_len: int = 30,
    epochs: int = 16,
    seed: int = 42,
    device: str | None = None,
) -> tuple[MultiHorizonOutput, MultiHorizonOutput, np.ndarray, np.ndarray, dict[str, Any]]:
    from learning.multi_horizon_models import build_causal_tcn_sequences

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu = np.nanmean(X_all[idx_tr], axis=0)
    sd = np.where(np.nanstd(X_all[idx_tr], axis=0) < 1e-6, 1.0, np.nanstd(X_all[idx_tr], axis=0))
    X_norm = np.clip(np.nan_to_num((X_all - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0).astype(np.float32)

    xtr_s, vp_tr = build_causal_tcn_sequences(X_norm, idx_tr, seq_len=seq_len)
    xva_s, vp_va = build_causal_tcn_sequences(X_norm, idx_val, seq_len=seq_len)
    xte_s, vp_te = build_causal_tcn_sequences(X_norm, idx_te, seq_len=seq_len)
    if len(xtr_s) == 0 or len(xva_s) == 0:
        emp = MultiHorizonOutput(np.empty((0, 3)), np.empty((0,)), np.empty((0, 5)), np.empty((0,)))
        emp_idx = np.empty((0,), dtype=int)
        return emp, emp, emp_idx, emp_idx, {"device": dev, "best_val_loss": None, "weights_changed": False}

    xt, xv, xte = torch.from_numpy(xtr_s), torch.from_numpy(xva_s), torch.from_numpy(xte_s)
    yct = torch.from_numpy(y_cls_tr[vp_tr].astype(np.int64))
    ycv = torch.from_numpy(y_cls_val[vp_va].astype(np.int64))
    yet = torch.from_numpy(np.nan_to_num(y_exc_tr[vp_tr], nan=0.0).astype(np.float32))
    yev = torch.from_numpy(np.nan_to_num(y_exc_val[vp_va], nan=0.0).astype(np.float32))
    st = torch.from_numpy(np.maximum(np.nan_to_num(s_tr[vp_tr], nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4).astype(np.float32))
    sv = torch.from_numpy(np.maximum(np.nan_to_num(s_val[vp_va], nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4).astype(np.float32))
    ste = torch.from_numpy(np.maximum(np.nan_to_num(s_te[vp_te], nan=1e-2, posinf=1e-2, neginf=1e-4), 1e-4).astype(np.float32))
    sw = torch.from_numpy((sample_weight[vp_tr] if sample_weight is not None else np.ones(len(vp_tr))).astype(np.float32))

    net = CompactPatchTSTNet(n_features=X_all.shape[1], seq_len=seq_len, patch_len=5, d_model=32, dropout=0.30).to(dev)
    init_n = float(net.proj.weight.detach().norm().cpu().item())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=4e-2)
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
    fin_n = float(net.proj.weight.detach().norm().cpu().item())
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

    return _inf(xv, sv), _inf(xte, ste), vp_va, vp_te, {
        "device": dev,
        "best_val_loss": round(best_l, 6) if np.isfinite(best_l) else None,
        "weights_changed": abs(fin_n - init_n) > 1e-6,
    }
