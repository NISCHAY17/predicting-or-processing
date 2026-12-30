"""Baseline statistical models for probabilistic GC return & direction forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelPrediction:
    """Standardized probabilistic + return prediction output."""

    prob_up: np.ndarray
    pred_ret: np.ndarray | None = None


class ClimatologyBaseline:
    """Null benchmark predicting training-set empirical up-rate and mean return."""

    name = "climatology_null"

    def __init__(self) -> None:
        self.base_prob_up: float = 0.5
        self.mean_ret: float = 0.0

    def fit(self, X: np.ndarray, y_ret: np.ndarray, y_up: np.ndarray) -> ClimatologyBaseline:
        self.base_prob_up = float(np.mean(y_up))
        self.mean_ret = float(np.mean(y_ret))
        return self

    def predict(self, X: np.ndarray) -> ModelPrediction:
        n = X.shape[0]
        return ModelPrediction(
            prob_up=np.full(n, self.base_prob_up, dtype=float),
            pred_ret=np.full(n, self.mean_ret, dtype=float),
        )


class LogisticDirectionBaseline:
    """L2-regularized Logistic Regression on standardized baseline features."""

    name = "logistic_l2_baseline"

    def __init__(self, c_reg: float = 0.1) -> None:
        self.c_reg = c_reg
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(alpha=1.0 / c_reg, max_iter=1000, random_state=42)),
            ]
        )

    def fit(self, X: np.ndarray, y_ret: np.ndarray, y_up: np.ndarray) -> LogisticDirectionBaseline:
        self.pipeline.fit(X, y_up)
        return self

    def predict(self, X: np.ndarray) -> ModelPrediction:
        probs = self.pipeline.predict_proba(X)[:, 1]
        return ModelPrediction(prob_up=probs, pred_ret=None)


class RidgeReturnBaseline:
    """L2-regularized Ridge regression predicting forward log returns."""

    name = "ridge_return_baseline"

    def __init__(self, alpha: float = 100.0) -> None:
        self.alpha = alpha
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=alpha, random_state=42)),
            ]
        )
        self.resid_std: float = 1e-4

    def fit(self, X: np.ndarray, y_ret: np.ndarray, y_up: np.ndarray) -> RidgeReturnBaseline:
        self.pipeline.fit(X, y_ret)
        preds = self.pipeline.predict(X)
        self.resid_std = max(float(np.std(y_ret - preds, ddof=1)), 1e-6)
        return self

    def predict(self, X: np.ndarray) -> ModelPrediction:
        from scipy.stats import norm

        pred_ret = self.pipeline.predict(X)
        # Convert expected return + residual scale into Gaussian P(ret > 0)
        z = pred_ret / self.resid_std
        probs = norm.cdf(z)
        return ModelPrediction(prob_up=probs, pred_ret=pred_ret)
