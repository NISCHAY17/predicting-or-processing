"""Unified forecast schema and statistical baseline learners (Climatology, Logistic, Ridge)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

QUANTILE_Z: dict[str, float] = {
    "0.1": float(norm.ppf(0.1)),
    "0.5": 0.0,
    "0.9": float(norm.ppf(0.9)),
}


@dataclass(frozen=True)
class ForecastOutput:
    """Unified probabilistic + return + quantile forecast emitted by every learner."""

    prob_up: float
    pred_return: float
    quantiles: dict[str, float] = field(default_factory=dict)
    model_name: str = ""
    model_version: str = "0.1.0"
    param_config: dict[str, Any] = field(default_factory=dict)


def gaussian_quantiles(mean_ret: float, std_ret: float) -> dict[str, float]:
    """Compute [0.1, 0.5, 0.9] quantiles under a Gaussian residual model."""
    sigma = max(float(std_ret), 1e-6)
    return {q: float(mean_ret + z * sigma) for q, z in QUANTILE_Z.items()}


class ClimatologyLearner:
    """Naive benchmark predicting training-set empirical P(up) and mean/std return."""

    def __init__(self, version: str = "0.1.0") -> None:
        self.name = "climatology_null"
        self.version = version
        self.param_config: dict[str, Any] = {}
        self.base_prob_up = 0.5
        self.mean_ret = 0.0
        self.std_ret = 1e-4

    def fit(self, X: np.ndarray, y_ret: np.ndarray, y_up: np.ndarray) -> ClimatologyLearner:
        self.base_prob_up = float(np.mean(y_up))
        self.mean_ret = float(np.mean(y_ret))
        self.std_ret = max(float(np.std(y_ret, ddof=1)), 1e-6)
        return self

    def predict_one(self, x: np.ndarray) -> ForecastOutput:
        return ForecastOutput(
            prob_up=self.base_prob_up,
            pred_return=self.mean_ret,
            quantiles=gaussian_quantiles(self.mean_ret, self.std_ret),
            model_name=self.name,
            model_version=self.version,
            param_config=self.param_config,
        )

    def predict_batch(self, X: np.ndarray) -> list[ForecastOutput]:
        return [self.predict_one(X[i]) for i in range(X.shape[0])]


class LogisticRidgePairLearner:
    """Statistical baseline pairing L2 Logistic (direction) and L2 Ridge (return)."""

    def __init__(
        self,
        logistic_c: float = 0.1,
        ridge_alpha: float = 100.0,
        version: str = "0.1.0",
    ) -> None:
        self.name = "logistic_ridge_baseline"
        self.version = version
        self.param_config = {"logistic_c": logistic_c, "ridge_alpha": ridge_alpha}
        self._clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=logistic_c, max_iter=1000, random_state=42)),
            ]
        )
        self._reg = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=ridge_alpha, random_state=42)),
            ]
        )
        self.resid_std = 1e-4

    def fit(
        self,
        X: np.ndarray,
        y_ret: np.ndarray,
        y_up: np.ndarray,
    ) -> LogisticRidgePairLearner:
        self._clf.fit(X, y_up)
        self._reg.fit(X, y_ret)
        preds = self._reg.predict(X)
        self.resid_std = max(float(np.std(y_ret - preds, ddof=1)), 1e-6)
        return self

    def predict_batch(self, X: np.ndarray) -> list[ForecastOutput]:
        probs = self._clf.predict_proba(X)[:, 1]
        rets = self._reg.predict(X)
        return [
            ForecastOutput(
                prob_up=float(probs[i]),
                pred_return=float(rets[i]),
                quantiles=gaussian_quantiles(float(rets[i]), self.resid_std),
                model_name=self.name,
                model_version=self.version,
                param_config=self.param_config,
            )
            for i in range(X.shape[0])
        ]

    def predict_one(self, x: np.ndarray) -> ForecastOutput:
        return self.predict_batch(x.reshape(1, -1))[0]


class LogisticBaselineLearner:
    """Standalone L2 Logistic direction baseline with Gaussian return scale."""

    def __init__(self, c_reg: float = 0.1, version: str = "0.1.0") -> None:
        self.name = "logistic_l2_baseline"
        self.version = version
        self.param_config = {"C": c_reg}
        self._clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_reg, max_iter=1000, random_state=42)),
            ]
        )
        self.mean_ret = 0.0
        self.std_ret = 1e-4

    def fit(self, X: np.ndarray, y_ret: np.ndarray, y_up: np.ndarray) -> LogisticBaselineLearner:
        self._clf.fit(X, y_up)
        self.mean_ret = float(np.mean(y_ret))
        self.std_ret = max(float(np.std(y_ret, ddof=1)), 1e-6)
        return self

    def predict_batch(self, X: np.ndarray) -> list[ForecastOutput]:
        probs = self._clf.predict_proba(X)[:, 1]
        return [
            ForecastOutput(
                prob_up=float(probs[i]),
                pred_return=self.mean_ret,
                quantiles=gaussian_quantiles(self.mean_ret, self.std_ret),
                model_name=self.name,
                model_version=self.version,
                param_config=self.param_config,
            )
            for i in range(X.shape[0])
        ]


class RidgeBaselineLearner:
    """Standalone L2 Ridge return baseline mapped to direction probability."""

    def __init__(self, alpha: float = 100.0, version: str = "0.1.0") -> None:
        self.name = "ridge_return_baseline"
        self.version = version
        self.param_config = {"alpha": alpha}
        self._reg = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=alpha, random_state=42)),
            ]
        )
        self.resid_std = 1e-4

    def fit(self, X: np.ndarray, y_ret: np.ndarray, y_up: np.ndarray) -> RidgeBaselineLearner:
        self._reg.fit(X, y_ret)
        preds = self._reg.predict(X)
        self.resid_std = max(float(np.std(y_ret - preds, ddof=1)), 1e-6)
        return self

    def predict_batch(self, X: np.ndarray) -> list[ForecastOutput]:
        rets = self._reg.predict(X)
        probs = norm.cdf(rets / self.resid_std)
        return [
            ForecastOutput(
                prob_up=float(probs[i]),
                pred_return=float(rets[i]),
                quantiles=gaussian_quantiles(float(rets[i]), self.resid_std),
                model_name=self.name,
                model_version=self.version,
                param_config=self.param_config,
            )
            for i in range(X.shape[0])
        ]
