"""XGBoost nonlinear feature-based forecasting benchmark (direction + return quantiles)."""

from __future__ import annotations

from typing import Any

import numpy as np

from learning.baselines import ForecastOutput, gaussian_quantiles


class XGBoostLearner:
    """Paired XGBoost binary classifier (direction) + Huber/squared regressor (return)."""

    def __init__(
        self,
        name: str = "xgboost_benchmark",
        version: str = "0.1.0",
        max_depth: int = 3,
        n_estimators: int = 120,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 5.0,
        huber_slope: float = 0.002,
        random_state: int = 42,
    ) -> None:
        self.name = name
        self.version = version
        self.param_config: dict[str, Any] = {
            "max_depth": max_depth,
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": reg_lambda,
            "huber_slope": huber_slope,
            "random_state": random_state,
        }
        self._clf: Any = None
        self._reg: Any = None
        self.resid_std = 1e-4

    def _build_estimators(self) -> tuple[Any, Any]:
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError(
                "xgboost is required on the cloud runtime. Install with `pip install xgboost`."
            ) from exc

        common = {
            "max_depth": self.param_config["max_depth"],
            "n_estimators": self.param_config["n_estimators"],
            "learning_rate": self.param_config["learning_rate"],
            "subsample": self.param_config["subsample"],
            "colsample_bytree": self.param_config["colsample_bytree"],
            "reg_lambda": self.param_config["reg_lambda"],
            "random_state": self.param_config["random_state"],
            "n_jobs": 2,
            "tree_method": "hist",
        }
        clf = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)
        reg = xgb.XGBRegressor(
            objective="reg:pseudohubererror",
            huber_slope=self.param_config["huber_slope"],
            **common,
        )
        return clf, reg

    def fit(
        self,
        X: np.ndarray,
        y_ret: np.ndarray,
        y_up: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> XGBoostLearner:
        clf, reg = self._build_estimators()
        clf.fit(X, y_up, sample_weight=sample_weight)
        reg.fit(X, y_ret, sample_weight=sample_weight)
        preds = reg.predict(X)
        self.resid_std = max(float(np.std(y_ret - preds, ddof=1)), 1e-6)
        self._clf = clf
        self._reg = reg
        return self

    def predict_batch(self, X: np.ndarray) -> list[ForecastOutput]:
        if self._clf is None or self._reg is None:
            raise RuntimeError("XGBoostLearner must be fitted before prediction.")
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

    def serialize_bytes(self) -> bytes:
        """Serialize fitted XGBoost pair via pickle for GCS checkpointing."""
        import pickle

        return pickle.dumps(
            {
                "name": self.name,
                "version": self.version,
                "param_config": self.param_config,
                "resid_std": self.resid_std,
                "clf": self._clf,
                "reg": self._reg,
            }
        )
