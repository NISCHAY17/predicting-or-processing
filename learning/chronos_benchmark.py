"""Frozen zero-shot probabilistic benchmark using Amazon Chronos-3 Tiny.

Model ID: `amazon/chronos-3-tiny` (25M parameters, supports up to 32,768 context steps
and 103 quantile levels from 0.001 to 0.999). Never fine-tuned here — serves strictly
as a frozen foundation-model benchmark against which adaptive learners are compared.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from learning.baselines import ForecastOutput

CHRONOS3_MODEL_ID = "amazon/chronos-3-tiny"
DEFAULT_QUANTILE_LEVELS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]


def _prob_positive_from_quantiles(
    q_levels: list[float],
    q_values: list[float],
) -> float:
    """Estimate P(cumulative_return > 0) by piecewise-linear CDF interpolation."""
    pairs = sorted(zip(q_values, q_levels, strict=True), key=lambda t: t[0])
    vals = np.array([p[0] for p in pairs], dtype=float)
    probs = np.array([p[1] for p in pairs], dtype=float)

    if 0.0 <= vals[0]:
        return float(np.clip(1.0 - probs[0], 0.01, 0.99))
    if 0.0 >= vals[-1]:
        return float(np.clip(1.0 - probs[-1], 0.01, 0.99))
    cdf_at_zero = float(np.interp(0.0, vals, probs))
    return float(np.clip(1.0 - cdf_at_zero, 0.01, 0.99))


class Chronos3TinyBenchmark:
    """Frozen zero-shot Chronos-3 Tiny wrapper operating on 1-minute return series."""

    def __init__(
        self,
        model_id: str = CHRONOS3_MODEL_ID,
        context_length: int = 512,
        quantile_levels: list[float] | None = None,
        device_map: str | None = None,
        version: str = "frozen-3-tiny",
    ) -> None:
        self.name = "chronos3_tiny_frozen"
        self.version = version
        self.model_id = model_id
        self.context_length = context_length
        self.quantile_levels = quantile_levels or DEFAULT_QUANTILE_LEVELS
        self.device_map = device_map
        self.param_config: dict[str, Any] = {
            "model_id": model_id,
            "context_length": context_length,
            "quantile_levels": self.quantile_levels,
            "frozen": True,
        }
        self._pipeline: Any = None

    def load(self) -> None:
        """Load Chronos-3 Tiny from Hugging Face on the cloud runtime."""
        try:
            import torch
            from chronos import Chronos3Pipeline
        except ImportError as exc:
            raise ImportError(
                "chronos-forecasting>=3.0 and torch are required on the cloud runtime. "
                "Install with: pip install 'chronos-forecasting>=3.0' torch pandas pyarrow"
            ) from exc

        device = self.device_map or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipeline = Chronos3Pipeline.from_pretrained(self.model_id, device_map=device)

    def predict_from_return_context(
        self,
        timestamps: list[Any],
        raw_log_returns: np.ndarray,
        horizon_bars: int,
    ) -> ForecastOutput:
        """Predict cumulative horizon log return distribution from causal return context.

        Uses cumulative-summed log price index (`cumsum(raw_log_return_1m)`) ending at `t`
        so the forecast at `t + horizon_bars` minus index at `t` is the exact roll-free
        cumulative return distribution (avoiding contract-roll level jumps).
        """
        if self._pipeline is None:
            self.load()

        ctx_len = min(self.context_length, len(raw_log_returns))
        rets = np.asarray(raw_log_returns[-ctx_len:], dtype=float)
        ts = timestamps[-ctx_len:]

        # Roll-free synthetic log-price trajectory ending at 0.0 at bar t
        cum_idx = np.cumsum(np.nan_to_num(rets, nan=0.0))
        cum_idx = cum_idx - cum_idx[-1]

        # Use a uniform timezone-naive datetime64[ns] 1-minute grid because:
        # 1. Chronos models operate on sequential numeric bars and reject irregular Globex gaps.
        # 2. chronos/df_utils.py calls `.to_numpy().view("int64")`, which fails with TypeError
        #    on tz-aware pandas Series in pandas 2.3+.
        end_ts = pd.Timestamp(ts[-1])
        if end_ts.tzinfo is not None:
            end_ts = end_ts.tz_convert("UTC").tz_localize(None)
        reg_ts = pd.date_range(end=end_ts, periods=ctx_len, freq="1min").to_numpy(
            dtype="datetime64[ns]"
        )
        context_df = pd.DataFrame(
            {
                "id": ["gc_1m"] * ctx_len,
                "timestamp": reg_ts,
                "target": np.asarray(cum_idx, dtype=np.float64),
            }
        )

        import inspect

        sig_params = inspect.signature(self._pipeline.predict_df).parameters
        df_kwargs: dict[str, Any] = {
            "prediction_length": horizon_bars,
            "quantile_levels": self.quantile_levels,
            "id_column": "id",
            "timestamp_column": "timestamp",
            "target": "target",
        }
        if "df" in sig_params:
            df_kwargs["df"] = context_df
        else:
            df_kwargs["context_df"] = context_df

        df_kwargs = {k: v for k, v in df_kwargs.items() if k in sig_params}
        pred_df = self._pipeline.predict_df(**df_kwargs)

        if "timestamp" in pred_df.columns:
            pred_df = pred_df.sort_values("timestamp")
        last_row = pred_df.iloc[-1]

        # Build tolerant column resolver (handles "0.1", "0.10", 0.1, or "q0.1")
        col_map: dict[float, str] = {}
        for col in pred_df.columns:
            s = str(col).lstrip("q")
            try:
                col_map[round(float(s), 6)] = col
            except ValueError:
                continue

        q_vals: list[float] = []
        q_out: dict[str, float] = {}
        for q in self.quantile_levels:
            qk = round(float(q), 6)
            if str(q) in pred_df.columns:
                val = float(last_row[str(q)])
            elif q in pred_df.columns:
                val = float(last_row[q])
            elif f"q{q}" in pred_df.columns:
                val = float(last_row[f"q{q}"])
            elif qk in col_map:
                val = float(last_row[col_map[qk]])
            else:
                raise KeyError(
                    f"Expected quantile column '{q}' in Chronos-3 output columns: "
                    f"{list(pred_df.columns)}"
                )
            q_vals.append(val)
            if q in (0.1, 0.5, 0.9):
                q_out[str(q)] = val

        median_ret = q_out.get("0.5", float(np.median(q_vals)))
        prob_up = _prob_positive_from_quantiles(self.quantile_levels, q_vals)

        return ForecastOutput(
            prob_up=prob_up,
            pred_return=median_ret,
            quantiles=q_out,
            model_name=self.name,
            model_version=self.version,
            param_config=self.param_config,
        )
