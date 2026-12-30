"""IBM Granite TimeSeries TTM-R2 trainer (zero-shot + controlled replay fine-tuning).

Model ID: `ibm-granite/granite-timeseries-ttm-r2` (revision `512-96-r2` or automatic
selection via `tsfm_public.toolkit.get_model`). Forecasts roll-free 1-minute log return
trajectories up to `prediction_length=96`, sliced to `horizon_bars` (15m or 60m).

All weights, optimizer state, configs, and checkpoints are persisted immediately to GCS.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from learning.baselines import ForecastOutput, gaussian_quantiles

TTM_R2_MODEL_ID = "ibm-granite/granite-timeseries-ttm-r2"
TTM_R2_REVISION = "512-96-r2"


@dataclass
class TTMConfig:
    """Configuration for Granite TTM-R2 fine-tuning and inference."""

    model_id: str = TTM_R2_MODEL_ID
    revision: str = TTM_R2_REVISION
    context_length: int = 512
    prediction_length: int = 96
    horizon_bars: int = 15
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 3
    freeze_backbone: bool = True
    seed: int = 42


def build_causal_ttm_windows(
    raw_log_returns: np.ndarray,
    indices: list[int],
    context_length: int,
    horizon_bars: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct causal input windows (X) and strictly future target windows (Y).

    Args:
        raw_log_returns: Full 1m roll-free return array (ordered ascending by time).
        indices: Bar indices `t` whose outcomes have ALREADY matured (t + horizon <= current).
        context_length: Historical lookback window length (e.g., 512 bars ending at t).
        horizon_bars: Forecast horizon (15 or 60).

    Returns:
        X: shape (N, context_length, 1)
        Y: shape (N, horizon_bars, 1)
        y_cum: shape (N,) cumulative future log return sum(t+1 .. t+horizon_bars)
    """
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    y_cums: list[float] = []
    n_total = len(raw_log_returns)

    for idx in indices:
        if idx < context_length - 1:
            continue
        if idx + horizon_bars >= n_total:
            continue
        x_win = raw_log_returns[idx - context_length + 1 : idx + 1]
        y_win = raw_log_returns[idx + 1 : idx + 1 + horizon_bars]
        if not np.all(np.isfinite(y_win)):
            continue
        x_clean = np.nan_to_num(x_win, nan=0.0, posinf=0.0, neginf=0.0)
        xs.append(x_clean[:, None])
        ys.append(y_win[:, None])
        y_cums.append(float(np.sum(y_win)))

    if not xs:
        return (
            np.empty((0, context_length, 1), dtype=np.float32),
            np.empty((0, horizon_bars, 1), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(y_cums, dtype=np.float32),
    )


class TTMTrainer:
    """Zero-shot loader and controlled batch fine-tuner for Granite TTM-R2."""

    def __init__(
        self,
        config: TTMConfig,
        version: str = "ttm-r2-v0",
    ) -> None:
        self.config = config
        self.name = f"ttm_r2_{config.horizon_bars}m"
        self.version = version
        self.param_config: dict[str, Any] = {
            "model_id": config.model_id,
            "revision": config.revision,
            "context_length": config.context_length,
            "prediction_length": config.prediction_length,
            "horizon_bars": config.horizon_bars,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "epochs": config.epochs,
            "freeze_backbone": config.freeze_backbone,
        }
        self._model: Any = None
        self._optimizer: Any = None
        self._device: str = "cpu"
        self.resid_std: float = 1e-4
        self.training_history: list[dict[str, float]] = []

    def _import_deps(self) -> tuple[Any, Any]:
        try:
            import torch
            from tsfm_public.toolkit.get_model import get_model
        except ImportError as exc:
            raise ImportError(
                "torch and tsfm_public are required on the cloud runtime for TTM-R2. "
                "Install with: pip install torch "
                "'tsfm_public @ git+https://github.com/ibm-granite/granite-tsfm.git'"
            ) from exc
        return torch, get_model

    def load_pretrained(self) -> None:
        """Load pretrained IBM Granite TTM-R2 model on cloud runtime."""
        torch, get_model = self._import_deps()
        torch.manual_seed(self.config.seed)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.config.horizon_bars > self.config.prediction_length:
            raise ValueError(
                f"horizon_bars={self.config.horizon_bars} exceeds prediction_length={self.config.prediction_length}"
            )
        self._model = get_model(
            model_path=self.config.model_id,
            context_length=self.config.context_length,
            prediction_length=self.config.prediction_length,
            revision=self.config.revision,
        )
        if self.config.freeze_backbone and hasattr(self._model, "backbone"):
            for param in self._model.backbone.parameters():
                param.requires_grad = False

        self._model.to(self._device)
        trainable = [p for p in self._model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("No trainable parameters remain after freeze_backbone.")
        self._optimizer = torch.optim.AdamW(
            trainable,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def fine_tune_on_windows(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        y_cum: np.ndarray,
        new_version: str | None = None,
    ) -> dict[str, Any]:
        """Fine-tune TTM-R2 on matured causal windows using Huber loss on trajectory + sum."""
        torch, _ = self._import_deps()
        if self._model is None:
            self.load_pretrained()
        if X.shape[0] == 0:
            raise ValueError("Cannot fine-tune TTM-R2 on empty window array.")

        if new_version is not None:
            self.version = new_version

        self._model.train()
        # Scale Huber delta proportionally to horizon volatility (~sqrt(h) * 2 bps)
        delta_h = 2.0e-4 * float(np.sqrt(max(self.config.horizon_bars, 1)))
        huber_step = torch.nn.HuberLoss(delta=2.0e-4)
        huber_cum = torch.nn.HuberLoss(delta=delta_h)
        ds_x = torch.from_numpy(X)
        ds_y = torch.from_numpy(Y)
        n = ds_x.shape[0]
        bs = max(1, min(self.config.batch_size, n))
        rng = np.random.default_rng(self.config.seed)

        epoch_losses: list[float] = []
        for epoch in range(self.config.epochs):
            perm = rng.permutation(n)
            batch_losses: list[float] = []
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                bx = ds_x[idx].to(self._device)
                by = ds_y[idx].to(self._device)

                self._optimizer.zero_grad()
                out = self._model(past_values=bx)
                pred_traj = out.prediction_outputs[:, : self.config.horizon_bars, :]
                loss_step = huber_step(pred_traj, by)
                loss_cum = huber_cum(pred_traj.sum(dim=1), by.sum(dim=1))
                loss = 0.5 * loss_step + 0.5 * loss_cum
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite TTM loss encountered at epoch {epoch + 1}.")
                loss.backward()
                trainable_params = [p for p in self._model.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                self._optimizer.step()
                batch_losses.append(float(loss.detach().cpu().item()))

            mean_loss = float(np.mean(batch_losses))
            epoch_losses.append(mean_loss)
            self.training_history.append({"epoch": float(epoch + 1), "loss": mean_loss})

        # Calibrate residual std on training windows (cumulative horizon error)
        preds_cum = self.predict_cumulative_returns_batch(X)
        self.resid_std = max(float(np.std(y_cum - preds_cum, ddof=1)), 1e-6)
        return {
            "version": self.version,
            "n_windows": int(n),
            "epoch_losses": epoch_losses,
            "resid_std": self.resid_std,
        }

    def predict_cumulative_returns_batch(self, X: np.ndarray) -> np.ndarray:
        """Predict cumulative horizon log return for a batch of context windows."""
        torch, _ = self._import_deps()
        if self._model is None:
            self.load_pretrained()

        self._model.eval()
        preds: list[np.ndarray] = []
        bs = max(1, self.config.batch_size)
        with torch.no_grad():
            for start in range(0, X.shape[0], bs):
                bx = torch.from_numpy(X[start : start + bs]).to(self._device)
                out = self._model(past_values=bx)
                traj = out.prediction_outputs[:, : self.config.horizon_bars, 0]
                cum = traj.sum(dim=1).detach().cpu().numpy()
                preds.append(cum)
        return np.concatenate(preds, axis=0) if preds else np.empty((0,), dtype=np.float32)

    def predict_batch(self, X: np.ndarray) -> list[ForecastOutput]:
        """Return unified ForecastOutput list with Gaussian P(up) and [0.1, 0.5, 0.9] quantiles."""
        cum_preds = self.predict_cumulative_returns_batch(X)
        probs = norm.cdf(cum_preds / max(self.resid_std, 1e-6))
        return [
            ForecastOutput(
                prob_up=float(np.clip(probs[i], 1e-4, 1.0 - 1e-4)),
                pred_return=float(cum_preds[i]),
                quantiles=gaussian_quantiles(float(cum_preds[i]), self.resid_std),
                model_name=self.name,
                model_version=self.version,
                param_config=self.param_config,
            )
            for i in range(len(cum_preds))
        ]

    def save_checkpoint_to_gcs(self, gcs_store: Any, checkpoint_name: str) -> str:
        """Persist TTM-R2 weights, optimizer state, residual scale, and config to GCS."""
        torch, _ = self._import_deps()
        if self._model is None:
            raise RuntimeError("No TTM-R2 model loaded to checkpoint.")

        buf = io.BytesIO()
        torch.save(
            {
                "version": self.version,
                "param_config": self.param_config,
                "resid_std": self.resid_std,
                "training_history": self.training_history,
                "model_state_dict": self._model.state_dict(),
                "optimizer_state_dict": self._optimizer.state_dict()
                if self._optimizer is not None
                else None,
            },
            buf,
        )
        uri = gcs_store.checkpoint_uri(f"{self.name}/{checkpoint_name}.pt")
        gcs_store.write_bytes(uri, buf.getvalue(), content_type="application/octet-stream")
        meta_uri = gcs_store.checkpoint_uri(f"{self.name}/{checkpoint_name}.json")
        gcs_store.write_json(
            meta_uri,
            {
                "model_name": self.name,
                "version": self.version,
                "param_config": self.param_config,
                "resid_std": self.resid_std,
                "training_history": self.training_history,
                "weights_uri": uri,
            },
        )
        return uri

    def load_checkpoint_from_gcs(self, gcs_store: Any, uri: str) -> None:
        """Restore TTM-R2 weights and optimizer state from GCS."""
        torch, _ = self._import_deps()
        if self._model is None:
            self.load_pretrained()
        raw = gcs_store.read_bytes(uri)
        state = torch.load(io.BytesIO(raw), map_location=self._device, weights_only=False)
        self._model.load_state_dict(state["model_state_dict"])
        if self._optimizer is not None and state.get("optimizer_state_dict") is not None:
            self._optimizer.load_state_dict(state["optimizer_state_dict"])
        self.version = state["version"]
        self.resid_std = float(state.get("resid_std", self.resid_std))
        self.training_history = list(state.get("training_history", []))
