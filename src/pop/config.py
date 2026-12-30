"""Configuration models and paths for PREDICTING or Processing."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


class ProjectPaths(BaseModel):
    """Canonical directory layout for data, experiments, and reports."""

    root: Path = Field(default_factory=get_project_root)

    @property
    def data_raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def data_processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"

    @property
    def experiments_runs_dir(self) -> Path:
        return self.experiments_dir / "runs"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    def ensure_dirs(self) -> None:
        """Create required directories if they do not exist."""
        for path in (
            self.data_raw,
            self.data_processed,
            self.experiments_dir,
            self.experiments_runs_dir,
            self.reports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


class DatabentoConfig(BaseModel):
    """Databento historical market data settings for COMEX Gold Futures (GC)."""

    dataset: str = "GLBX.MDP3"
    schema_name: str = "ohlcv-1m"
    parent_symbol: str = "GC.FUT"
    continuous_symbol: str = "GC.v.0"
    tick_size: float = 0.10
    contract_multiplier: float = 100.0  # 100 troy oz per GC contract

    @staticmethod
    def load_api_key(env_path: Path | None = None) -> str | None:
        """Load DATABENTO_API_KEY from environment or .env without logging it."""
        if env_path is not None and env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
        else:
            load_dotenv(override=False)
        key = os.getenv("DATABENTO_API_KEY", "").strip()
        return key or None


class SplitConfig(BaseModel):
    """Strict chronological train/validation/test split configuration."""

    train_frac: float = 0.60
    val_frac: float = 0.20
    test_frac: float = 0.20
    embargo_bars: int = 15  # Gap between splits >= max forecast horizon to prevent leakage

    def validate_fractions(self) -> None:
        total = self.train_frac + self.val_frac + self.test_frac
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split fractions must sum to 1.0, got {total:.6f}")


class BacktestConfig(BaseModel):
    """Chronological backtesting and execution cost assumptions."""

    horizon_bars: int = 5  # 5-minute forward horizon
    cost_bps_one_way: float = 1.0  # Conservative ~1 bp one-way (half-spread + fees)
    slippage_ticks: float = 1.0  # 1 tick = $0.10/oz on GC
    tick_size: float = 0.10
    annualization_bars: int = 252 * 23 * 60  # ~23h/day CME Globex trading
