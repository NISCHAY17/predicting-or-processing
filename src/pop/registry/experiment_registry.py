"""Append-only experiment registry preserving all runs, including negative results."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from pop.backtest.chronological import EvaluationMetrics


class ExperimentRecord(BaseModel):
    """Immutable record of a single research experiment."""

    run_id: str = Field(
        default_factory=lambda: (
            f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        )
    )
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    experiment_name: str
    hypothesis: str
    dataset: str
    symbol: str
    data_cutoff_start: datetime | None = None
    data_cutoff_end: datetime | None = None
    data_quality_passed: bool
    model_name: str
    model_version: str = "0.1.0"
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    features: list[str] = Field(default_factory=list)
    horizon_bars: int = 5
    metrics_train: EvaluationMetrics | None = None
    metrics_val: EvaluationMetrics | None = None
    metrics_test: EvaluationMetrics | None = None
    status: Literal["completed", "failed", "rejected"] = "completed"
    notes: str = ""


class ExperimentRegistry:
    """Append-only JSONL + per-run JSON experiment store."""

    def __init__(self, experiments_dir: Path) -> None:
        self.experiments_dir = experiments_dir
        self.runs_dir = experiments_dir / "runs"
        self.ledger_path = experiments_dir / "registry.jsonl"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def log_run(self, record: ExperimentRecord) -> Path:
        """Persist an experiment record to both the append-only ledger and runs/."""
        payload = record.model_dump(mode="json")
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

        run_file = self.runs_dir / f"{record.run_id}.json"
        run_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return run_file

    def load_all(self) -> list[ExperimentRecord]:
        """Load all experiment records in chronological order."""
        if not self.ledger_path.exists():
            return []
        records: list[ExperimentRecord] = []
        with self.ledger_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(ExperimentRecord.model_validate_json(line))
        return records
