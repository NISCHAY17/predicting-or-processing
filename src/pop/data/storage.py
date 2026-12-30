"""Parquet persistence helpers for raw and processed market datasets."""

from __future__ import annotations

from pathlib import Path

import polars as pl


def save_parquet(df: pl.DataFrame, path: Path, compression: str = "zstd") -> Path:
    """Write a Polars DataFrame to Parquet, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression=compression)
    return path


def load_parquet(path: Path) -> pl.DataFrame:
    """Read a Parquet file into a Polars DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    return pl.read_parquet(path)
