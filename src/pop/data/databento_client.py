"""Databento Historical API client for COMEX Gold Futures (GC)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import databento as db
import polars as pl

from pop.config import DatabentoConfig


@dataclass(frozen=True)
class CoverageSummary:
    """Dataset availability summary from Databento metadata."""

    dataset: str
    schema: str
    start: str
    end: str


@dataclass(frozen=True)
class SymbolMappingSummary:
    """Resolved symbology summary for a parent or continuous symbol."""

    query_symbol: str
    stype_in: str
    stype_out: str
    resolved_count: int
    sample_symbols: list[str]
    raw_response: dict[str, Any]


class DatabentoResearchClient:
    """Thin, reproducible wrapper around databento.Historical."""

    def __init__(self, api_key: str, config: DatabentoConfig | None = None) -> None:
        if not api_key:
            raise ValueError("DATABENTO_API_KEY is required to initialize DatabentoResearchClient.")
        self.config = config or DatabentoConfig()
        self._client = db.Historical(key=api_key)

    def get_dataset_coverage(self) -> CoverageSummary:
        """Query Databento metadata for dataset & schema time range."""
        info = self._client.metadata.get_dataset_range(dataset=self.config.dataset)
        schema_info = info.get("schema", {}).get(self.config.schema_name, {})
        start = str(schema_info.get("start") or info.get("start", ""))
        end = str(schema_info.get("end") or info.get("end", ""))
        return CoverageSummary(
            dataset=self.config.dataset,
            schema=self.config.schema_name,
            start=start,
            end=end,
        )

    def validate_symbol_mapping(
        self,
        symbols: list[str],
        stype_in: str,
        start: str,
        end: str,
        stype_out: str = "instrument_id",
    ) -> SymbolMappingSummary:
        """Resolve symbols over [start, end) to verify Databento symbology."""
        res = self._client.symbology.resolve(
            dataset=self.config.dataset,
            symbols=symbols,
            stype_in=stype_in,
            stype_out=stype_out,
            start_date=start[:10],
            end_date=end[:10],
        )
        result_map = res.get("result", {})
        resolved_keys = sorted(result_map.keys())
        return SymbolMappingSummary(
            query_symbol=",".join(symbols),
            stype_in=stype_in,
            stype_out=stype_out,
            resolved_count=len(resolved_keys),
            sample_symbols=resolved_keys[:15],
            raw_response=res,
        )

    def estimate_cost_usd(
        self,
        symbols: list[str],
        stype_in: str,
        start: str,
        end: str,
    ) -> float:
        """Estimate query cost in USD before fetching historical data."""
        cost = self._client.metadata.get_cost(
            dataset=self.config.dataset,
            symbols=symbols,
            stype_in=stype_in,
            schema=self.config.schema_name,
            start=start,
            end=end,
        )
        return float(cost)

    def fetch_ohlcv_1m(
        self,
        symbols: list[str],
        stype_in: str,
        start: str,
        end: str,
        raw_dbn_path: Path | None = None,
    ) -> pl.DataFrame:
        """Fetch 1-minute OHLCV bars and return a normalized Polars DataFrame."""
        store = self._client.timeseries.get_range(
            dataset=self.config.dataset,
            symbols=symbols,
            stype_in=stype_in,
            schema=self.config.schema_name,
            start=start,
            end=end,
        )
        if raw_dbn_path is not None:
            raw_dbn_path.parent.mkdir(parents=True, exist_ok=True)
            store.to_file(str(raw_dbn_path))

        pdf = store.to_df(pretty_ts=True, map_symbols=True)
        if pdf.index.name is not None:
            pdf = pdf.reset_index()

        df = pl.from_pandas(pdf)
        return normalize_databento_ohlcv(df)


def normalize_databento_ohlcv(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize column names and types from Databento OHLCV output."""
    rename_map: dict[str, str] = {}
    if "ts_event" in df.columns:
        rename_map["ts_event"] = "timestamp"
    elif "index" in df.columns:
        rename_map["index"] = "timestamp"

    if rename_map:
        df = df.rename(rename_map)

    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {sorted(missing)}")

    exprs = [
        pl.col("timestamp").cast(pl.Datetime("us", "UTC")),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("volume").cast(pl.Int64),
    ]
    if "symbol" in df.columns:
        exprs.append(pl.col("symbol").cast(pl.Utf8))
    else:
        exprs.append(pl.lit("UNKNOWN").alias("symbol"))

    if "instrument_id" in df.columns:
        exprs.append(pl.col("instrument_id").cast(pl.Int64))

    return df.select(exprs).sort(["timestamp", "symbol"])
