"""GCS-native dataset, checkpoint, replay buffer, and report persistence layer.

Enforces the CLOUD-ONLY EXECUTION directive:
- All datasets and persistent artifacts live exclusively in `gs://BUCKET/...`.
- Never silently falls back to local `data/` files.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from typing import Any

import polars as pl


class GCSStore:
    """Typed URI builder and GCS-native I/O wrapper backed by gcsfs + PyArrow."""

    def __init__(self, bucket: str | None = None) -> None:
        raw_bucket = (bucket or os.getenv("POP_GCS_BUCKET", "")).strip()
        if not raw_bucket:
            raise RuntimeError(
                "POP_GCS_BUCKET is required for cloud-only execution. "
                "Local dataset fallback is prohibited."
            )
        raw_bucket = raw_bucket.removeprefix("gs://")
        self.bucket = raw_bucket.strip("/")
        self._fs: Any = None

    def _get_fs(self) -> Any:
        if self._fs is None:
            try:
                import gcsfs
            except ImportError as exc:
                raise ImportError(
                    "gcsfs is required on the cloud runtime to access GCS directly. "
                    "Install with: pip install gcsfs google-cloud-storage pyarrow"
                ) from exc
            self._fs = gcsfs.GCSFileSystem()
        return self._fs

    # Canonical bucket layout ------------------------------------------------
    def dataset_raw_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/datasets/raw/{filename}"

    def dataset_processed_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/datasets/processed/{filename}"

    def dataset_manifest_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/datasets/manifests/{filename}"

    def experiment_uri(self, horizon: str, filename: str) -> str:
        return f"gs://{self.bucket}/experiments/{horizon}/{filename}"

    def champion_uri(self, horizon: str, filename: str) -> str:
        return f"gs://{self.bucket}/models/champion/{horizon}/{filename}"

    def challenger_uri(self, horizon: str, filename: str) -> str:
        return f"gs://{self.bucket}/models/challenger/{horizon}/{filename}"

    def checkpoint_uri(self, rel_path: str) -> str:
        return f"gs://{self.bucket}/models/checkpoints/{rel_path.lstrip('/')}"

    def replay_buffer_uri(self, horizon: str, filename: str) -> str:
        return f"gs://{self.bucket}/replay_buffers/{horizon}/{filename}"

    def report_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/reports/{filename}"

    # Direct GCS I/O ---------------------------------------------------------
    @staticmethod
    def _strip_scheme(uri: str) -> str:
        if not uri.startswith("gs://"):
            raise ValueError(f"Expected a gs:// URI (cloud-only directive), got: {uri}")
        return uri[5:]

    def exists(self, uri: str) -> bool:
        path = self._strip_scheme(uri)
        return bool(self._get_fs().exists(path))

    def read_bytes(self, uri: str) -> bytes:
        path = self._strip_scheme(uri)
        with self._get_fs().open(path, "rb") as f:
            return f.read()

    def write_bytes(
        self,
        uri: str,
        payload: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        path = self._strip_scheme(uri)
        with self._get_fs().open(path, "wb", content_type=content_type) as f:
            f.write(payload)
        return uri

    def write_json(self, uri: str, data: dict[str, Any] | list[Any]) -> str:
        encoded = json.dumps(data, indent=2, default=str).encode("utf-8")
        return self.write_bytes(uri, encoded, content_type="application/json")

    def read_json(self, uri: str) -> Any:
        return json.loads(self.read_bytes(uri).decode("utf-8"))

    def write_text(self, uri: str, text: str, content_type: str = "text/markdown") -> str:
        return self.write_bytes(uri, text.encode("utf-8"), content_type=content_type)

    def read_parquet_polars(self, uri: str) -> pl.DataFrame:
        """Stream a Parquet dataset directly from GCS into Polars via PyArrow/gcsfs."""
        import pyarrow.parquet as pq

        path = self._strip_scheme(uri)
        with self._get_fs().open(path, "rb") as f:
            table = pq.read_table(f)
        return pl.from_arrow(table)

    def write_parquet_polars(self, df: pl.DataFrame, uri: str, compression: str = "zstd") -> str:
        """Write a Polars DataFrame directly to GCS Parquet without local disk staging."""
        buf = io.BytesIO()
        df.write_parquet(buf, compression=compression)
        return self.write_bytes(uri, buf.getvalue(), content_type="application/octet-stream")

    def sha256_of_uri(self, uri: str) -> str:
        """Compute SHA-256 digest of a GCS object streamed in chunks."""
        path = self._strip_scheme(uri)
        h = hashlib.sha256()
        with self._get_fs().open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest().upper()
