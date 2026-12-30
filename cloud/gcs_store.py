"""GCS-native dataset, checkpoint, replay buffer, and report persistence layer.

Enforces the CLOUD-ONLY EXECUTION directive:
- All datasets and persistent artifacts live exclusively in `gs://BUCKET/...`.
- Never silently falls back to local `data/` files.
- Disables stale directory-listing cache, validates strict RFC JSON (`allow_nan=False`),
  supports column/predicate pushdown, and normalizes lowercase SHA-256 digests.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from typing import Any

import polars as pl


_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")


class GCSStore:
    """Typed URI builder and hardened GCS-native I/O wrapper backed by gcsfs + PyArrow."""

    def __init__(self, bucket: str | None = None) -> None:
        raw_bucket = (bucket or os.getenv("POP_GCS_BUCKET", "")).strip()
        if not raw_bucket:
            raise RuntimeError(
                "POP_GCS_BUCKET is required for cloud-only execution. "
                "Local dataset fallback is prohibited."
            )
        raw_bucket = raw_bucket.removeprefix("gs://").strip("/")
        if not _BUCKET_RE.match(raw_bucket):
            raise ValueError(f"Invalid GCS bucket name: {raw_bucket!r}")
        self.bucket = raw_bucket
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
            # Disable stale directory cache so newly written objects are immediately visible
            self._fs = gcsfs.GCSFileSystem(use_listings_cache=False, skip_instance_cache=True)
        return self._fs

    # Canonical bucket layout ------------------------------------------------
    def dataset_raw_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/datasets/raw/{filename.lstrip('/')}"

    def dataset_processed_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/datasets/processed/{filename.lstrip('/')}"

    def dataset_macro_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/datasets/macro/{filename.lstrip('/')}"

    def dataset_kaggle_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/datasets/kaggle_xauusd_2004_2024/{filename.lstrip('/')}"

    def dataset_manifest_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/datasets/manifests/{filename.lstrip('/')}"

    def reconciliation_uri(self, filename: str, version: str = "v1") -> str:
        return f"gs://{self.bucket}/datasets/reconciliation/{version}/{filename.lstrip('/')}"

    def feature_store_uri(self, rel_path: str, version: str = "v1") -> str:
        return f"gs://{self.bucket}/datasets/feature_store/{version}/{rel_path.lstrip('/')}"

    def experiment_uri(self, horizon: str, filename: str) -> str:
        return f"gs://{self.bucket}/experiments/{horizon}/{filename.lstrip('/')}"

    def collective_uri(self, run_tag: str, rel_path: str) -> str:
        return f"gs://{self.bucket}/collective/{run_tag}/{rel_path.lstrip('/')}"

    def champion_uri(self, horizon: str, filename: str) -> str:
        return f"gs://{self.bucket}/models/champion/{horizon}/{filename.lstrip('/')}"

    def challenger_uri(self, horizon: str, filename: str) -> str:
        return f"gs://{self.bucket}/models/challenger/{horizon}/{filename.lstrip('/')}"

    def checkpoint_uri(self, rel_path: str) -> str:
        return f"gs://{self.bucket}/models/checkpoints/{rel_path.lstrip('/')}"

    def replay_buffer_uri(self, horizon: str, filename: str) -> str:
        return f"gs://{self.bucket}/replay_buffers/{horizon}/{filename.lstrip('/')}"

    def report_uri(self, filename: str) -> str:
        return f"gs://{self.bucket}/reports/{filename.lstrip('/')}"

    # Direct GCS I/O ---------------------------------------------------------
    @staticmethod
    def _strip_scheme(uri: str) -> str:
        if not uri.startswith("gs://"):
            raise ValueError(f"Expected a gs:// URI (cloud-only directive), got: {uri}")
        path = uri[5:]
        if ".." in path.split("/"):
            raise ValueError(f"Path traversal forbidden in GCS URI: {uri}")
        return path

    def exists(self, uri: str) -> bool:
        path = self._strip_scheme(uri)
        return bool(self._get_fs().exists(path))

    def list_prefix(self, prefix_uri: str) -> list[str]:
        path = self._strip_scheme(prefix_uri).rstrip("/")
        entries = self._get_fs().ls(path, detail=False)
        return [f"gs://{e}" for e in entries]

    def read_bytes(self, uri: str) -> bytes:
        path = self._strip_scheme(uri)
        with self._get_fs().open(path, "rb") as f:
            return f.read()

    def read_text(self, uri: str) -> str:
        return self.read_bytes(uri).decode("utf-8")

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
        # Strict RFC JSON: reject NaN/Infinity rather than emitting corrupt JSON
        encoded = json.dumps(data, indent=2, default=str, allow_nan=False).encode("utf-8")
        return self.write_bytes(uri, encoded, content_type="application/json")

    def read_json(self, uri: str) -> Any:
        return json.loads(self.read_bytes(uri).decode("utf-8"))

    def write_text(self, uri: str, text: str, content_type: str = "text/markdown") -> str:
        return self.write_bytes(uri, text.encode("utf-8"), content_type=content_type)

    def read_parquet_polars(
        self,
        uri: str,
        columns: list[str] | None = None,
        filters: list[Any] | None = None,
    ) -> pl.DataFrame:
        """Stream a Parquet dataset directly from GCS into Polars with optional pushdown."""
        import pyarrow.parquet as pq

        path = self._strip_scheme(uri)
        with self._get_fs().open(path, "rb") as f:
            table = pq.read_table(f, columns=columns, filters=filters)
        return pl.from_arrow(table)

    def write_parquet_polars(
        self,
        df: pl.DataFrame,
        uri: str,
        compression: str = "zstd",
        row_group_size: int | None = 100_000,
    ) -> str:
        """Write a Polars DataFrame directly to GCS Parquet with zstd compression."""
        path = self._strip_scheme(uri)
        with self._get_fs().open(path, "wb", content_type="application/octet-stream") as f:
            df.write_parquet(f, compression=compression, row_group_size=row_group_size)
        return uri

    def write_parquet_pandas(
        self,
        df: Any,
        uri: str,
        compression: str = "zstd",
    ) -> str:
        """Stream a pandas DataFrame directly to GCS Parquet."""
        buf = io.BytesIO()
        df.to_parquet(buf, index=False, compression=compression)
        return self.write_bytes(uri, buf.getvalue(), content_type="application/octet-stream")

    def sha256_of_uri(self, uri: str) -> str:
        """Compute lowercase SHA-256 hex digest of a GCS object streamed in chunks."""
        path = self._strip_scheme(uri)
        h = hashlib.sha256()
        with self._get_fs().open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest().lower()

    def verify_sha256(self, uri: str, expected_sha256: str) -> bool:
        """Case-insensitive SHA-256 verification against manifest checksum."""
        actual = self.sha256_of_uri(uri)
        return actual == expected_sha256.strip().lower()
