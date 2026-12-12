"""Ingestion: đọc nguồn dữ liệu, nối bảng, ghi snapshot Parquet kèm manifest.

Trách nhiệm:
- Đọc `train_transaction.csv` và `train_identity.csv`, thống nhất tên cột identity
  (`id-01` -> `id_01`), nối qua `TransactionID` (left join), sắp theo `TransactionDT`.
- Tính hash từng file nguồn; cùng hash và cùng config thì không ghi snapshot mới (idempotent).
- Ghi snapshot vào `paths.validated_dir/<snapshot_id>/` gồm `data.parquet` và `manifest.json`.
  Vùng raw không bị sửa.

Logic sẽ chuyển từ `common/data.py` (`_read_raw`, `load_data`) ở giai đoạn 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from src.config import Config

TRANSACTION_FILE = "{split}_transaction.csv"
IDENTITY_FILE = "{split}_identity.csv"


@dataclass
class Manifest:
    """Thông tin một snapshot dữ liệu, log lên MLflow cùng lần train."""

    snapshot_id: str
    created_at: str
    n_rows: int
    n_cols: int
    schema_version: str
    source_hashes: dict[str, str] = field(default_factory=dict)
    time_range: tuple[int, int] | None = None
    fraud_rate: float | None = None


def file_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 của một file, đọc theo từng khối để không tốn RAM."""
    raise NotImplementedError("Giai đoạn 1")


def read_raw(raw_dir: Path, split: str = "train") -> pd.DataFrame:
    """Đọc transaction + identity của `split` ("train" hoặc "test"), nối và sắp theo thời gian."""
    raise NotImplementedError("Giai đoạn 1")


def write_snapshot(df: pd.DataFrame, out_dir: Path, manifest: Manifest) -> Path:
    """Ghi `data.parquet` và `manifest.json` vào `out_dir/<snapshot_id>/`, trả về thư mục đó."""
    raise NotImplementedError("Giai đoạn 1")


def read_snapshot(snapshot_dir: Path) -> tuple[pd.DataFrame, Manifest]:
    """Đọc lại một snapshot đã ghi."""
    raise NotImplementedError("Giai đoạn 1")


def ingest(cfg: Config) -> Manifest:
    """Chạy cả bước ingest theo config; trả về manifest của snapshot (mới hoặc đã có)."""
    raise NotImplementedError("Giai đoạn 1")
