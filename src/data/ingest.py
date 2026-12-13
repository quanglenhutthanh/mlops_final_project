"""Ingestion: đọc nguồn dữ liệu, nối bảng, ghi snapshot Parquet kèm manifest.

Trách nhiệm:
- Tìm nguồn (`resolve_source`): biến môi trường `FRAUD_RAW_DIR` > thư mục `paths.raw_dir` > file zip cùng tên
  (`ieee-fraud-detection.zip`, đọc thẳng không giải nén). Trên Kaggle đặt `FRAUD_RAW_DIR` trỏ vào
  `/kaggle/input/...`; trên máy cá nhân dùng file zip.
- Đọc `{split}_transaction.csv` và `{split}_identity.csv`, thống nhất tên cột identity (`id-01` -> `id_01`),
  nối qua `TransactionID` (left join), sắp theo `TransactionDT` (sắp ổn định, giữ thứ tự trong file).
  Pilot sắp bằng quicksort (không ổn định) nên thứ tự trong các khối trùng giây khác pilot ~1% dòng;
  giá trị không đổi. Sắp ổn định cho cùng thứ tự trên mọi máy (CSV gốc đã theo TransactionID tăng dần).
- Ép kiểu theo `schema.DTYPES` (số thực float32 như pilot); cột lạ bị bỏ và ghi tên vào manifest.
- Hash SHA-256 nội dung từng file CSV (giống nhau dù đọc từ zip hay thư mục). Cùng hash nguồn và cùng
  phiên bản schema thì không đọc lại, không ghi gì (idempotent).
- Ghi snapshot vào `paths.validated_dir/<snapshot_id>/` gồm `data.parquet` và `manifest.json`, cùng con trỏ
  `paths.validated_dir/latest.json`. Nguồn không bao giờ bị sửa.

Logic đọc và nối lấy từ `common/data.py` (`_read_raw`, `load_data`); Parquet thay cho pickle.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.config import RAW_DIR_ENV_VAR, ROOT
from src.data import schema

if TYPE_CHECKING:
    from src.config import Config

log = logging.getLogger(__name__)

TRANSACTION_FILE = "{split}_transaction.csv"
IDENTITY_FILE = "{split}_identity.csv"
DATA_FILE = "data.parquet"
MANIFEST_FILE = "manifest.json"
LATEST_FILE = "latest.json"
SPLITS = ("train", "test")


@dataclass
class Manifest:
    """Thông tin một snapshot dữ liệu, log lên MLflow cùng lần train."""

    snapshot_id: str
    created_at: str
    schema_version: str
    split: str
    source: dict[str, Any]  # {"kind": "zip"|"dir", "name": ..., "files": {tên: {"sha256", "bytes"}}}
    n_rows: int
    n_cols: int
    n_rows_identity: int = 0
    n_identity_unmatched: int = 0
    identity_coverage: float | None = None
    time_range: list[int] | None = None
    fraud_rate: float | None = None
    extra_columns: list[str] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)  # {"file", "sha256", "bytes"} của data.parquet
    code_commit: str | None = None
    versions: dict[str, str] = field(default_factory=dict)

    @property
    def source_hashes(self) -> dict[str, str]:
        return {name: f["sha256"] for name, f in self.source.get("files", {}).items()}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Manifest:
        return cls(**d)


# ---- Nguồn ---------------------------------------------------------------------------------

def resolve_source(cfg: Config) -> Path:
    """Thư mục hoặc file zip chứa CSV gốc.

    Thứ tự: `FRAUD_RAW_DIR` > `paths.raw_dir` (thư mục có CSV) > `<raw_dir>.zip`.
    """
    tried = []
    env = os.environ.get(RAW_DIR_ENV_VAR)
    if env:
        p = Path(env)
        p = p if p.is_absolute() else ROOT / p
        if p.exists():
            return p
        tried.append(f"{RAW_DIR_ENV_VAR}={p}")
    raw = cfg.paths.raw_dir
    if raw.is_dir() and any(raw.glob("*_transaction.csv")):
        return raw
    tried.append(str(raw))
    zipped = raw.with_name(raw.name + ".zip")
    if zipped.is_file():
        return zipped
    tried.append(str(zipped))
    raise FileNotFoundError("Không tìm thấy dữ liệu gốc. Đã tìm: " + "; ".join(tried))


def _zip_member(zf: zipfile.ZipFile, name: str) -> str:
    for member in zf.namelist():
        if member == name or member.endswith("/" + name):
            return member
    raise FileNotFoundError(f"{name} không có trong {zf.filename}")


@contextmanager
def open_source_file(source: Path, name: str) -> Iterator[IO[bytes]]:
    """Mở một file CSV trong thư mục hoặc trong file zip (chế độ nhị phân)."""
    source = Path(source)
    if source.is_dir():
        path = source / name
        if not path.exists():
            raise FileNotFoundError(f"Không có {path}")
        with path.open("rb") as f:
            yield f
    else:
        with zipfile.ZipFile(source) as zf, zf.open(_zip_member(zf, name)) as f:
            yield f


def file_hash(path: Path | IO[bytes], chunk_size: int = 1 << 20) -> tuple[str, int]:
    """(SHA-256, số byte) của một file hoặc luồng nhị phân, đọc theo khối để không tốn RAM."""
    h = hashlib.sha256()
    n = 0
    if isinstance(path, (str, Path)):
        with Path(path).open("rb") as f:
            return file_hash(f, chunk_size)
    while chunk := path.read(chunk_size):
        h.update(chunk)
        n += len(chunk)
    return h.hexdigest(), n


def source_files(split: str = "train") -> list[str]:
    if split not in SPLITS:
        raise ValueError(f"split phải là một trong {SPLITS}, đang là {split!r}")
    return [TRANSACTION_FILE.format(split=split), IDENTITY_FILE.format(split=split)]


def source_info(source: Path, split: str = "train") -> dict[str, Any]:
    """Loại nguồn, tên (không ghi đường dẫn tuyệt đối) và hash + kích thước từng file CSV."""
    files = {}
    for name in source_files(split):
        with open_source_file(source, name) as f:
            sha, n = file_hash(f)
        files[name] = {"sha256": sha, "bytes": n}
    return {"kind": "dir" if Path(source).is_dir() else "zip", "name": Path(source).name, "files": files}


def make_snapshot_id(source: dict[str, Any], split: str = "train") -> str:
    """12 ký tự đầu của SHA-256 trên (hash các file nguồn, phiên bản schema, split)."""
    key = {
        "files": {k: v["sha256"] for k, v in sorted(source["files"].items())},
        "schema_version": schema.SCHEMA_VERSION,
        "split": split,
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


# ---- Đọc, nối, ép kiểu ---------------------------------------------------------------------

def read_raw(source: Path, split: str = "train") -> pd.DataFrame:
    """Đọc transaction + identity của `split` từ thư mục hoặc file zip, nối và sắp theo thời gian.

    Kiểu để nguyên như pandas đọc (ép kiểu ở `normalize`). Identity có `TransactionID` trùng -> ValueError.
    `df.attrs` giữ số dòng identity và số dòng identity không khớp giao dịch nào.
    """
    tx_name, id_name = source_files(split)
    with open_source_file(source, tx_name) as f:
        tx = pd.read_csv(f)
    with open_source_file(source, id_name) as f:
        idn = pd.read_csv(f)
    # File test của Kaggle dùng tên "id-01", file train dùng "id_01" -> thống nhất về "id_01"
    idn.columns = [c.replace("-", "_") for c in idn.columns]
    if schema.ID_COL in idn.columns and idn[schema.ID_COL].duplicated().any():
        n = int(idn[schema.ID_COL].duplicated().sum())
        raise ValueError(f"{id_name}: {n} TransactionID bị trùng, không nối được")
    df = tx.merge(idn, on=schema.ID_COL, how="left", validate="many_to_one")
    if schema.TIME_COL in df.columns and pd.api.types.is_numeric_dtype(df[schema.TIME_COL]):
        df = df.sort_values(schema.TIME_COL, kind="stable")
    df = df.reset_index(drop=True)
    df.attrs["n_rows_identity"] = len(idn)
    df.attrs["n_identity_unmatched"] = int((~idn[schema.ID_COL].isin(tx[schema.ID_COL])).sum())
    return df


def _cast(s: pd.Series, dtype: str) -> pd.Series:
    """Ép một cột về `dtype`; không ép được thì để nguyên cho bước validate báo lỗi."""
    if dtype == "object":
        # Cột chuỗi mà toàn ô thiếu thì pandas đọc thành float64
        return s.astype(object) if s.isna().all() and s.dtype != object else s
    if s.dtype == dtype:
        return s
    try:
        if dtype.startswith("int"):
            if s.isna().any():
                return s
            values = s.to_numpy()
            if values.dtype.kind == "f" and not np.array_equal(values, np.floor(values)):
                return s
        return s.astype(dtype)
    except (TypeError, ValueError, OverflowError):
        return s


def normalize(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Ép kiểu theo `schema.DTYPES`, giữ cột của schema theo thứ tự schema. Trả về (df, cột lạ đã bỏ).

    Số thực đọc thành float64 rồi mới ép float32, giống `_reduce_memory` của pilot.
    """
    extra = [c for c in df.columns if c not in schema.DTYPES]
    cols = [c for c in schema.ALL_COLS if c in df.columns]
    out = pd.DataFrame({c: _cast(df[c], schema.DTYPES[c]) for c in cols}, index=df.index)
    out.attrs = dict(df.attrs)
    return out, extra


# ---- Snapshot ------------------------------------------------------------------------------

def _code_commit() -> str | None:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:12]
    try:
        res = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5, check=True)
        return res.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _versions() -> dict[str, str]:
    import pandera
    import pyarrow

    return {"pandas": pd.__version__, "pyarrow": pyarrow.__version__, "pandera": pandera.__version__,
            "numpy": np.__version__}


def build_manifest(df: pd.DataFrame, snapshot_id: str, split: str, source: dict[str, Any],
                   extra_columns: list[str]) -> Manifest:
    """Manifest cho một bảng đã ép kiểu (chưa có phần `data`, điền khi ghi)."""
    from src.data.validate import profile

    p = profile(df)
    return Manifest(
        snapshot_id=snapshot_id,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        schema_version=schema.SCHEMA_VERSION,
        split=split,
        source=source,
        n_rows=len(df),
        n_cols=df.shape[1],
        n_rows_identity=int(df.attrs.get("n_rows_identity", 0)),
        n_identity_unmatched=int(df.attrs.get("n_identity_unmatched", 0)),
        identity_coverage=p["identity_coverage"],
        time_range=p["time_range"],
        fraud_rate=p["fraud_rate"],
        extra_columns=list(extra_columns),
        missing_columns=[c for c in schema.ALL_COLS if c not in df.columns
                         and not (split == "test" and c == schema.TARGET_COL)],
        code_commit=_code_commit(),
        versions=_versions(),
    )


def write_snapshot(df: pd.DataFrame, out_dir: Path, manifest: Manifest) -> Path:
    """Ghi `data.parquet` và `manifest.json` vào `out_dir/<snapshot_id>/`, trả về thư mục đó.

    Ghi vào thư mục tạm rồi đổi tên, nên lần chạy bị ngắt không để lại snapshot dở.
    """
    out_dir = Path(out_dir)
    final = out_dir / manifest.snapshot_id
    tmp = out_dir / f"{manifest.snapshot_id}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    data_path = tmp / DATA_FILE
    df.to_parquet(data_path, engine="pyarrow", compression="zstd", index=False)
    sha, n = file_hash(data_path)
    manifest.data = {"file": DATA_FILE, "sha256": sha, "bytes": n}
    (tmp / MANIFEST_FILE).write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


def read_manifest(snapshot_dir: Path) -> Manifest:
    return Manifest.from_dict(json.loads((Path(snapshot_dir) / MANIFEST_FILE).read_text(encoding="utf-8")))


def read_snapshot(snapshot_dir: Path, columns: list[str] | None = None) -> tuple[pd.DataFrame, Manifest]:
    """Đọc lại một snapshot đã ghi (có thể chỉ đọc một số cột).

    Ô thiếu ở cột chuỗi được đưa về `NaN` (Parquet trả `None`) để giống hệt bảng đọc từ CSV.
    """
    snapshot_dir = Path(snapshot_dir)
    manifest = read_manifest(snapshot_dir)
    df = pd.read_parquet(snapshot_dir / DATA_FILE, engine="pyarrow", columns=columns)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].mask(df[c].isna(), np.nan)
    return df, manifest


def snapshot_is_intact(snapshot_dir: Path) -> bool:
    """Có đủ manifest và data.parquet, và hash của data.parquet khớp manifest."""
    snapshot_dir = Path(snapshot_dir)
    if not (snapshot_dir / MANIFEST_FILE).exists() or not (snapshot_dir / DATA_FILE).exists():
        return False
    try:
        manifest = read_manifest(snapshot_dir)
    except (ValueError, TypeError, KeyError):
        return False
    return file_hash(snapshot_dir / DATA_FILE)[0] == manifest.data.get("sha256")


def write_latest(cfg: Config, snapshot_id: str) -> None:
    from src.data.validate import write_json_if_changed

    write_json_if_changed({"snapshot_id": snapshot_id}, cfg.paths.validated_dir / LATEST_FILE)


def clear_latest(cfg: Config, snapshot_id: str) -> None:
    """Bỏ con trỏ `latest.json` nếu nó đang trỏ vào `snapshot_id` (snapshot vừa bị cách ly)."""
    path = cfg.paths.validated_dir / LATEST_FILE
    if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("snapshot_id") == snapshot_id:
        path.unlink()


def snapshot_dir(cfg: Config, snapshot_id: str | None = None) -> Path:
    """Thư mục của `snapshot_id`, hoặc của snapshot trong `latest.json` nếu không truyền."""
    if snapshot_id is None:
        path = cfg.paths.validated_dir / LATEST_FILE
        if not path.exists():
            raise FileNotFoundError(f"Chưa có snapshot nào ({path} không tồn tại); chạy bước ingest trước")
        snapshot_id = json.loads(path.read_text(encoding="utf-8"))["snapshot_id"]
    d = cfg.paths.validated_dir / snapshot_id
    if not d.exists():
        quarantined = cfg.paths.quarantine_dir / snapshot_id
        hint = f" (đã bị cách ly ở {quarantined})" if quarantined.exists() else ""
        raise FileNotFoundError(f"Không có snapshot {d}{hint}")
    return d


def ingest(cfg: Config, split: str = "train") -> Manifest:
    """Chạy cả bước ingest theo config; trả về manifest của snapshot (mới hoặc đã có)."""
    source = resolve_source(cfg)
    info = source_info(source, split)
    snapshot_id = make_snapshot_id(info, split)
    target = cfg.paths.validated_dir / snapshot_id
    if snapshot_is_intact(target) and read_manifest(target).source_hashes == {
            k: v["sha256"] for k, v in info["files"].items()}:
        log.info("Snapshot %s đã có, cùng hash nguồn: bỏ qua ingest", snapshot_id)
        write_latest(cfg, snapshot_id)
        return read_manifest(target)
    log.info("Đọc %s từ %s", split, source)
    df, extra = normalize(read_raw(source, split))
    manifest = build_manifest(df, snapshot_id, split, info, extra)
    out = write_snapshot(df, cfg.paths.validated_dir, manifest)
    write_latest(cfg, snapshot_id)
    log.info("Đã ghi snapshot %s: %d dòng, %d cột", out, manifest.n_rows, manifest.n_cols)
    return manifest
