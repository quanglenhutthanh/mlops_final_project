"""Chia train / validation / test theo thời gian.

Trách nhiệm:
- Tính ba mốc thời gian từ tỉ lệ trong `config.split` (`compute_split`): vị trí cắt theo số dòng như pilot
  (`int(n * train)`, `int(n * (train + validation))`), rồi lấy `TransactionDT` tại vị trí đó làm mốc.
  Chia theo giá trị thời gian, nên các dòng trùng giây ở mốc đi cùng nhau về tập sau:
  max(train) < min(validation) <= max(validation) < min(test). Không xáo trộn.
- Lưu mốc vào `<snapshot>/split.json` (`write_split`), không ghi ba file dữ liệu riêng: feature chỉ-quá-khứ
  (giai đoạn 2) tính trên cả bảng theo thứ tự thời gian rồi mới cắt bằng `time_split(df, spec)`.
- Sinh fold thời gian kiểu expanding window để đo độ ổn định (như `common/data.time_folds`);
  chỉ truyền phần train + validation, không truyền test.

Bộ tiền xử lý và feature chỉ được fit trên phần train trả về từ đây.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from src.config import SplitConfig

if TYPE_CHECKING:
    from src.config import Config

log = logging.getLogger(__name__)

SPLIT_FILE = "split.json"


class Splits(NamedTuple):
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame  # rỗng nếu split.test = 0


@dataclass
class SplitSpec:
    """Ba mốc thời gian: train = DT < validation_start; test = DT >= test_start (None nếu không có test)."""

    validation_start: int
    test_start: int | None
    end: int
    fractions: dict[str, float]
    snapshot_id: str | None = None
    sets: dict[str, dict[str, Any]] = field(default_factory=dict)  # số dòng, khoảng thời gian, tỉ lệ fraud

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SplitSpec:
        return cls(**d)


def _cut(n: int, frac: float) -> int:
    # round để 0.7 + 0.15 = 0.8499999999999999 vẫn cắt ở đúng vị trí của 0.85
    return int(n * round(frac, 9))


def _set_stats(part: pd.DataFrame, time_col: str, target_col: str) -> dict[str, Any]:
    t = part[time_col]
    return {
        "n_rows": len(part),
        "time_range": [int(t.min()), int(t.max())] if len(part) else None,
        "fraud_rate": (round(float(part[target_col].mean()), 6)
                       if target_col in part.columns and len(part) else None),
    }


def compute_split(
    df: pd.DataFrame,
    split: SplitConfig,
    time_col: str = "TransactionDT",
    target_col: str = "isFraud",
    snapshot_id: str | None = None,
) -> SplitSpec:
    """Tính ba mốc thời gian theo tỉ lệ của `split`; tập train hoặc validation rỗng -> ValueError."""
    dt = np.sort(df[time_col].to_numpy())
    n = len(dt)
    if n == 0:
        raise ValueError("Không chia được bảng rỗng")
    i_val = _cut(n, split.train)
    i_test = _cut(n, split.train + split.validation)
    validation_start = int(dt[min(i_val, n - 1)])
    test_start = int(dt[i_test]) if split.test > 0 and i_test < n else None
    spec = SplitSpec(
        validation_start=validation_start,
        test_start=test_start,
        end=int(dt[-1]),
        fractions={"train": split.train, "validation": split.validation, "test": split.test},
        snapshot_id=snapshot_id,
    )
    parts = time_split(df, spec, time_col)
    if len(parts.train) == 0 or len(parts.validation) == 0:
        raise ValueError(f"Tập train hoặc validation rỗng (mốc {validation_start}, {test_start}); "
                         "dữ liệu quá ít hoặc trùng thời gian quá nhiều")
    spec.sets = {name: _set_stats(part, time_col, target_col) for name, part in parts._asdict().items()}
    return spec


def time_split(df: pd.DataFrame, split: SplitSpec | SplitConfig, time_col: str = "TransactionDT") -> Splits:
    """Chia `df` theo thời gian. Nhận mốc đã tính (`SplitSpec`) hoặc tỉ lệ (`SplitConfig`, tính mốc trước).

    Giữ nguyên thứ tự dòng và index của `df`.
    """
    spec = split if isinstance(split, SplitSpec) else compute_split(df, split, time_col)
    t = df[time_col]
    is_train = t < spec.validation_start
    is_test = t >= spec.test_start if spec.test_start is not None else pd.Series(False, index=df.index)
    is_val = ~is_train & ~is_test
    return Splits(df[is_train].copy(), df[is_val].copy(), df[is_test].copy())


def time_folds(
    df: pd.DataFrame, n_folds: int = 3, time_col: str = "TransactionDT"
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Các cặp (chỉ số train, chỉ số validation) kiểu expanding window (giống `common/data.time_folds`).

    Dữ liệu được cắt thành n_folds + 1 đoạn liên tiếp theo thời gian; fold k: train = đoạn 0..k,
    validation = đoạn k+1. Chỉ số là vị trí trong `df` đã sắp theo thời gian.
    """
    n = len(df)
    bounds = np.linspace(0, n, n_folds + 2).astype(int)
    return [(np.arange(0, bounds[k + 1]), np.arange(bounds[k + 1], bounds[k + 2])) for k in range(n_folds)]


def split_from_config(df: pd.DataFrame, cfg: Config) -> Splits:
    """Chia theo `cfg.split` và `cfg.columns.time`."""
    return time_split(df, cfg.split, cfg.columns.time)


def write_split(spec: SplitSpec, path: Path) -> Path:
    from src.data.validate import write_json_if_changed

    return write_json_if_changed(spec.to_dict(), Path(path))


def read_split(path: Path) -> SplitSpec:
    return SplitSpec.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def run_split(cfg: Config, snapshot_id: str | None = None) -> SplitSpec:
    """Bước split của pipeline: chỉ chạy trên snapshot đã đạt kiểm tra; ghi `<snapshot>/split.json`."""
    from src.data import ingest
    from src.data.validate import REPORT_FILE, read_report

    snap = ingest.snapshot_dir(cfg, snapshot_id)
    report_path = snap / REPORT_FILE
    if not report_path.exists() or not read_report(report_path).passed:
        raise RuntimeError(f"Snapshot {snap.name} chưa đạt kiểm tra dữ liệu; chạy bước validate trước")
    df, manifest = ingest.read_snapshot(snap, columns=[cfg.columns.time, cfg.columns.target])
    spec = compute_split(df, cfg.split, cfg.columns.time, cfg.columns.target,
                         snapshot_id=manifest.snapshot_id)
    write_split(spec, snap / SPLIT_FILE)
    log.info("Chia tập: %s", {k: v["n_rows"] for k, v in spec.sets.items()})
    return spec


def load_splits(cfg: Config, snapshot_id: str | None = None) -> tuple[Splits, SplitSpec]:
    """Đọc snapshot và `split.json` rồi cắt thành ba tập (cho giai đoạn 2-3)."""
    from src.data import ingest

    snap = ingest.snapshot_dir(cfg, snapshot_id)
    df, _ = ingest.read_snapshot(snap)
    spec = read_split(snap / SPLIT_FILE)
    return time_split(df, spec, cfg.columns.time), spec
