"""Kiểm tra dữ liệu: lỗi cứng dừng pipeline, cảnh báo cho qua nhưng ghi lại.

Trách nhiệm:
- Gọi `schema.check_schema` để bắt lỗi cứng.
- Kiểm tra mềm: cột lạ, tỉ lệ thiếu so với mốc, tỉ lệ fraud bất thường, khoảng thời gian.
- Lô không đạt được chép sang `paths.quarantine_dir` kèm báo cáo, không đi tiếp.
- Ghi báo cáo kiểm tra (JSON) vào `paths.reports_dir`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from src.config import Config


@dataclass
class ValidationReport:
    n_rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


def check_hard(df: pd.DataFrame) -> list[str]:
    """Lỗi cứng: thiếu cột, sai kiểu, nhãn ngoài {0, 1}, ID trùng, thời gian không hợp lệ."""
    raise NotImplementedError("Giai đoạn 1")


def check_soft(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> list[str]:
    """Cảnh báo: cột lạ, tỉ lệ thiếu hoặc tỉ lệ fraud lệch nhiều so với `reference`."""
    raise NotImplementedError("Giai đoạn 1")


def validate(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> ValidationReport:
    """Chạy cả hai loại kiểm tra, trả về báo cáo."""
    raise NotImplementedError("Giai đoạn 1")


def quarantine(df: pd.DataFrame, report: ValidationReport, out_dir: Path) -> Path:
    """Chép lô không đạt và báo cáo vào vùng cách ly; trả về thư mục đã ghi."""
    raise NotImplementedError("Giai đoạn 1")


def write_report(report: ValidationReport, path: Path) -> Path:
    """Ghi báo cáo kiểm tra ra JSON."""
    raise NotImplementedError("Giai đoạn 1")


def run_validation(df: pd.DataFrame, cfg: Config) -> ValidationReport:
    """Bước validate của pipeline: kiểm tra, ghi báo cáo, cách ly nếu không đạt."""
    raise NotImplementedError("Giai đoạn 1")
