"""Chạy các bước của pipeline theo thứ tự: `python -m src.pipeline [--steps ...] [--config ...]`.

Các bước (mỗi bước đọc đầu ra của bước trước từ đĩa, nên chạy lại được từng bước):
1. `ingest`   — đọc CSV gốc, nối bảng, ghi Parquet + manifest (`src.data.ingest`)
2. `validate` — kiểm tra hợp đồng dữ liệu, cách ly lô lỗi (`src.data.validate`)
3. `split`    — chia train / validation / test theo thời gian (`src.data.split`)
4. `features` — tính feature không cần fit (`src.features.build`)
5. `train`    — fit pipeline feature + mô hình, log MLflow (`src.model.train`)
6. `evaluate` — đánh giá trên test một lần, cổng chất lượng (`src.model.evaluate`)
7. `explain`  — SHAP và fairness (`src.model.explain`, `src.model.fairness`)

Trả về mã thoát 1 nếu dữ liệu không đạt kiểm tra hoặc mô hình không qua cổng chất lượng.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.config import Config

STEPS: tuple[str, ...] = ("ingest", "validate", "split", "features", "train", "evaluate", "explain")
DATA_STEPS: tuple[str, ...] = ("ingest", "validate", "split")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m src.pipeline", description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=None, help="file cấu hình (mặc định config.yaml)")
    parser.add_argument(
        "--steps",
        default=",".join(STEPS),
        help=f"các bước cần chạy, cách nhau bằng dấu phẩy (mặc định: {','.join(STEPS)})",
    )
    args = parser.parse_args(argv)
    args.steps = tuple(s.strip() for s in args.steps.split(",") if s.strip())
    unknown = [s for s in args.steps if s not in STEPS]
    if unknown:
        parser.error(f"bước không tồn tại: {', '.join(unknown)}")
    return args


def run(cfg: Config, steps: tuple[str, ...] = STEPS) -> int:
    """Chạy các bước trong `steps` theo thứ tự của `STEPS`; trả về mã thoát."""
    raise NotImplementedError("Giai đoạn 1-3")


def main(argv: list[str] | None = None) -> int:
    from src.config import load_config

    args = parse_args(argv)
    return run(load_config(args.config), args.steps)


if __name__ == "__main__":
    sys.exit(main())
