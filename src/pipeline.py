"""Chạy các bước của pipeline theo thứ tự: `python -m src.pipeline [--steps ...] [--config ...]`.

Các bước (mỗi bước đọc đầu ra của bước trước từ đĩa, nên chạy lại được từng bước):
1. `ingest`   — đọc CSV gốc, nối bảng, ghi Parquet + manifest (`src.data.ingest`)
2. `validate` — kiểm tra hợp đồng dữ liệu, cách ly lô lỗi (`src.data.validate`)
3. `split`    — tính mốc chia train / validation / test theo thời gian, lưu `split.json` (`src.data.split`)
4. `features` — tính feature không cần fit trên cả snapshot, ghi `data/features/` (`src.features.build`)
5. `train`    — fit pipeline feature + mô hình, log MLflow (`src.model.train`)
6. `evaluate` — đánh giá trên test một lần, cổng chất lượng (`src.model.evaluate`)
7. `explain`  — SHAP và fairness (`src.model.explain`, `src.model.fairness`)

Mã thoát: 0 xong; 1 dữ liệu không đạt kiểm tra hoặc mô hình không qua cổng chất lượng;
2 bước chưa được cài (giai đoạn sau) hoặc lỗi khi chạy một bước.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.config import Config

log = logging.getLogger("src.pipeline")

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
    from src.data import ingest, split, validate
    from src.features import build

    for step in (s for s in STEPS if s in steps):
        log.info("== Bước %s ==", step)
        try:
            if step == "ingest":
                ingest.ingest(cfg)
            elif step == "validate":
                if not validate.run_validation(cfg).passed:
                    return 1
            elif step == "split":
                split.run_split(cfg)
            elif step == "features":
                build.run_feature_step(cfg)
            else:
                log.error("Bước %s chưa được cài (giai đoạn 3)", step)
                return 2
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            log.error("Bước %s lỗi: %s", step, exc)
            return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    from src.config import load_config

    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return run(load_config(args.config), args.steps)


if __name__ == "__main__":
    sys.exit(main())
