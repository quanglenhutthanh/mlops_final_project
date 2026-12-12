"""Phát lại giao dịch và nhãn vào API để demo dashboard và cảnh báo (giai đoạn 5).

Dự kiến:
- Đọc một lát thời gian của tập test (hoặc dữ liệu giả lập), gửi từng giao dịch vào `/predict`
  theo nhịp đặt trước (tăng tốc so với thời gian thật).
- Sau một độ trễ, gửi nhãn thật vào `/feedback` để có số đo tầng mô hình.
- Tuỳ chọn làm lệch dữ liệu (đổi phân phối TransactionAmt, bỏ trống cột) để kích cảnh báo drift.

Chạy: `python scripts/replay.py --url http://localhost:8000 --rate 20 [--drift amount]`.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raise NotImplementedError("Giai đoạn 5")


def replay(url: str, data_path: Path, rate: float, feedback_delay: float, drift: str | None) -> None:
    """Gửi giao dịch vào `/predict` và nhãn vào `/feedback` theo nhịp `rate` (giao dịch/giây)."""
    raise NotImplementedError("Giai đoạn 5")


def main(argv: list[str] | None = None) -> int:
    raise NotImplementedError("Giai đoạn 5")


if __name__ == "__main__":
    raise SystemExit(main())
