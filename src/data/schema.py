"""Hợp đồng dữ liệu (pandera), dùng chung cho pipeline và API.

Trách nhiệm:
- Mô tả cột bắt buộc, kiểu, khoảng giá trị và tập giá trị của bảng giao dịch đã nối.
- Phân biệt lỗi cứng (thiếu cột, sai kiểu, nhãn ngoài {0, 1}, TransactionID trùng)
  với cảnh báo (cột lạ, tỉ lệ thiếu tăng bất thường) — phần cảnh báo nằm ở `validate.py`.
- Có phiên bản (`SCHEMA_VERSION`); mỗi mô hình ghi lại phiên bản schema nó được train.

Danh sách cột dưới đây là tên cột thật của IEEE-CIS; `scripts/make_fixture.py` sinh dữ liệu
giả lập theo đúng các tên này.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
    import pandera.pandas as pa

SCHEMA_VERSION = "0"  # tăng lên "1" khi schema thật được viết ở giai đoạn 1

ID_COL = "TransactionID"
TIME_COL = "TransactionDT"
TARGET_COL = "isFraud"

# Cột chính của bảng transaction
CARD_COLS = [f"card{i}" for i in range(1, 7)]
ADDR_COLS = ["addr1", "addr2", "dist1", "dist2"]
EMAIL_COLS = ["P_emaildomain", "R_emaildomain"]
C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = [f"D{i}" for i in range(1, 16)]
M_COLS = [f"M{i}" for i in range(1, 10)]
V_COLS = [f"V{i}" for i in range(1, 340)]
TRANSACTION_COLS = (
    [ID_COL, TARGET_COL, TIME_COL, "TransactionAmt", "ProductCD"]
    + CARD_COLS + ADDR_COLS + EMAIL_COLS + C_COLS + D_COLS + M_COLS + V_COLS
)

# Cột của bảng identity (đã thống nhất "id-01" -> "id_01")
ID_COLS = [f"id_{i:02d}" for i in range(1, 39)]
IDENTITY_COLS = [ID_COL] + ID_COLS + ["DeviceType", "DeviceInfo"]

# Cột tối thiểu mà feature cần (uid = card1 + addr1 + ngày - D1); API cũng bắt buộc các cột này
KEY_COLUMNS = [ID_COL, TIME_COL, "TransactionAmt", "ProductCD", "card1", "addr1", "D1"]


def transaction_schema(require_target: bool = True) -> pa.DataFrameSchema:
    """Schema của bảng đã nối. `require_target=False` cho dữ liệu lúc serving (chưa có nhãn)."""
    raise NotImplementedError("Giai đoạn 1")


def check_schema(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Kiểm tra `df` theo schema (lazy, gom mọi lỗi); trả về df đã ép kiểu, lỗi thì raise."""
    raise NotImplementedError("Giai đoạn 1")
