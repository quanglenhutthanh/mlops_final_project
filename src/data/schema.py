"""Hợp đồng dữ liệu (pandera), dùng chung cho pipeline và API.

Trách nhiệm:
- Mô tả cột, kiểu và ràng buộc của bảng giao dịch đã nối (transaction + identity, 434 cột).
- Lỗi cứng nằm ở đây (thiếu cột, sai kiểu, ô thiếu ở cột khoá, nhãn ngoài {0, 1}, TransactionID trùng,
  thời gian / số tiền / card1 không hợp lệ). Cảnh báo (cột lạ, tỉ lệ thiếu, giá trị phân loại mới...)
  nằm ở `validate.py`.
- Có phiên bản (`SCHEMA_VERSION`); mỗi snapshot và mỗi mô hình ghi lại phiên bản schema đã dùng.

Muốn đổi schema (giai đoạn thử nghiệm, nhóm chưa chốt): sửa các bảng khai báo ở đầu file
(`STR_COLS`, `INT_DTYPES`, `NON_NULL_COLS`, `KNOWN_VALUES`, danh sách cột) rồi tăng `SCHEMA_VERSION`.
Thêm / bỏ cột thì sửa cả danh sách cột trong `scripts/make_fixture.py` (có test bắt hai bên khớp nhau).

Danh sách cột dưới đây là tên cột thật của IEEE-CIS.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandera.pandas as pa

if TYPE_CHECKING:
    import pandas as pd

SCHEMA_VERSION = "1"

ID_COL = "TransactionID"
TIME_COL = "TransactionDT"
TARGET_COL = "isFraud"
AMOUNT_COL = "TransactionAmt"

# Cột chính của bảng transaction
CARD_COLS = [f"card{i}" for i in range(1, 7)]
ADDR_COLS = ["addr1", "addr2", "dist1", "dist2"]
EMAIL_COLS = ["P_emaildomain", "R_emaildomain"]
C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = [f"D{i}" for i in range(1, 16)]
M_COLS = [f"M{i}" for i in range(1, 10)]
V_COLS = [f"V{i}" for i in range(1, 340)]
TRANSACTION_COLS = (
    [ID_COL, TARGET_COL, TIME_COL, AMOUNT_COL, "ProductCD"]
    + CARD_COLS + ADDR_COLS + EMAIL_COLS + C_COLS + D_COLS + M_COLS + V_COLS
)

# Cột của bảng identity (đã thống nhất "id-01" -> "id_01")
ID_COLS = [f"id_{i:02d}" for i in range(1, 39)]
IDENTITY_COLS = [ID_COL] + ID_COLS + ["DeviceType", "DeviceInfo"]
IDENTITY_FEATURE_COLS = IDENTITY_COLS[1:]

# Toàn bộ cột của bảng đã nối, theo đúng thứ tự lưu trong snapshot
ALL_COLS = TRANSACTION_COLS + IDENTITY_FEATURE_COLS

# Cột tối thiểu mà feature cần (uid = card1 + addr1 + ngày - D1); API cũng bắt buộc các cột này
KEY_COLUMNS = [ID_COL, TIME_COL, AMOUNT_COL, "ProductCD", "card1", "addr1", "D1"]

# ---- Kiểu ----------------------------------------------------------------------------------
# Cột chuỗi (giữ dtype object, NaN là ô thiếu)
ID_STR_COLS = ["id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29", "id_30", "id_31",
               "id_33", "id_34", "id_35", "id_36", "id_37", "id_38"]
STR_COLS = (["ProductCD", "card4", "card6"] + EMAIL_COLS + M_COLS + ID_STR_COLS
            + ["DeviceType", "DeviceInfo"])
# Cột số nguyên (không được thiếu); kiểu cố định, không hạ kiểu theo dữ liệu
INT_DTYPES = {ID_COL: "int64", TIME_COL: "int64", "card1": "int64", TARGET_COL: "int8"}
# Mọi cột còn lại là số thực float32 (như `_reduce_memory` của pilot)
FLOAT_DTYPE = "float32"
DTYPES: dict[str, str] = {
    c: ("object" if c in STR_COLS else INT_DTYPES.get(c, FLOAT_DTYPE)) for c in ALL_COLS
}

# ---- Ràng buộc -----------------------------------------------------------------------------
# Không được có ô thiếu (lỗi cứng `null_in_key`)
NON_NULL_COLS = [ID_COL, TIME_COL, TARGET_COL, AMOUNT_COL, "ProductCD", "card1"]

# Tập giá trị đã thấy trong dữ liệu thật; giá trị ngoài tập chỉ là cảnh báo (validate.py)
KNOWN_VALUES: dict[str, set[str]] = {
    "ProductCD": {"W", "H", "C", "S", "R"},
    "card4": {"visa", "mastercard", "american express", "discover"},
    "card6": {"debit", "credit", "debit or credit", "charge card"},
    "DeviceType": {"mobile", "desktop"},
    **{c: {"T", "F"} for c in M_COLS if c != "M4"},
    "M4": {"M0", "M1", "M2"},
}


def _amount_ok(s: pd.Series) -> pd.Series:
    return np.isfinite(s) & (s > 0)


# Kiểm tra theo cột; `name` là mã lỗi trong báo cáo (validate.Issue.rule)
_CHECKS: dict[str, list[pa.Check]] = {
    TARGET_COL: [pa.Check(lambda s: s.isin([0, 1]), name="bad_target")],
    TIME_COL: [pa.Check(lambda s: s >= 0, name="bad_time")],
    AMOUNT_COL: [pa.Check(_amount_ok, name="bad_amount")],
    "card1": [pa.Check(lambda s: s >= 0, name="bad_card1")],
}


def required_columns(
    require_target: bool = True, strict_columns: bool = True, full: bool = True
) -> list[str]:
    """Cột bắt buộc có mặt. `strict_columns=False` hoặc `full=False`: chỉ cột khoá (+ nhãn)."""
    cols = list(ALL_COLS) if full and strict_columns else list(KEY_COLUMNS) + [TARGET_COL]
    if not require_target:
        cols = [c for c in cols if c != TARGET_COL]
    return cols


def transaction_schema(
    require_target: bool = True, strict_columns: bool = True, full: bool = True
) -> pa.DataFrameSchema:
    """Schema của bảng đã nối.

    - `require_target=False`: dữ liệu lúc serving (chưa có nhãn).
    - `strict_columns=False`: chỉ cột khoá bắt buộc có mặt (giai đoạn thử nghiệm, xem config).
    - `full=False`: như `strict_columns=False`, dùng cho API (giai đoạn 4).
    Cột lạ không phải lỗi ở đây (`strict=False`); `validate.py` báo cảnh báo.
    """
    required = set(required_columns(require_target, strict_columns, full))
    columns: dict[str, pa.Column] = {}
    for col in ALL_COLS:
        dtype = DTYPES[col]
        columns[col] = pa.Column(
            dtype,
            nullable=col not in NON_NULL_COLS,
            unique=col == ID_COL,
            coerce=dtype != "object",
            required=col in required,
            checks=_CHECKS.get(col),
        )
    return pa.DataFrameSchema(columns, strict=False, name=f"ieee_cis_v{SCHEMA_VERSION}")


def schema_failures(
    df: pd.DataFrame, require_target: bool = True, strict_columns: bool = True, full: bool = True
) -> pd.DataFrame | None:
    """Chạy schema (lazy, gom mọi lỗi, không sao chép df); trả bảng `failure_cases` hoặc None nếu đạt."""
    schema = transaction_schema(require_target, strict_columns, full)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # cảnh báo nội bộ của pandera khi gom lỗi
            schema.validate(df, lazy=True, inplace=True)
    except pa.errors.SchemaErrors as exc:
        return exc.failure_cases
    return None


def check_schema(
    df: pd.DataFrame, require_target: bool = True, strict_columns: bool = True, full: bool = True
) -> pd.DataFrame:
    """Kiểm tra `df` theo schema (lazy, gom mọi lỗi); trả về bản đã ép kiểu, lỗi thì raise `SchemaErrors`."""
    schema = transaction_schema(require_target, strict_columns, full)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return schema.validate(df, lazy=True)
