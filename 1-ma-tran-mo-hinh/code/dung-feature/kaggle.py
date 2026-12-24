"""Bộ feature `kaggle_263_magic`: feature engineering của notebook Kaggle "XGB Fraud with Magic".

Chuyển từ `pilot/08_kaggle_pipeline.py` (cùng công thức, cùng tên và thứ tự cột với notebook gốc).

CÓ NHÌN TƯƠNG LAI khi tính theo batch: thống kê nhóm (theo card1, card1_addr1, uid...) của một giao dịch
được tính trên MỌI giao dịch cùng nhóm trong dữ liệu truyền vào, kể cả giao dịch xảy ra sau nó. Đây là
cách của notebook và là cách dùng lúc train. Lúc phục vụ, cùng công thức được tính trên các giao dịch
đã đến (sổ cập nhật theo từng giao dịch, `kaggle_state.py`); hai bản chỉ trùng nhau ở giao dịch cuối
cùng của mỗi nhóm. Xem `pilot/08_report.md`.

Ba lớp:
1. `KaggleEncoder` (cần fit, đóng băng sau khi fit): bảng mã cột chuỗi, min từng cột số, bảng mã của
   `card1_addr1` và `card1_addr1_P_emaildomain`. `encode` biến bảng thô thành bảng "base": 213 cột đã
   chuẩn hóa như cell 7 và 9 của notebook, thêm `cents`, `DT_M`, `outsider15`, hai cột mã ghép và các
   cột key `_k_*` để gom nhóm.
2. `group_features`: tần suất, mean / std và số giá trị khác nhau theo nhóm, tính trên cả bảng base.
3. `assemble`: ghép base + feature nhóm, chọn đúng 216 hoặc 263 cột theo thứ tự của notebook.

`kaggle_features` gói cả ba lớp cho một hoặc nhiều bảng (vd train + dữ liệu không nhãn).
Không lớp nào dùng nhãn.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import ALL_COLS, AMOUNT_COL, DTYPES, TIME_COL

DAY = 86_400
START_DATE = pd.Timestamp("2017-11-30")   # mốc notebook dùng để đổi TransactionDT ra tháng
ENCODER_FORMAT = 1

# ---- Cột notebook đọc (cell 3): 53 cột đầu, 121 cột V đã chọn, toàn bộ cột identity ---------------
_V_KEEP = (
    1, 3, 4, 6, 8, 11, 13, 14, 17, 20, 23, 26, 27, 30, 36, 37, 40, 41, 44, 47, 48,
    54, 56, 59, 62, 65, 67, 68, 70, 76, 78, 80, 82, 86, 88, 89, 91,
    107, 108, 111, 115, 117, 120, 121, 123, 124, 127, 129, 130, 136,
    138, 139, 142, 147, 156, 162, 165, 160, 166, 178, 176, 173, 182,
    187, 203, 205, 207, 215, 169, 171, 175, 180, 185, 188, 198, 210, 209,
    218, 223, 224, 226, 228, 229, 235, 240, 258, 257, 253, 252, 260, 261,
    264, 266, 267, 274, 277, 220, 221, 234, 238, 250, 271,
    294, 284, 285, 286, 291, 297, 303, 305, 307, 309, 310, 320,
    281, 283, 289, 296, 301, 314,
)
_WANTED = (
    {TIME_COL, AMOUNT_COL, "ProductCD", "addr1", "addr2", "dist1", "dist2", "P_emaildomain", "R_emaildomain",
     "DeviceType", "DeviceInfo"}
    | {f"card{i}" for i in range(1, 7)} | {f"C{i}" for i in range(1, 15)}
    | {f"D{i}" for i in range(1, 16)} | {f"M{i}" for i in range(1, 10)}
    | {f"V{i}" for i in _V_KEEP} | {f"id_{i:02d}" for i in range(1, 39)}
)
# Theo thứ tự cột của snapshot (= thứ tự file CSV, như `read_csv(usecols=...)` của notebook)
RAW_COLS: tuple[str, ...] = tuple(c for c in ALL_COLS if c in _WANTED)
STR_COLS: tuple[str, ...] = tuple(c for c in RAW_COLS if DTYPES[c] == "object")
# Cột số được dời về >= 0 và điền -1 (cell 9); TransactionAmt và TransactionDT giữ nguyên
SHIFT_COLS: tuple[str, ...] = tuple(
    c for c in RAW_COLS if c not in STR_COLS and c not in (AMOUNT_COL, TIME_COL))
# Cột D được đổi thành "mốc ngày": D - ngày giao dịch (cell 7)
D_NORM_COLS: tuple[str, ...] = tuple(f"D{i}" for i in range(1, 16) if i not in (1, 2, 3, 5, 9))

# ---- Key gom nhóm: tên trong notebook -> cột key trong bảng base ----------------------------------
KEY_COLS: dict[str, str] = {
    "card1": "card1",
    "card1_addr1": "_k_card1_addr1",
    "card1_addr1_P_emaildomain": "_k_card1_addr1_P_emaildomain",
    "uid": "_k_uid",
}
COMBO_COLS: tuple[str, ...] = ("card1_addr1", "card1_addr1_P_emaildomain")

# ---- Feature nhóm, theo đúng thứ tự notebook tạo ra -----------------------------------------------
# ("freq", cột)             -> "<cột>_FE"           tần suất giá trị trên toàn bộ dữ liệu
# ("agg", cột, key, phép)   -> "<cột>_<key>_<phép>" mean / std theo nhóm, bỏ ô thiếu (-1)
# ("nuniq", cột, key)       -> "<key>_<cột>_ct"     số giá trị khác nhau theo nhóm (-1 cũng là một giá trị)
Spec = tuple[str, ...]
_BASIC_KEYS = ("card1", "card1_addr1", "card1_addr1_P_emaildomain")
BASIC_SPECS: tuple[Spec, ...] = (
    *(("freq", c) for c in ("addr1", "card1", "card2", "card3", "P_emaildomain")),
    ("freq", "card1_addr1"), ("freq", "card1_addr1_P_emaildomain"),
    *(("agg", m, k, a) for m in (AMOUNT_COL, "D9", "D11") for k in _BASIC_KEYS for a in ("mean", "std")),
)
MAGIC_SPECS: tuple[Spec, ...] = (
    ("freq", "uid"),
    *(("agg", m, "uid", a) for m in (AMOUNT_COL, "D4", "D9", "D10", "D15") for a in ("mean", "std")),
    *(("agg", f"C{i}", "uid", "mean") for i in range(1, 15) if i != 3),
    *(("agg", f"M{i}", "uid", "mean") for i in range(1, 10)),
    *(("nuniq", m, "uid") for m in ("P_emaildomain", "dist1", "DT_M", "id_02", "cents")),
    ("agg", "C14", "uid", "std"),
    *(("nuniq", m, "uid") for m in ("C13", "V314")),
    *(("nuniq", m, "uid") for m in ("V127", "V136", "V309", "V307", "V320")),
)
# Cột notebook loại khỏi mô hình (cell 15 / 32)
DROP_COLS: frozenset[str] = frozenset(
    [TIME_COL, "D6", "D7", "D8", "D9", "D12", "D13", "D14", "C3", "M5", "id_08", "id_33",
     "card4", "id_07", "id_14", "id_21", "id_30", "id_32", "id_34"]
    + [f"id_{i}" for i in range(22, 28)]
)


def spec_name(spec: Spec) -> str:
    """Tên cột của một feature nhóm, như notebook đặt."""
    if spec[0] == "freq":
        return f"{spec[1]}_FE"
    if spec[0] == "agg":
        return f"{spec[1]}_{spec[2]}_{spec[3]}"
    if spec[0] == "nuniq":
        return f"{spec[2]}_{spec[1]}_ct"
    raise ValueError(f"Loại feature nhóm không hỗ trợ: {spec[0]!r}")


def group_specs(magic: bool = True) -> tuple[Spec, ...]:
    return BASIC_SPECS + MAGIC_SPECS if magic else BASIC_SPECS


def feature_names(magic: bool = True) -> list[str]:
    """Cột đầu vào của mô hình theo thứ tự notebook: 263 cột (có magic) hoặc 216 cột."""
    names = [*RAW_COLS, "cents"]
    basic = [spec_name(s) for s in BASIC_SPECS]
    names += basic[:5] + list(COMBO_COLS) + basic[5:]
    if magic:
        names += [spec_name(s) for s in MAGIC_SPECS] + ["outsider15"]
    return [c for c in names if c not in DROP_COLS]


def _float32_frame(df: pd.DataFrame) -> pd.DataFrame:
    """213 cột thô; cột số ép float32 (kể cả TransactionDT, card1) như notebook đọc CSV."""
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Thiếu {len(missing)} cột thô: {missing[:10]}")
    X = df[list(RAW_COLS)].reset_index(drop=True).copy()
    for c in RAW_COLS:
        if c not in STR_COLS:
            X[c] = X[c].astype("float32")
    # Cell 7: D -> D - ngày giao dịch
    day = X[TIME_COL] / np.float32(DAY)
    for c in D_NORM_COLS:
        X[c] = X[c] - day
    return X


def _codes(labels: list[str], values: pd.Series) -> np.ndarray:
    """Mã = vị trí trong danh sách đã sắp (như `factorize(sort=True)`); thiếu hoặc chưa thấy -> -1."""
    codes = pd.Index(labels, dtype=object).get_indexer(values.astype(object))
    return codes.astype("int16" if len(labels) <= 32000 else "int32")


def _sorted_unique(parts: list[pd.Series]) -> list[str]:
    return sorted(pd.unique(pd.concat(parts, ignore_index=True).dropna()))


def _str(s: pd.Series) -> pd.Series:
    return s.astype(str)


class KaggleEncoder:
    """Phần cần fit của notebook (cell 9 và `encode_CB`); fit trên mọi bảng truyền vào, rồi đóng băng."""

    def __init__(self) -> None:
        self.labels: dict[str, list[str]] = {}
        self.mins: dict[str, float] = {}
        self.combo_labels: dict[str, list[str]] = {}

    # -- fit ------------------------------------------------------------------------------------
    def fit(self, frames: list[pd.DataFrame]) -> KaggleEncoder:
        xs = [_float32_frame(df) for df in frames]
        self.labels = {c: _sorted_unique([x[c] for x in xs]) for c in STR_COLS}
        self.mins = {}
        for c in SHIFT_COLS:
            mn = np.nanmin([x[c].min() for x in xs])   # cột toàn thiếu -> NaN; khi đó mọi ô đều thành -1
            self.mins[c] = float(mn)
        self.combo_labels = {}
        bases = [self._base_values(x) for x in xs]
        s1 = [_str(b["card1"]) + "_" + _str(b["addr1"]) for b in bases]
        self.combo_labels["card1_addr1"] = _sorted_unique(s1)
        s2 = [_str(pd.Series(_codes(self.combo_labels["card1_addr1"], s))) + "_" + _str(b["P_emaildomain"])
              for s, b in zip(s1, bases, strict=True)]
        self.combo_labels["card1_addr1_P_emaildomain"] = _sorted_unique(s2)
        return self

    def _check_fitted(self) -> None:
        if not self.combo_labels:
            raise RuntimeError("KaggleEncoder chưa fit")

    def _base_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """Cell 9: cột chuỗi -> mã, cột số -> trừ min rồi điền -1. `X` là kết quả của `_float32_frame`."""
        for c in STR_COLS:
            X[c] = _codes(self.labels[c], X[c])
        for c in SHIFT_COLS:
            X[c] = (X[c] - np.float32(self.mins[c])).fillna(-1)
        return X

    # -- transform ------------------------------------------------------------------------------
    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bảng base của `df` (index 0..n-1): cột đã chuẩn hóa + cột theo dòng + cột key `_k_*`."""
        self._check_fitted()
        X = self._base_values(_float32_frame(df))
        extra: dict[str, Any] = {}
        extra["cents"] = (X[AMOUNT_COL] - np.floor(X[AMOUNT_COL])).astype("float32")
        c1a1 = _str(X["card1"]) + "_" + _str(X["addr1"])
        code1 = _codes(self.combo_labels["card1_addr1"], c1a1)
        extra["card1_addr1"] = code1
        c1a1e = _str(pd.Series(code1)) + "_" + _str(X["P_emaildomain"])
        extra["card1_addr1_P_emaildomain"] = _codes(self.combo_labels["card1_addr1_P_emaildomain"], c1a1e)
        dt = START_DATE + pd.to_timedelta(X[TIME_COL].astype("float64"), unit="s")
        extra["DT_M"] = ((dt.dt.year - 2017) * 12 + dt.dt.month).astype("int32")
        day = X[TIME_COL] / DAY
        extra["outsider15"] = (np.abs(X["D1"] - X["D15"]) > 3).astype("int8")
        # Key gom nhóm. Notebook gom theo MÃ của chuỗi ghép; ở đây gom theo chính chuỗi đó (cùng nhóm),
        # để tổ hợp chưa có trong bảng mã (mã -1 lúc phục vụ) không bị dồn chung một nhóm.
        email = df["P_emaildomain"].reset_index(drop=True).astype(object)
        email = email.where(email.notna(), "<thiếu>")
        extra["_k_card1_addr1"] = c1a1
        extra["_k_card1_addr1_P_emaildomain"] = c1a1 + "_" + email.astype(str)
        extra["_k_uid"] = c1a1 + "_" + _str(np.floor(day - X["D1"]))
        return pd.concat([X, pd.DataFrame(extra, index=X.index)], axis=1)

    # -- lưu / nạp ------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        self._check_fitted()
        return {"format_version": ENCODER_FORMAT, "labels": self.labels,
                "mins": {c: (None if np.isnan(v) else v) for c, v in self.mins.items()},
                "combo_labels": self.combo_labels}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> KaggleEncoder:
        if d.get("format_version") != ENCODER_FORMAT:
            raise ValueError(f"KaggleEncoder định dạng {d.get('format_version')}, "
                             f"chỉ đọc được {ENCODER_FORMAT}")
        enc = cls()
        enc.labels = {c: list(v) for c, v in d["labels"].items()}
        enc.mins = {c: (float("nan") if v is None else float(v)) for c, v in d["mins"].items()}
        enc.combo_labels = {c: list(v) for c, v in d["combo_labels"].items()}
        return enc

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)
        path.write_text(text + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> KaggleEncoder:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def freq_source(col: str) -> str:
    """Cột của bảng base mà `<col>_FE` đếm giá trị (cột ghép và uid đếm theo cột key)."""
    return KEY_COLS[col] if col in KEY_COLS and col != "card1" else col


def group_features(base: pd.DataFrame, magic: bool = True) -> pd.DataFrame:
    """Feature nhóm của notebook (`encode_FE`, `encode_AG`, `encode_AG2`) trên CẢ bảng `base`.

    Mỗi dòng nhận thống kê của mọi dòng cùng nhóm trong `base`, kể cả dòng xảy ra sau nó.
    """
    n = len(base)
    codes: dict[str, np.ndarray] = {}

    def code(col: str) -> np.ndarray:
        if col not in codes:
            codes[col] = pd.factorize(base[col])[0]
        return codes[col]

    out: dict[str, np.ndarray] = {}
    for spec in group_specs(magic):
        name = spec_name(spec)
        if spec[0] == "freq":
            src = freq_source(spec[1])
            k = code(src)
            f = (np.bincount(k)[k] / n).astype("float32")
            if src == spec[1]:                       # cột giá trị: ô thiếu (-1) -> -1 như `vc[-1] = -1`
                f = np.where(base[src].to_numpy() == -1, np.float32(-1), f)
            out[name] = f
        elif spec[0] == "agg":
            main, key, how = spec[1], spec[2], spec[3]
            s = base[main].where(base[main] != -1)   # ô thiếu không tham gia (usena=True)
            g = s.groupby(code(KEY_COLS[key]))
            r = g.mean() if how == "mean" else g.std()
            out[name] = r.to_numpy()[code(KEY_COLS[key])].astype("float32")
        else:
            main, key = spec[1], spec[2]
            r = base[main].groupby(code(KEY_COLS[key])).nunique()
            out[name] = r.to_numpy()[code(KEY_COLS[key])].astype("float32")
    return pd.DataFrame(out, index=base.index).fillna(-1).astype("float32")


def assemble(base: pd.DataFrame, groups: pd.DataFrame, magic: bool = True) -> pd.DataFrame:
    """Ghép base + feature nhóm thành ma trận mô hình (float32), cột theo `feature_names(magic)`."""
    X = pd.concat([base, groups], axis=1)
    return X[feature_names(magic)].astype("float32")


def kaggle_features(
    frames: list[pd.DataFrame], magic: bool = True, encoder: KaggleEncoder | None = None,
) -> tuple[list[pd.DataFrame], KaggleEncoder]:
    """Feature của notebook cho từng bảng trong `frames`, thống kê tính trên mọi bảng gộp lại.

    Vd `kaggle_features([train, test_khong_nhan])` làm đúng như notebook. Trả về (danh sách ma trận cùng
    thứ tự với `frames`, encoder đã fit). Truyền `encoder` đã fit để dùng lại bảng mã cũ.
    """
    enc = KaggleEncoder().fit(frames) if encoder is None else encoder
    bases = [enc.encode(df) for df in frames]
    sizes = np.cumsum([0] + [len(b) for b in bases])
    base = pd.concat(bases, ignore_index=True)
    X = assemble(base, group_features(base, magic), magic)
    parts = [X.iloc[sizes[i]:sizes[i + 1]].reset_index(drop=True) for i in range(len(frames))]
    return parts, enc
