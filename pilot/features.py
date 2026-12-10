"""Feature engineering cho pilot 05 (IEEE-CIS).

Hai loại feature:

1. Không cần fit (tính một lần trên toàn bảng đã sắp theo thời gian):
   - theo từng dòng: giờ, thứ, số tiền, số ô thiếu  -> `row_features(df)`
   - tổng hợp CHỈ-QUÁ-KHỨ theo thẻ / định danh khách hàng -> `past_features(df)`
     Mỗi giao dịch chỉ dùng các giao dịch có TransactionDT NHỎ HƠN HẲN nó, nên mô phỏng
     đúng những gì hệ thống biết tại thời điểm giao dịch. Không dùng nhãn.

2. Cần fit, chỉ fit trên train và chạy bên trong `fit_predict`:
   - `FreqEncoder`: tần suất giá trị của các cột nhiều giá trị, học trên train
   - `VReducer`: chọn các cột V không trùng lặp (|r| <= 0,9), chọn trên train
   Cả hai được gói trong `FEPipeline` cùng với `BasePreprocessor` của `common/`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import SEED, TIME_COL, BasePreprocessor
from common.preprocess import DROP_COLS

DAY = 86_400


# ---------------------------------------------------------------------------
# 1. Feature theo từng dòng (không fit, không nhìn dòng khác)
# ---------------------------------------------------------------------------
def time_features(df: pd.DataFrame) -> pd.DataFrame:
    dt = df[TIME_COL].astype("int64")
    return pd.DataFrame({
        "fe_hour": ((dt // 3600) % 24).astype("float32"),
        "fe_dow": ((dt // DAY) % 7).astype("float32"),
    }, index=df.index)


def amount_features(df: pd.DataFrame) -> pd.DataFrame:
    amt = df["TransactionAmt"].astype("float64")
    cents = np.round(amt - np.floor(amt), 3)
    # số chữ số thập phân (0..3): số tiền đổi ngoại tệ thường lẻ 3 chữ số
    s = amt.map(lambda v: f"{v:.3f}".rstrip("0").split(".")[1] if np.isfinite(v) else "")
    return pd.DataFrame({
        "fe_amt_log": np.log1p(amt).astype("float32"),
        "fe_amt_cents": cents.astype("float32"),
        "fe_amt_decimals": s.str.len().astype("float32"),
    }, index=df.index)


def _groups(columns) -> dict[str, list[str]]:
    g = {
        # nhóm C không bao giờ thiếu trong train nên không đếm
        "D": [c for c in columns if c[0] == "D" and c[1:].isdigit()],
        "M": [c for c in columns if c[0] == "M" and c[1:].isdigit()],
        "V": [c for c in columns if c[0] == "V" and c[1:].isdigit()],
        "id": [c for c in columns if c.startswith("id_")] + ["DeviceType", "DeviceInfo"],
        "card_addr": [c for c in columns if c.startswith("card") or c.startswith("addr")
                      or c.startswith("dist") or c.endswith("emaildomain")],
    }
    return g


def missing_features(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in df.columns if c not in DROP_COLS and not c.startswith("fe_")]
    out = {"fe_n_missing": df[feat_cols].isna().sum(axis=1).astype("float32")}
    for name, cols in _groups(feat_cols).items():
        out[f"fe_n_missing_{name}"] = df[cols].isna().sum(axis=1).astype("float32")
    # có bảng identity hay không: id_01 .. id_38 đều thiếu khi không nối được identity
    id_cols = [c for c in feat_cols if c.startswith("id_")]
    out["fe_has_identity"] = df[id_cols].notna().any(axis=1).astype("float32")
    return pd.DataFrame(out, index=df.index)


# ---------------------------------------------------------------------------
# 2. Tổng hợp chỉ-quá-khứ (không fit; tính trên bảng đã sắp theo thời gian)
# ---------------------------------------------------------------------------
def _past_sum(key: np.ndarray, dt: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Với mỗi dòng i: tổng w[j] trên các dòng j cùng key và dt[j] < dt[i] (nhỏ hơn hẳn).

    Gom theo khối (key, dt): các dòng cùng thời điểm nằm chung khối và KHÔNG thấy nhau.
    Tổng quá khứ của một khối = tổng luỹ kế các khối trước nó trong cùng key.
    """
    blk = pd.DataFrame({"k": key, "t": dt, "w": w})
    b = blk.groupby(["k", "t"], sort=True)["w"].sum()           # tổng mỗi khối, sắp theo (k, t)
    past = b.groupby(level="k").cumsum() - b                     # chỉ các khối trước
    idx = pd.MultiIndex.from_arrays([key, dt])
    return past.reindex(idx).to_numpy()


def _prev_time(key: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Thời điểm của giao dịch gần nhất cùng key có dt nhỏ hơn hẳn (NaN nếu chưa có)."""
    b = pd.DataFrame({"k": key, "t": dt}).drop_duplicates().sort_values(["k", "t"])
    b["prev"] = b.groupby("k")["t"].shift(1)
    s = b.set_index(["k", "t"])["prev"]
    return s.reindex(pd.MultiIndex.from_arrays([key, dt])).to_numpy()


def _first_seen_flag(key: np.ndarray, val: pd.Series) -> np.ndarray:
    """1 ở dòng đầu tiên (theo thứ tự thời gian) mà cặp (key, val) xuất hiện; NaN của val bỏ qua."""
    v = val.astype("object").to_numpy()
    d = pd.DataFrame({"k": key, "v": v})
    first = ~d.duplicated(["k", "v"], keep="first")
    return (first & pd.notna(v)).to_numpy().astype("float64")


def make_uid(df: pd.DataFrame) -> pd.Series:
    """Định danh khách hàng xấp xỉ: card1 + addr1 + (ngày giao dịch - D1).

    ngày - D1 ~ ngày mở thẻ / ngày đầu tiên của khách, cố định cho một khách.
    D1 thiếu -> uid NaN (không gộp các dòng thiếu vào chung một nhóm).
    Chỉ dùng để tổng hợp, KHÔNG đưa vào mô hình.
    """
    day = df[TIME_COL].astype("int64") // DAY
    start = np.floor(day - df["D1"].astype("float64"))
    uid = (df["card1"].astype("int64").astype(str) + "_" + df["addr1"].astype("float64").astype(str)
           + "_" + start.astype(str))
    return uid.where(df["D1"].notna())


def past_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp chỉ-quá-khứ theo uid và theo card1. df phải đã sắp theo TIME_COL."""
    assert df[TIME_COL].is_monotonic_increasing, "df phải sắp theo thời gian"
    dt = df[TIME_COL].to_numpy().astype("int64")
    amt = df["TransactionAmt"].to_numpy().astype("float64")
    out = {}
    keys = {
        "uid": make_uid(df),
        "card1": df["card1"].astype("int64").astype(str),
    }
    for name, raw in keys.items():
        valid = raw.notna().to_numpy()
        # mã số nguyên cho key; dòng không có key -> mã riêng từng dòng (không có lịch sử)
        code = pd.factorize(raw)[0].astype("int64")
        code = np.where(valid, code, -1 - np.arange(len(raw)))

        cnt = _past_sum(code, dt, np.ones(len(dt)))
        s_amt = _past_sum(code, dt, amt)
        prev = _prev_time(code, dt)
        mean_amt = np.where(cnt > 0, s_amt / np.maximum(cnt, 1), np.nan)

        out[f"fe_{name}_cnt_prev"] = cnt
        out[f"fe_{name}_dt_since_prev"] = (dt - prev) / 3600.0      # giờ
        out[f"fe_{name}_amt_mean_prev"] = mean_amt
        out[f"fe_{name}_amt_ratio_prev"] = amt / mean_amt
        # số ngày kể từ giao dịch đầu tiên của key. min theo cả nhóm luôn <= dt hiện tại; khi
        # cnt > 0 thì min đó là một giao dịch quá khứ (dt nhỏ hơn hẳn), còn cnt == 0 -> NaN.
        first_t = pd.Series(dt).groupby(code).transform("min").to_numpy()
        out[f"fe_{name}_days_since_first"] = np.where(cnt > 0, (dt - first_t) / DAY, np.nan)
        for col in ["P_emaildomain", "R_emaildomain", "DeviceInfo", "addr1", "dist1"]:
            if name == "uid" and col == "addr1":
                continue  # addr1 là một phần của uid
            flag = _first_seen_flag(code, df[col])
            out[f"fe_{name}_nuniq_prev_{col}"] = _past_sum(code, dt, flag)
        for c in list(out):
            if c.startswith(f"fe_{name}_"):
                out[c] = np.where(valid, out[c], np.nan).astype("float32")
    return pd.DataFrame(out, index=df.index)


# ---------------------------------------------------------------------------
# 3. Bước cần fit: chỉ fit trên train, chạy trong fit_predict
# ---------------------------------------------------------------------------
FREQ_COLS = ["card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain",
             "R_emaildomain", "DeviceInfo", "id_30", "id_31", "id_33", "dist1"]


class FreqEncoder:
    """Tần suất (tỉ lệ trong train) của từng giá trị; giá trị chưa thấy -> 0, NaN -> NaN."""

    def __init__(self, cols=FREQ_COLS):
        self.cols = cols
        self.maps: dict[str, pd.Series] = {}

    def fit(self, df: pd.DataFrame) -> "FreqEncoder":
        n = len(df)
        for c in self.cols:
            self.maps[c] = df[c].value_counts(dropna=True) / n
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.cols:
            f = df[c].map(self.maps[c]).astype("float64")
            out[f"fe_freq_{c}"] = f.where(df[c].isna(), f.fillna(0.0)).astype("float32")
        return pd.DataFrame(out, index=df.index)


class VReducer:
    """Giữ cột V theo thứ tự V1..V339, bỏ cột có |r| > threshold với một cột đã giữ.

    Tương quan tính trên một mẫu ngẫu nhiên (mặc định 100.000 dòng) CỦA TRAIN, như EDA.
    """

    def __init__(self, threshold: float = 0.9, sample: int = 100_000):
        self.threshold = threshold
        self.sample = sample
        self.v_cols: list[str] = []
        self.keep: list[str] = []

    def fit(self, df: pd.DataFrame) -> "VReducer":
        self.v_cols = [c for c in df.columns if c[0] == "V" and c[1:].isdigit()]
        s = df[self.v_cols]
        if len(s) > self.sample:
            s = s.sample(self.sample, random_state=SEED)
        c = s.astype("float32").corr().abs().to_numpy()
        np.fill_diagonal(c, np.nan)
        c = np.nan_to_num(c, nan=0.0)   # cột hằng trong mẫu -> r = NaN -> coi như không trùng
        kept: list[int] = []
        for i in range(len(self.v_cols)):
            if not kept or c[i, kept].max() <= self.threshold:
                kept.append(i)
        self.keep = [self.v_cols[i] for i in kept]
        return self

    @property
    def drop(self) -> list[str]:
        return [c for c in self.v_cols if c not in set(self.keep)]


class FEPipeline:
    """BasePreprocessor + (tuỳ chọn) FreqEncoder + VReducer, fit chỉ trên df truyền vào fit().

    extra_cols: các cột fe_* đã tính sẵn (không cần fit) được dùng ở bước này.
    Các cột fe_* khác có trong df bị bỏ qua.
    """

    def __init__(self, extra_cols: list[str], freq: bool = False, vreduce: bool = False):
        self.extra_cols = list(extra_cols)
        self.freq = FreqEncoder() if freq else None
        self.vred = VReducer() if vreduce else None

    def fit(self, df: pd.DataFrame) -> "FEPipeline":
        unused = [c for c in df.columns if c.startswith("fe_") and c not in self.extra_cols]
        drop = list(DROP_COLS) + unused
        if self.vred is not None:
            self.vred.fit(df)
            drop += self.vred.drop
        self.prep = BasePreprocessor(drop_cols=drop).fit(df)
        if self.freq is not None:
            self.freq.fit(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.prep.transform(df)
        if self.freq is not None:
            X = pd.concat([X, self.freq.transform(df)], axis=1)
        return X

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
