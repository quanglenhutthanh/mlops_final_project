"""Feature engineering cho bộ `combo_4_all_v_reduce` (chuyển từ `pilot/features.py`, cùng kết quả).

Bộ `kaggle_263_magic` / `kaggle_216_no_magic` (feature của notebook Kaggle) tính ở `src.features.kaggle`;
file này chỉ nối nó vào bước `features` và `FEPipeline` (xem `KAGGLE_SETS`, `_kaggle_table`).

Hai loại feature:
1. Không cần fit (`stateless_features`, tính một lần trên cả bảng đã sắp theo thời gian):
   - theo từng dòng: giờ, thứ (`time_features`), log số tiền, phần lẻ, số chữ số thập phân
     (`amount_features`);
   - tổng hợp chỉ-quá-khứ theo uid xấp xỉ và theo card1 (`past_features`): mỗi giao dịch chỉ
     dùng giao dịch có TransactionDT nhỏ hơn hẳn nó, không dùng nhãn. Bản theo batch ở đây,
     bản từng giao dịch ở `state.py`; hai bản phải cho cùng kết quả.
2. Cần fit, chỉ fit trên train: `FreqEncoder` (tần suất giá trị), `VReducer` (bỏ cột V trùng),
   gói cùng `BasePreprocessor` trong `FEPipeline`.

`FEPipeline` đã fit được lưu thành JSON (`save` / `load`) kèm mô hình để API dùng lại đúng bộ đã fit.

Bước `features` của pipeline (`run_feature_step`) chỉ tính loại 1 và ghi
`<features_dir>/<snapshot_id>/features.parquet` (TransactionID + cột `fe_*`); `FEPipeline` fit ở bước train.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.data.schema import AMOUNT_COL, ID_COL, SCHEMA_VERSION, TIME_COL
from src.features.preprocess import DEFAULT_DROP_COLS, BasePreprocessor

if TYPE_CHECKING:
    from src.config import Config, FeaturesConfig

log = logging.getLogger(__name__)

DAY = 86_400
FREQ_COLS: tuple[str, ...] = (
    "card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain",
    "R_emaildomain", "DeviceInfo", "id_30", "id_31", "id_33", "dist1",
)
PAST_KEYS: tuple[str, ...] = ("uid", "card1")
# Cột đếm "số giá trị khác nhau đã thấy" theo từng key (addr1 là một phần của uid nên uid không đếm)
SEEN_COLS_BY_KEY: dict[str, tuple[str, ...]] = {
    "uid": ("P_emaildomain", "R_emaildomain", "DeviceInfo", "dist1"),
    "card1": ("P_emaildomain", "R_emaildomain", "DeviceInfo", "addr1", "dist1"),
}
TIME_FE_COLS: tuple[str, ...] = ("fe_hour", "fe_dow")
AMOUNT_FE_COLS: tuple[str, ...] = ("fe_amt_log", "fe_amt_cents", "fe_amt_decimals")
# Cột thô cần để tính feature không cần fit
INPUT_COLS: tuple[str, ...] = (ID_COL, TIME_COL, AMOUNT_COL, "card1", "addr1", "D1",
                               "P_emaildomain", "R_emaildomain", "DeviceInfo", "dist1")

# Bộ feature của notebook Kaggle (src.features.kaggle): tên bộ -> có nhóm magic theo uid hay không.
# Cột trong features.parquet mang tiền tố `kg_` để không trùng tên cột thô của snapshot.
KAGGLE_SETS: dict[str, bool] = {"kaggle_263_magic": True, "kaggle_216_no_magic": False}
KAGGLE_PREFIX = "kg_"
KAGGLE_ENCODER_FILE = "kaggle_encoder.json"

FEATURES_FILE = "features.parquet"
FEATURES_MANIFEST = "manifest.json"
FE_PIPELINE_FORMAT = 1


# ---------------------------------------------------------------------------
# Tên cột
# ---------------------------------------------------------------------------
def past_columns(keys: tuple[str, ...] = PAST_KEYS) -> list[str]:
    """Tên cột `fe_<key>_*` theo đúng thứ tự `past_features` trả về."""
    cols: list[str] = []
    for key in keys:
        if key not in SEEN_COLS_BY_KEY:
            raise ValueError(f"Key chỉ-quá-khứ không hỗ trợ: {key!r} (chỉ có {list(SEEN_COLS_BY_KEY)})")
        cols += [f"fe_{key}_{s}" for s in
                 ("cnt_prev", "dt_since_prev", "amt_mean_prev", "amt_ratio_prev", "days_since_first")]
        cols += [f"fe_{key}_nuniq_prev_{c}" for c in SEEN_COLS_BY_KEY[key]]
    return cols


def is_kaggle_set(cfg: FeaturesConfig) -> bool:
    """Bộ feature của notebook Kaggle (tính ở `src.features.kaggle`) hay bộ `combo_*` của file này."""
    return cfg.set_name in KAGGLE_SETS


def fe_columns(cfg: FeaturesConfig) -> list[str]:
    """Tên các cột feature tính sẵn ở bước `features`, theo thứ tự.

    Bộ `combo_*`: cột `fe_*` không cần fit mà `stateless_features` thêm vào.
    Bộ `kaggle_*`: toàn bộ cột đầu vào của mô hình, tên notebook kèm tiền tố `kg_`.
    """
    if is_kaggle_set(cfg):
        from src.features import kaggle

        return [KAGGLE_PREFIX + c for c in kaggle.feature_names(KAGGLE_SETS[cfg.set_name])]
    cols: list[str] = []
    if cfg.time:
        cols += TIME_FE_COLS
    if cfg.amount:
        cols += AMOUNT_FE_COLS
    return cols + past_columns(tuple(cfg.past_keys))


# ---------------------------------------------------------------------------
# 1. Feature theo từng dòng
# ---------------------------------------------------------------------------
def time_features(df: pd.DataFrame) -> pd.DataFrame:
    """`fe_hour`, `fe_dow` từ TransactionDT."""
    dt = df[TIME_COL].astype("int64")
    return pd.DataFrame({
        "fe_hour": ((dt // 3600) % 24).astype("float32"),
        "fe_dow": ((dt // DAY) % 7).astype("float32"),
    }, index=df.index)


def amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """`fe_amt_log`, `fe_amt_cents`, `fe_amt_decimals` từ TransactionAmt.

    TransactionAmt phải là float32 (như dữ liệu đã ép kiểu) rồi mới lên float64, giống pilot: vd 49,95
    float32 = 49,950000762... cho phần lẻ 0,95 và 2 chữ số thập phân.
    """
    amt = df[AMOUNT_COL].astype("float64")
    cents = np.round(amt - np.floor(amt), 3)
    # số chữ số thập phân (0..3): số tiền đổi ngoại tệ thường lẻ 3 chữ số
    s = amt.map(lambda v: f"{v:.3f}".rstrip("0").split(".")[1] if np.isfinite(v) else "")
    return pd.DataFrame({
        "fe_amt_log": np.log1p(amt).astype("float32"),
        "fe_amt_cents": cents.astype("float32"),
        "fe_amt_decimals": s.str.len().astype("float32"),
    }, index=df.index)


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


def uid_from_values(card1: Any, addr1: Any, d1: Any, dt: Any) -> str | None:
    """uid của một giao dịch, cùng chuỗi với `make_uid` (dùng ở `state.py`). D1 thiếu -> None.

    addr1 và D1 được đưa về float32 trước, như dữ liệu đã ép kiểu; addr1 thiếu -> "nan".
    """
    if d1 is None or (isinstance(d1, float | np.floating) and math.isnan(d1)):
        return None
    addr = float("nan") if addr1 is None else float(np.float32(addr1))
    start = math.floor(int(dt) // DAY - float(np.float32(d1)))
    return f"{int(card1)}_{addr}_{float(start)}"


def make_uid(df: pd.DataFrame) -> pd.Series:
    """Định danh khách hàng xấp xỉ: card1 + addr1 + (ngày giao dịch - D1); D1 thiếu -> NaN.

    ngày - D1 ~ ngày mở thẻ / ngày đầu tiên của khách, cố định cho một khách.
    Chỉ dùng để tổng hợp, KHÔNG đưa vào mô hình.
    """
    day = df[TIME_COL].astype("int64") // DAY
    start = np.floor(day - df["D1"].astype("float64"))
    uid = (df["card1"].astype("int64").astype(str) + "_" + df["addr1"].astype("float64").astype(str)
           + "_" + start.astype(str))
    return uid.where(df["D1"].notna())


def _key_values(df: pd.DataFrame, key: str) -> pd.Series:
    if key == "uid":
        return make_uid(df)
    if key == "card1":
        return df["card1"].astype("int64").astype(str)
    raise ValueError(f"Key chỉ-quá-khứ không hỗ trợ: {key!r}")


def past_features(df: pd.DataFrame, keys: tuple[str, ...] = PAST_KEYS) -> pd.DataFrame:
    """Tổng hợp chỉ-quá-khứ theo từng key. `df` phải đã sắp theo TransactionDT."""
    if not df[TIME_COL].is_monotonic_increasing:
        raise ValueError("df phải sắp theo thời gian")
    past_columns(keys)  # kiểm tra key hợp lệ
    dt = df[TIME_COL].to_numpy().astype("int64")
    amt = df[AMOUNT_COL].to_numpy().astype("float64")
    out: dict[str, np.ndarray] = {}
    for name in keys:
        raw = _key_values(df, name)
        valid = raw.notna().to_numpy()
        # mã số nguyên cho key; dòng không có key -> mã riêng từng dòng (không có lịch sử)
        code = pd.factorize(raw)[0].astype("int64")
        code = np.where(valid, code, -1 - np.arange(len(raw)))

        cnt = _past_sum(code, dt, np.ones(len(dt)))
        s_amt = _past_sum(code, dt, amt)
        prev = _prev_time(code, dt)
        mean_amt = np.where(cnt > 0, s_amt / np.maximum(cnt, 1), np.nan)

        cols: dict[str, np.ndarray] = {}
        cols[f"fe_{name}_cnt_prev"] = cnt
        cols[f"fe_{name}_dt_since_prev"] = (dt - prev) / 3600.0      # giờ
        cols[f"fe_{name}_amt_mean_prev"] = mean_amt
        cols[f"fe_{name}_amt_ratio_prev"] = amt / mean_amt
        # số ngày kể từ giao dịch đầu tiên của key. min theo cả nhóm luôn <= dt hiện tại; khi
        # cnt > 0 thì min đó là một giao dịch quá khứ (dt nhỏ hơn hẳn), còn cnt == 0 -> NaN.
        first_t = pd.Series(dt).groupby(code).transform("min").to_numpy()
        cols[f"fe_{name}_days_since_first"] = np.where(cnt > 0, (dt - first_t) / DAY, np.nan)
        for col in SEEN_COLS_BY_KEY[name]:
            flag = _first_seen_flag(code, df[col])
            cols[f"fe_{name}_nuniq_prev_{col}"] = _past_sum(code, dt, flag)
        for c, v in cols.items():
            out[c] = np.where(valid, v, np.nan).astype("float32")
    return pd.DataFrame(out, index=df.index)


def stateless_features(df: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Nối thêm mọi feature không cần fit (theo dòng + chỉ-quá-khứ) vào `df`, thứ tự như `fe_columns`."""
    parts = []
    if cfg.time:
        parts.append(time_features(df))
    if cfg.amount:
        parts.append(amount_features(df))
    if cfg.past_keys:
        parts.append(past_features(df, tuple(cfg.past_keys)))
    return pd.concat([df, *parts], axis=1)


# ---------------------------------------------------------------------------
# 3. Bước cần fit: chỉ fit trên train
# ---------------------------------------------------------------------------
class FreqEncoder:
    """Tần suất (tỉ lệ trong train) của từng giá trị; giá trị chưa thấy -> 0, NaN -> NaN."""

    def __init__(self, cols: tuple[str, ...] = FREQ_COLS) -> None:
        self.cols = tuple(cols)
        self.maps: dict[str, pd.Series] = {}

    def fit(self, df: pd.DataFrame) -> FreqEncoder:
        n = len(df)
        self.maps = {c: df[c].value_counts(dropna=True) / n for c in self.cols}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.cols:
            f = df[c].map(self.maps[c]).astype("float64")
            out[f"fe_freq_{c}"] = f.where(df[c].isna(), f.fillna(0.0)).astype("float32")
        return pd.DataFrame(out, index=df.index)

    @property
    def feature_names(self) -> list[str]:
        return [f"fe_freq_{c}" for c in self.cols]

    def to_dict(self) -> dict[str, Any]:
        return {"cols": list(self.cols), "maps": {
            c: {"dtype": str(m.index.dtype), "values": m.index.tolist(), "freqs": m.to_numpy().tolist()}
            for c, m in self.maps.items()}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FreqEncoder:
        enc = cls(tuple(d["cols"]))
        enc.maps = {c: pd.Series(m["freqs"], index=pd.Index(m["values"], dtype=m["dtype"]), dtype="float64")
                    for c, m in d["maps"].items()}
        return enc


class VReducer:
    """Giữ cột V theo thứ tự V1..V339, bỏ cột có |r| > threshold với một cột đã giữ.

    Tương quan tính trên một mẫu ngẫu nhiên (mặc định 100.000 dòng) CỦA TRAIN, như EDA của pilot.
    """

    def __init__(self, threshold: float = 0.9, sample: int = 100_000, seed: int = 42) -> None:
        self.threshold = threshold
        self.sample = sample
        self.seed = seed
        self.v_cols: list[str] = []
        self.keep: list[str] = []

    def fit(self, df: pd.DataFrame) -> VReducer:
        self.v_cols = [c for c in df.columns if c[0] == "V" and c[1:].isdigit()]
        s = df[self.v_cols]
        if len(s) > self.sample:
            s = s.sample(self.sample, random_state=self.seed)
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
        keep = set(self.keep)
        return [c for c in self.v_cols if c not in keep]

    def to_dict(self) -> dict[str, Any]:
        return {"threshold": self.threshold, "sample": self.sample, "seed": self.seed,
                "v_cols": list(self.v_cols), "keep": list(self.keep)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VReducer:
        vr = cls(d["threshold"], d["sample"], d["seed"])
        vr.v_cols, vr.keep = list(d["v_cols"]), list(d["keep"])
        return vr


class FEPipeline:
    """BasePreprocessor + FreqEncoder + VReducer, fit chỉ trên df truyền vào `fit`.

    `extra_cols`: các cột `fe_*` đã tính sẵn (không cần fit) được giữ lại làm feature; cột `fe_*` khác bị bỏ.
    Thứ tự cột đầu ra (`feature_names`): cột của df theo thứ tự của df (trừ cột bị bỏ), rồi `fe_freq_*`.
    `only_extra=True` (bộ `kaggle_*`): mô hình chỉ nhận đúng `extra_cols`, mọi cột khác của df bị bỏ.
    """

    def __init__(self, extra_cols: list[str], freq: bool = False, vreduce: bool = False, *,
                 freq_cols: tuple[str, ...] = FREQ_COLS, v_threshold: float = 0.9, v_sample: int = 100_000,
                 seed: int = 42, set_name: str | None = None, only_extra: bool = False) -> None:
        if only_extra and (freq or vreduce):
            raise ValueError("only_extra không đi cùng freq / vreduce")
        self.only_extra = only_extra
        self.extra_cols = list(extra_cols)
        self.freq = FreqEncoder(freq_cols) if freq else None
        self.vred = VReducer(v_threshold, v_sample, seed) if vreduce else None
        self.set_name = set_name
        self.prep: BasePreprocessor | None = None

    @classmethod
    def from_config(cls, cfg: Config, extra_cols: list[str] | None = None) -> FEPipeline:
        f = cfg.features
        if is_kaggle_set(f):
            return cls(fe_columns(f) if extra_cols is None else extra_cols, only_extra=True,
                       seed=cfg.seed, set_name=f.set_name)
        return cls(
            fe_columns(f) if extra_cols is None else extra_cols,
            freq=bool(f.freq_cols), vreduce=f.vreduce.enabled, freq_cols=tuple(f.freq_cols),
            v_threshold=f.vreduce.threshold, v_sample=f.vreduce.sample, seed=cfg.seed, set_name=f.set_name,
        )

    def fit(self, df: pd.DataFrame) -> FEPipeline:
        missing = [c for c in self.extra_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Thiếu cột feature đã tính sẵn: {missing[:10]}; "
                             "chạy stateless_features / bước features trước")
        if self.only_extra:
            keep = set(self.extra_cols)
            self.prep = BasePreprocessor(drop_cols=[c for c in df.columns if c not in keep]).fit(df)
            return self
        unused = [c for c in df.columns if c.startswith("fe_") and c not in self.extra_cols]
        drop = list(DEFAULT_DROP_COLS) + unused
        if self.vred is not None:
            self.vred.fit(df)
            drop += self.vred.drop
        self.prep = BasePreprocessor(drop_cols=drop).fit(df)
        if self.freq is not None:
            self.freq.fit(df)
        return self

    def _check_fitted(self) -> BasePreprocessor:
        if self.prep is None:
            raise RuntimeError("FEPipeline chưa fit")
        return self.prep

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._check_fitted().transform(df)
        if self.freq is not None:
            X = pd.concat([X, self.freq.transform(df)], axis=1)
        return X

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @property
    def feature_names(self) -> list[str]:
        """Thứ tự cột đầu vào của mô hình; API phải đưa đúng thứ tự này."""
        names = list(self._check_fitted().feature_cols)
        if self.freq is not None:
            names += self.freq.feature_names
        return names

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": FE_PIPELINE_FORMAT,
            "set_name": self.set_name,
            "schema_version": SCHEMA_VERSION,
            "extra_cols": list(self.extra_cols),
            "only_extra": self.only_extra,
            "prep": self._check_fitted().to_dict(),
            "freq": self.freq.to_dict() if self.freq is not None else None,
            "vreduce": self.vred.to_dict() if self.vred is not None else None,
            "feature_names": self.feature_names,
            "versions": {"pandas": pd.__version__, "numpy": np.__version__},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FEPipeline:
        if d.get("format_version") != FE_PIPELINE_FORMAT:
            raise ValueError(f"FEPipeline định dạng {d.get('format_version')}, "
                             f"chỉ đọc được {FE_PIPELINE_FORMAT}")
        pipe = cls(d["extra_cols"], set_name=d.get("set_name"), only_extra=bool(d.get("only_extra", False)))
        pipe.prep = BasePreprocessor.from_dict(d["prep"])
        pipe.freq = FreqEncoder.from_dict(d["freq"]) if d["freq"] is not None else None
        pipe.vred = VReducer.from_dict(d["vreduce"]) if d["vreduce"] is not None else None
        if pipe.feature_names != d["feature_names"]:
            raise ValueError("feature_names trong file không khớp với bộ tiền xử lý đã lưu")
        return pipe

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=1, allow_nan=False)
        path.write_text(text + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> FEPipeline:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# 4. Bước `features` của pipeline
# ---------------------------------------------------------------------------
def features_config_hash(cfg: FeaturesConfig) -> str:
    """Hash của khối `features` trong config: đổi config -> tính lại feature."""
    d = asdict(cfg)
    if d.get("kaggle_unlabeled_dir") is None:
        d.pop("kaggle_unlabeled_dir", None)   # không đặt thì hash như trước khi có khoá này
    raw = json.dumps(d, sort_keys=True, default=list)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def features_dir(cfg: Config, snapshot_id: str) -> Path:
    return cfg.paths.features_dir / snapshot_id


def _features_up_to_date(out: Path, cfg_hash: str) -> bool:
    if not (out / FEATURES_MANIFEST).exists() or not (out / FEATURES_FILE).exists():
        return False
    try:
        m = json.loads((out / FEATURES_MANIFEST).read_text(encoding="utf-8"))
    except ValueError:
        return False
    return m.get("features_config_hash") == cfg_hash and m.get("sha256") == _file_sha(out / FEATURES_FILE)


def _kaggle_frames(cfg: Config, snap: Path) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """(snapshot, [dữ liệu không nhãn]) cho bộ `kaggle_*`; chỉ đọc các cột notebook dùng."""
    from src.config import ROOT
    from src.data import ingest
    from src.features import kaggle

    df, _ = ingest.read_snapshot(snap, columns=[ID_COL, *kaggle.RAW_COLS])
    extra: list[pd.DataFrame] = []
    if cfg.features.kaggle_unlabeled_dir:
        src_dir = Path(cfg.features.kaggle_unlabeled_dir)
        src_dir = src_dir if src_dir.is_absolute() else ROOT / src_dir
        unlabeled, _ = ingest.normalize(ingest.read_raw(src_dir, "test"))
        extra.append(unlabeled[list(kaggle.RAW_COLS)])
    return df, extra


def _kaggle_table(cfg: Config, snap: Path) -> tuple[pd.DataFrame, Any, dict[str, Any]]:
    """Ma trận feature của notebook cho snapshot (thống kê nhóm tính trên snapshot + dữ liệu không nhãn).

    Trả về (bảng TransactionID + cột `kg_*`, encoder đã fit, thông tin ghi vào manifest).
    """
    from src.features import kaggle

    magic = KAGGLE_SETS[cfg.features.set_name]
    df, extra = _kaggle_frames(cfg, snap)
    parts, encoder = kaggle.kaggle_features([df, *extra], magic=magic)
    table = parts[0].add_prefix(KAGGLE_PREFIX)
    table.insert(0, ID_COL, df[ID_COL].to_numpy())
    info = {"looks_ahead": True, "encoder_file": KAGGLE_ENCODER_FILE,
            "kaggle_unlabeled_rows": int(sum(len(x) for x in extra))}
    log.warning("Bộ %s có nhìn tương lai: thống kê nhóm tính trên cả snapshot%s",
                cfg.features.set_name, f" + {info['kaggle_unlabeled_rows']} dòng không nhãn" if extra else "")
    return table, encoder, info


def kaggle_asof_frame(cfg: Config, snapshot_id: str | None = None) -> pd.DataFrame:
    """Snapshot + cột `kg_*` tính kiểu "đến thời điểm giao dịch" (sổ `kaggle_state`), như lúc phục vụ.

    Dùng bảng mã đã lưu ở bước features; sổ bắt đầu rỗng và ghi lần lượt mọi giao dịch của snapshot.
    Cùng cột với `load_feature_frame`, để chấm mô hình trên feature mà API thật sự tính được.
    """
    from src.data import ingest
    from src.features import kaggle, kaggle_state

    if not is_kaggle_set(cfg.features):
        raise ValueError(f"Bộ {cfg.features.set_name} không phải bộ kaggle_*")
    magic = KAGGLE_SETS[cfg.features.set_name]
    snap = ingest.snapshot_dir(cfg, snapshot_id)
    df, manifest = ingest.read_snapshot(snap)
    out = features_dir(cfg, manifest.snapshot_id)
    if not _features_up_to_date(out, features_config_hash(cfg.features)):
        raise RuntimeError(f"Feature của snapshot {manifest.snapshot_id} chưa có hoặc đã cũ; "
                           "chạy bước features")
    base = kaggle.KaggleEncoder.load(out / KAGGLE_ENCODER_FILE).encode(df)
    X = kaggle.assemble(base, kaggle_state.replay(base, magic=magic), magic).add_prefix(KAGGLE_PREFIX)
    return pd.concat([df, X.set_axis(df.index)], axis=1)


def run_feature_step(cfg: Config, snapshot_id: str | None = None) -> Path:
    """Bước features: tính feature không cần fit trên cả snapshot đã đạt kiểm tra, ghi Parquet + manifest.

    Cùng snapshot và cùng khối `features` của config thì bỏ qua. Trả về thư mục đã ghi.
    """
    from src.data import ingest
    from src.data.validate import REPORT_FILE, read_report

    snap = ingest.snapshot_dir(cfg, snapshot_id)
    report_path = snap / REPORT_FILE
    if not report_path.exists() or not read_report(report_path).passed:
        raise RuntimeError(f"Snapshot {snap.name} chưa đạt kiểm tra dữ liệu; chạy bước validate trước")
    manifest = ingest.read_manifest(snap)
    out = features_dir(cfg, manifest.snapshot_id)
    cfg_hash = features_config_hash(cfg.features)
    if _features_up_to_date(out, cfg_hash):
        log.info("Feature của snapshot %s đã có, cùng config: bỏ qua", manifest.snapshot_id)
        return out

    cols = fe_columns(cfg.features)
    encoder = None
    info: dict[str, Any] = {}
    if is_kaggle_set(cfg.features):
        table, encoder, info = _kaggle_table(cfg, snap)
    else:
        df, _ = ingest.read_snapshot(snap, columns=list(INPUT_COLS))
        table = stateless_features(df, cfg.features)[[ID_COL, *cols]]

    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    table.to_parquet(tmp / FEATURES_FILE, engine="pyarrow", compression="zstd", index=False)
    if encoder is not None:
        encoder.save(tmp / KAGGLE_ENCODER_FILE)
    meta = {
        "snapshot_id": manifest.snapshot_id,
        "set_name": cfg.features.set_name,
        "features_config_hash": cfg_hash,
        "schema_version": SCHEMA_VERSION,
        "n_rows": len(table),
        "columns": cols,
        "file": FEATURES_FILE,
        "sha256": _file_sha(tmp / FEATURES_FILE),
        "code_commit": ingest._code_commit(),
        "versions": {"pandas": pd.__version__, "numpy": np.__version__},
        **info,
    }
    (tmp / FEATURES_MANIFEST).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    log.info("Đã ghi %d cột feature cho %d dòng vào %s", len(cols), len(table), out)
    return out


def load_feature_frame(cfg: Config, snapshot_id: str | None = None) -> pd.DataFrame:
    """Bảng snapshot + cột `fe_*` đã tính (cho bước train): kiểm tra TransactionID khớp từng dòng."""
    from src.data import ingest

    snap = ingest.snapshot_dir(cfg, snapshot_id)
    df, manifest = ingest.read_snapshot(snap)
    out = features_dir(cfg, manifest.snapshot_id)
    if not _features_up_to_date(out, features_config_hash(cfg.features)):
        raise RuntimeError(f"Feature của snapshot {manifest.snapshot_id} chưa có hoặc đã cũ; "
                           "chạy bước features")
    feats = pd.read_parquet(out / FEATURES_FILE, engine="pyarrow")
    if not np.array_equal(df[ID_COL].to_numpy(), feats[ID_COL].to_numpy()):
        raise RuntimeError("TransactionID của feature không khớp snapshot")
    return pd.concat([df, feats.drop(columns=[ID_COL])], axis=1)

