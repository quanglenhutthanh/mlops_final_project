"""Feature engineering cho bộ `combo_4_all_v_reduce`.

Hai loại feature (giống `pilot/features.py`):
1. Không cần fit:
   - theo từng dòng: giờ, thứ (`time_features`), log số tiền, phần lẻ, số chữ số thập phân
     (`amount_features`);
   - tổng hợp chỉ-quá-khứ theo uid xấp xỉ và theo card1 (`past_features`): mỗi giao dịch chỉ
     dùng giao dịch có TransactionDT nhỏ hơn hẳn nó, không dùng nhãn. Bản theo batch ở đây,
     bản từng giao dịch ở `state.py`; hai bản phải cho cùng kết quả.
2. Cần fit, chỉ fit trên train: `FreqEncoder` (tần suất giá trị), `VReducer` (bỏ cột V trùng),
   gói cùng `BasePreprocessor` trong `FEPipeline`.

`FEPipeline` đã fit được lưu kèm mô hình để API dùng lại đúng bộ đã fit.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from src.config import FeaturesConfig

DAY = 86_400
FREQ_COLS: tuple[str, ...] = (
    "card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain",
    "R_emaildomain", "DeviceInfo", "id_30", "id_31", "id_33", "dist1",
)


def time_features(df: pd.DataFrame) -> pd.DataFrame:
    """`fe_hour`, `fe_dow` từ TransactionDT."""
    raise NotImplementedError("Giai đoạn 2")


def amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """`fe_amt_log`, `fe_amt_cents`, `fe_amt_decimals` từ TransactionAmt."""
    raise NotImplementedError("Giai đoạn 2")


def make_uid(df: pd.DataFrame) -> pd.Series:
    """Định danh khách hàng xấp xỉ: card1 + addr1 + (ngày giao dịch - D1); D1 thiếu -> NaN."""
    raise NotImplementedError("Giai đoạn 2")


def past_features(df: pd.DataFrame, keys: tuple[str, ...] = ("uid", "card1")) -> pd.DataFrame:
    """Tổng hợp chỉ-quá-khứ theo từng key. `df` phải đã sắp theo TransactionDT."""
    raise NotImplementedError("Giai đoạn 2")


def stateless_features(df: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Nối thêm mọi feature không cần fit (theo dòng + chỉ-quá-khứ) vào `df`."""
    raise NotImplementedError("Giai đoạn 2")


class FreqEncoder:
    """Tần suất (tỉ lệ trong train) của từng giá trị; giá trị chưa thấy -> 0, NaN -> NaN."""

    def __init__(self, cols: tuple[str, ...] = FREQ_COLS) -> None:
        self.cols = cols
        self.maps: dict[str, pd.Series] = {}

    def fit(self, df: pd.DataFrame) -> FreqEncoder:
        raise NotImplementedError("Giai đoạn 2")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Giai đoạn 2")


class VReducer:
    """Giữ cột V theo thứ tự V1..V339, bỏ cột có |r| > threshold với một cột đã giữ."""

    def __init__(self, threshold: float = 0.9, sample: int = 100_000, seed: int = 42) -> None:
        self.threshold = threshold
        self.sample = sample
        self.seed = seed
        self.v_cols: list[str] = []
        self.keep: list[str] = []

    def fit(self, df: pd.DataFrame) -> VReducer:
        raise NotImplementedError("Giai đoạn 2")

    @property
    def drop(self) -> list[str]:
        raise NotImplementedError("Giai đoạn 2")


class FEPipeline:
    """BasePreprocessor + FreqEncoder + VReducer, fit chỉ trên df truyền vào `fit`.

    `extra_cols`: các cột `fe_*` đã tính sẵn (không cần fit) được giữ lại làm feature.
    """

    def __init__(self, extra_cols: list[str], freq: bool = False, vreduce: bool = False) -> None:
        self.extra_cols = list(extra_cols)
        self.freq = freq
        self.vreduce = vreduce

    @classmethod
    def from_config(cls, cfg: FeaturesConfig, extra_cols: list[str]) -> FEPipeline:
        raise NotImplementedError("Giai đoạn 2")

    def fit(self, df: pd.DataFrame) -> FEPipeline:
        raise NotImplementedError("Giai đoạn 2")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Giai đoạn 2")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Giai đoạn 2")

    @property
    def feature_names(self) -> list[str]:
        """Thứ tự cột đầu vào của mô hình; API phải đưa đúng thứ tự này."""
        raise NotImplementedError("Giai đoạn 2")

    def save(self, path: Path) -> Path:
        raise NotImplementedError("Giai đoạn 2")

    @classmethod
    def load(cls, path: Path) -> FEPipeline:
        raise NotImplementedError("Giai đoạn 2")
