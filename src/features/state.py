"""Lịch sử giao dịch theo key (uid, card1) để tính feature chỉ-quá-khứ từng giao dịch.

Trách nhiệm:
- Lưu cho mỗi key: số giao dịch, tổng số tiền, thời điểm đầu và gần nhất, tập giá trị đã thấy
  của email, thiết bị, địa chỉ, khoảng cách.
- `compute_past_features` đọc lịch sử TRƯỚC khi ghi giao dịch hiện tại, cho đúng các cột
  `fe_<key>_*` như `build.past_features` tính theo batch. Giao dịch cùng TransactionDT không
  được tính là quá khứ của nhau (batch dùng "nhỏ hơn hẳn").
- Hai bản lưu trữ cùng giao diện: `InMemoryStore` (train, test, phát lại) và `RedisStore` (API).

Test giai đoạn 2 phát lại dữ liệu qua `replay` và so từng dòng với bản batch.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import pandas as pd
    import redis

SEEN_COLS: tuple[str, ...] = ("P_emaildomain", "R_emaildomain", "DeviceInfo", "addr1", "dist1")


@dataclass
class KeyHistory:
    """Lịch sử rút gọn của một key."""

    count: int = 0
    amt_sum: float = 0.0
    first_dt: int | None = None
    last_dt: int | None = None
    seen: dict[str, set[str]] = field(default_factory=dict)


class HistoryStore(Protocol):
    """Giao diện chung cho nơi lưu lịch sử."""

    def get(self, key_type: str, key: str) -> KeyHistory | None: ...

    def update(self, key_type: str, key: str, tx: Mapping[str, Any]) -> None: ...


class InMemoryStore:
    """Lưu lịch sử trong dict; dùng cho test và khi phát lại theo batch."""

    def __init__(self) -> None:
        self._data: dict[tuple[str, str], KeyHistory] = {}

    def get(self, key_type: str, key: str) -> KeyHistory | None:
        raise NotImplementedError("Giai đoạn 2")

    def update(self, key_type: str, key: str, tx: Mapping[str, Any]) -> None:
        raise NotImplementedError("Giai đoạn 2")


class RedisStore:
    """Lưu lịch sử trên Redis (hash cho số đếm, set cho giá trị đã thấy); dùng ở API."""

    def __init__(self, client: redis.Redis, prefix: str = "fraud", ttl_days: int | None = None) -> None:
        self.client = client
        self.prefix = prefix
        self.ttl_days = ttl_days

    def get(self, key_type: str, key: str) -> KeyHistory | None:
        raise NotImplementedError("Giai đoạn 4")

    def update(self, key_type: str, key: str, tx: Mapping[str, Any]) -> None:
        raise NotImplementedError("Giai đoạn 4")


def tx_keys(tx: Mapping[str, Any], keys: tuple[str, ...] = ("uid", "card1")) -> dict[str, str | None]:
    """Giá trị key của một giao dịch (uid tính như `build.make_uid`); thiếu thì None."""
    raise NotImplementedError("Giai đoạn 2")


def compute_past_features(tx: Mapping[str, Any], store: HistoryStore) -> dict[str, float]:
    """Feature `fe_<key>_*` của một giao dịch từ lịch sử hiện có (chưa gồm chính nó)."""
    raise NotImplementedError("Giai đoạn 2")


def update_history(tx: Mapping[str, Any], store: HistoryStore) -> None:
    """Ghi giao dịch vào lịch sử của mọi key của nó."""
    raise NotImplementedError("Giai đoạn 2")


def replay(df: pd.DataFrame, store: HistoryStore | None = None) -> pd.DataFrame:
    """Phát lại `df` (đã sắp theo thời gian) từng dòng; trả về feature cùng cột với batch."""
    raise NotImplementedError("Giai đoạn 2")
