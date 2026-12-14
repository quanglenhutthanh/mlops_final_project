"""Lịch sử giao dịch theo key (uid, card1) để tính feature chỉ-quá-khứ từng giao dịch.

Trách nhiệm:
- Lưu cho mỗi key một `KeyHistory` rút gọn: số giao dịch, tổng số tiền, thời điểm đầu / gần nhất,
  tập giá trị đã thấy của email, thiết bị, địa chỉ, khoảng cách.
- `compute_past_features` đọc lịch sử TRƯỚC khi ghi giao dịch hiện tại, cho đúng các cột
  `fe_<key>_*` như `build.past_features` tính theo batch.
- Giao dịch cùng TransactionDT không là quá khứ của nhau (batch dùng "nhỏ hơn hẳn"). Vì vậy `KeyHistory`
  tách phần "đã chốt" (dt < last_dt) và "khối" (dt == last_dt): tính từng dòng theo bất kỳ thứ tự nào trong
  cùng một giây vẫn ra như batch, không cần đệm cả khối.
- Hai bản lưu trữ cùng giao diện: `InMemoryStore` (train, test, phát lại) và `RedisStore` (API, giai đoạn 4).
  Logic nằm ở `KeyHistory` để hai bản dùng chung.

Khớp với batch: số đếm, khoảng thời gian, số giá trị đã thấy trùng chính xác. Tổng số tiền cộng theo thứ tự
khác batch (batch: tổng Kahan theo khối rồi `cumsum - b`), nên `amt_mean_prev`, `amt_ratio_prev` có thể lệch
1 ulp float32.
"""
from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd

from src.data.schema import AMOUNT_COL, TIME_COL
from src.features.build import DAY, PAST_KEYS, SEEN_COLS_BY_KEY, past_columns, uid_from_values

if TYPE_CHECKING:
    import redis

SEEN_COLS: tuple[str, ...] = tuple(dict.fromkeys(c for cols in SEEN_COLS_BY_KEY.values() for c in cols))


class OutOfOrderError(ValueError):
    """Giao dịch có TransactionDT nhỏ hơn giao dịch cuối cùng đã ghi của cùng key."""


def _missing(v: Any) -> bool:
    if v is None or v is pd.NA:
        return True
    return isinstance(v, float | np.floating) and math.isnan(v)


def _canon(v: Any) -> str | None:
    """Giá trị dạng chuỗi để lưu vào tập đã thấy: số -> float32 -> "204.0"; thiếu -> None."""
    if _missing(v):
        return None
    if isinstance(v, str):
        return v
    return str(float(np.float32(v)))


@dataclass
class KeyHistory:
    """Lịch sử rút gọn của một key.

    Phần đã chốt gồm các giao dịch có dt < last_dt; khối gồm các giao dịch có dt == last_dt.
    """

    count: int = 0
    amt_sum: float = 0.0
    seen: dict[str, set[str]] = field(default_factory=dict)
    blk_count: int = 0
    blk_amt_sum: float = 0.0
    # giá trị MỚI (chưa có trong seen) xuất hiện trong khối
    blk_seen: dict[str, set[str]] = field(default_factory=dict)
    first_dt: int | None = None
    last_dt: int | None = None
    prev_dt: int | None = None  # thời điểm khác nhau gần nhất trước last_dt

    def past_view(self, dt: int) -> tuple[int, float, int | None, dict[str, int]]:
        """Phần lịch sử có dt nhỏ hơn hẳn `dt`.

        Trả về (số giao dịch, tổng số tiền, thời điểm trước gần nhất, số giá trị đã thấy theo cột).
        """
        if self.last_dt is None:
            return 0, 0.0, None, {}
        if dt > self.last_dt:
            cols = set(self.seen) | set(self.blk_seen)
            nuniq = {c: len(self.seen.get(c, ())) + len(self.blk_seen.get(c, ())) for c in cols}
            return self.count + self.blk_count, self.amt_sum + self.blk_amt_sum, self.last_dt, nuniq
        if dt == self.last_dt:
            return self.count, self.amt_sum, self.prev_dt, {c: len(s) for c, s in self.seen.items()}
        raise OutOfOrderError(f"TransactionDT {dt} nhỏ hơn giao dịch cuối của key ({self.last_dt})")

    def add(self, dt: int, amt: float, values: Mapping[str, str | None]) -> None:
        """Ghi một giao dịch; `values` là giá trị đã chuẩn hoá (`_canon`) của các cột cần đếm."""
        if self.last_dt is None:
            self.first_dt = self.last_dt = dt
        elif dt > self.last_dt:
            self.count += self.blk_count
            self.amt_sum += self.blk_amt_sum
            for c, s in self.blk_seen.items():
                self.seen.setdefault(c, set()).update(s)
            self.blk_count, self.blk_amt_sum, self.blk_seen = 0, 0.0, {}
            self.prev_dt, self.last_dt = self.last_dt, dt
        elif dt < self.last_dt:
            raise OutOfOrderError(f"TransactionDT {dt} nhỏ hơn giao dịch cuối của key ({self.last_dt})")
        self.blk_count += 1
        self.blk_amt_sum += amt
        for c, v in values.items():
            if v is not None and v not in self.seen.get(c, ()):
                self.blk_seen.setdefault(c, set()).add(v)


    def to_dict(self) -> dict[str, Any]:
        """Dạng JSON được (tập giá trị -> danh sách đã sắp) để lưu ở Redis."""
        return {
            "count": self.count, "amt_sum": self.amt_sum,
            "seen": {c: sorted(s) for c, s in self.seen.items()},
            "blk_count": self.blk_count, "blk_amt_sum": self.blk_amt_sum,
            "blk_seen": {c: sorted(s) for c, s in self.blk_seen.items()},
            "first_dt": self.first_dt, "last_dt": self.last_dt, "prev_dt": self.prev_dt,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> KeyHistory:
        return cls(
            count=int(d["count"]), amt_sum=float(d["amt_sum"]),
            seen={c: set(v) for c, v in d["seen"].items()},
            blk_count=int(d["blk_count"]), blk_amt_sum=float(d["blk_amt_sum"]),
            blk_seen={c: set(v) for c, v in d["blk_seen"].items()},
            first_dt=d["first_dt"], last_dt=d["last_dt"], prev_dt=d["prev_dt"],
        )

    def to_json(self) -> str:
        # float Python ghi bằng repr nên đọc lại đúng từng bit (amt_sum không lệch so với InMemoryStore)
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> KeyHistory:
        return cls.from_dict(json.loads(raw))


class HistoryStore(Protocol):
    """Giao diện chung cho nơi lưu lịch sử."""

    def get(self, key_type: str, key: str) -> KeyHistory | None: ...

    def update(self, key_type: str, key: str, tx: Mapping[str, Any]) -> None: ...


class InMemoryStore:
    """Lưu lịch sử trong dict; dùng cho test và khi phát lại theo batch.

    `update` nhận giao dịch đã chuẩn hoá (`normalize_tx`).
    """

    def __init__(self) -> None:
        self._data: dict[tuple[str, str], KeyHistory] = {}

    def get(self, key_type: str, key: str) -> KeyHistory | None:
        return self._data.get((key_type, key))

    def update(self, key_type: str, key: str, tx: Mapping[str, Any]) -> None:
        h = self._data.get((key_type, key))
        if h is None:
            h = self._data[(key_type, key)] = KeyHistory()
        h.add(tx["dt"], tx["amt"], {c: tx["seen"][c] for c in SEEN_COLS_BY_KEY[key_type]})

    def __len__(self) -> int:
        return len(self._data)


class RedisStore:
    """Lưu lịch sử trên Redis; dùng ở API.

    Mỗi key là một chuỗi JSON (`KeyHistory.to_dict`) ở `<prefix>:hist:<key_type>:<key>`. Logic cập nhật vẫn ở
    `KeyHistory.add` (dùng chung với `InMemoryStore`); `update` đọc - sửa - ghi trong giao dịch
    WATCH / MULTI / EXEC của Redis, nên hai tiến trình ghi cùng key không làm mất cập nhật của nhau
    (giao dịch bị huỷ thì thử lại). `ttl_days`: key không được ghi thêm sau ngần ấy ngày thì Redis xoá.
    """

    MAX_RETRIES = 50

    def __init__(self, client: redis.Redis, prefix: str = "fraud", ttl_days: int | None = None) -> None:
        self.client = client
        self.prefix = prefix
        self.ttl_days = ttl_days

    def _key(self, key_type: str, key: str) -> str:
        return f"{self.prefix}:hist:{key_type}:{key}"

    def get(self, key_type: str, key: str) -> KeyHistory | None:
        raw = self.client.get(self._key(key_type, key))
        return None if raw is None else KeyHistory.from_json(raw)

    def update(self, key_type: str, key: str, tx: Mapping[str, Any]) -> None:
        import redis as redis_lib

        rkey = self._key(key_type, key)
        values = {c: tx["seen"][c] for c in SEEN_COLS_BY_KEY[key_type]}
        ttl = int(self.ttl_days * DAY) if self.ttl_days else None
        for attempt in range(self.MAX_RETRIES):
            with self.client.pipeline() as pipe:
                try:
                    pipe.watch(rkey)
                    raw = pipe.get(rkey)
                    h = KeyHistory() if raw is None else KeyHistory.from_json(raw)
                    h.add(tx["dt"], tx["amt"], values)
                    pipe.multi()
                    pipe.set(rkey, h.to_json(), ex=ttl)
                    pipe.execute()
                    return
                except redis_lib.WatchError:
                    # tiến trình khác vừa ghi key này: chờ ngẫu nhiên rồi đọc lại
                    time.sleep(random.uniform(0, 0.001 * min(attempt + 1, 10)))
        raise RuntimeError(f"Không ghi được lịch sử {rkey} sau {self.MAX_RETRIES} lần thử (tranh chấp ghi)")

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:  # mọi lỗi kết nối đều là "không sẵn sàng"
            return False


def normalize_tx(tx: Mapping[str, Any], keys: tuple[str, ...] = PAST_KEYS) -> dict[str, Any]:
    """Đưa một giao dịch (dict thô, vd JSON của API) về đúng kiểu như dữ liệu train.

    Số thực ép float32 trước (dữ liệu train là float32); trả về thời điểm, số tiền, key và giá trị đã thấy.
    """
    dt = int(tx[TIME_COL])
    amt = float(np.float32(tx[AMOUNT_COL]))
    card1 = tx["card1"]
    tx_k: dict[str, str | None] = {}
    for key in keys:
        if key == "uid":
            tx_k[key] = uid_from_values(card1, tx.get("addr1"), tx.get("D1"), dt)
        elif key == "card1":
            tx_k[key] = None if _missing(card1) else str(int(card1))
        else:
            raise ValueError(f"Key chỉ-quá-khứ không hỗ trợ: {key!r}")
    return {"dt": dt, "amt": amt, "keys": tx_k, "seen": {c: _canon(tx.get(c)) for c in SEEN_COLS}}


def tx_keys(tx: Mapping[str, Any], keys: tuple[str, ...] = PAST_KEYS) -> dict[str, str | None]:
    """Giá trị key của một giao dịch (uid tính như `build.make_uid`); thiếu thì None."""
    return normalize_tx(tx, keys)["keys"]


def _features(ntx: Mapping[str, Any], store: HistoryStore, keys: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    dt, amt = ntx["dt"], ntx["amt"]
    for key in keys:
        k = ntx["keys"][key]
        seen_cols = SEEN_COLS_BY_KEY[key]
        prefix = f"fe_{key}_"
        if k is None:
            vals = [math.nan] * (5 + len(seen_cols))
        else:
            h = store.get(key, k)
            cnt, s, prev, nuniq = h.past_view(dt) if h is not None else (0, 0.0, None, {})
            mean = s / cnt if cnt > 0 else math.nan
            vals = [
                float(cnt),
                (dt - prev) / 3600.0 if prev is not None else math.nan,
                mean,
                amt / mean if cnt > 0 else math.nan,
                (dt - h.first_dt) / DAY if cnt > 0 and h is not None else math.nan,
                *(float(nuniq.get(c, 0)) for c in seen_cols),
            ]
        names = [f"{prefix}{s}" for s in
                 ("cnt_prev", "dt_since_prev", "amt_mean_prev", "amt_ratio_prev", "days_since_first")]
        names += [f"{prefix}nuniq_prev_{c}" for c in seen_cols]
        for n, v in zip(names, vals, strict=True):
            out[n] = float(np.float32(v))
    return out


def _update(ntx: Mapping[str, Any], store: HistoryStore, keys: tuple[str, ...]) -> None:
    for key in keys:
        k = ntx["keys"][key]
        if k is not None:
            store.update(key, k, ntx)


def compute_past_features(
    tx: Mapping[str, Any], store: HistoryStore, keys: tuple[str, ...] = PAST_KEYS
) -> dict[str, float]:
    """Feature `fe_<key>_*` của một giao dịch từ lịch sử hiện có (chưa gồm chính nó)."""
    return _features(normalize_tx(tx, keys), store, keys)


def update_history(tx: Mapping[str, Any], store: HistoryStore, keys: tuple[str, ...] = PAST_KEYS) -> None:
    """Ghi giao dịch vào lịch sử của mọi key của nó (key thiếu thì bỏ qua)."""
    _update(normalize_tx(tx, keys), store, keys)


REPLAY_COLS: tuple[str, ...] = tuple(
    dict.fromkeys((TIME_COL, AMOUNT_COL, "card1", "addr1", "D1", *SEEN_COLS)))


def replay(
    df: pd.DataFrame, store: HistoryStore | None = None, keys: tuple[str, ...] = PAST_KEYS
) -> pd.DataFrame:
    """Phát lại `df` (đã sắp theo thời gian) từng dòng: tính feature rồi ghi lịch sử.

    Trả về feature cùng cột, cùng thứ tự, cùng index với `build.past_features`. Truyền `store` để giữ lại
    lịch sử sau khi phát (vd nạp lịch sử ban đầu cho API).
    """
    if not df[TIME_COL].is_monotonic_increasing:
        raise ValueError("df phải sắp theo thời gian")
    store = InMemoryStore() if store is None else store
    rows = []
    for tx in df[list(REPLAY_COLS)].to_dict("records"):
        ntx = normalize_tx(tx, keys)
        rows.append(_features(ntx, store, keys))
        _update(ntx, store, keys)
    return pd.DataFrame(rows, index=df.index, columns=past_columns(keys)).astype("float32")
