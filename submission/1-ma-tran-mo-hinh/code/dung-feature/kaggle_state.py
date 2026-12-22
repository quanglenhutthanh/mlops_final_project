"""Sổ cập nhật theo từng giao dịch cho bộ feature `kaggle_263_magic` (cách 2 trong `pilot/08_report.md`).

`kaggle.group_features` tính thống kê nhóm trên cả bảng (cách của notebook, dùng lúc train). Lúc phục vụ,
giao dịch đến từng cái một, nên `Ledger` giữ cho mỗi nhóm các đại lượng cộng dồn và tính CÙNG công thức
trên những giao dịch đã ghi:
- tần suất: số lần giá trị xuất hiện / tổng số giao dịch đã ghi;
- mean / std theo nhóm: số ô, trung bình và tổng bình phương độ lệch (cập nhật kiểu Welford);
- số giá trị khác nhau theo nhóm: tập giá trị đã thấy.

Quan hệ với bản batch (có test):
- Ghi hết một bảng rồi `features(dòng)` cho đúng `group_features` của bảng đó.
- `replay` (ghi rồi tính, từng dòng theo thứ tự thời gian) cho feature "tính đến thời điểm giao dịch":
  dòng thứ i bằng `group_features` của i + 1 dòng đầu. Đây là thứ API sẽ đưa vào mô hình, khác với
  feature "cả vòng đời" lúc train ở mọi giao dịch chưa phải cuối cùng của nhóm.

Mean / std cộng bằng float64 nên có thể lệch vài đơn vị cuối của float32 so với pandas.
`Ledger` nhận dòng của bảng base (`KaggleEncoder.encode`), nên dùng chung bảng mã đã đóng băng lúc train.
Bản lưu trên Redis cho API thuộc giai đoạn 4.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterator, Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import TIME_COL
from src.features.kaggle import KEY_COLS, Spec, freq_source, group_specs, spec_name


class _Group:
    """Đại lượng cộng dồn của một nhóm: [số ô, trung bình, tổng bình phương độ lệch] và tập giá trị."""

    __slots__ = ("stats", "seen")

    def __init__(self, n_agg: int, n_uniq: int) -> None:
        self.stats: list[list[float]] = [[0, 0.0, 0.0] for _ in range(n_agg)]
        self.seen: list[set[Hashable]] = [set() for _ in range(n_uniq)]


class Ledger:
    """Sổ thống kê nhóm; `update` ghi một dòng base, `features` tính feature nhóm từ những gì đã ghi."""

    def __init__(self, magic: bool = True) -> None:
        self.magic = magic
        self.specs: tuple[Spec, ...] = group_specs(magic)
        self.names: list[str] = [spec_name(s) for s in self.specs]
        self.freq_cols: list[str] = list(
            dict.fromkeys(freq_source(s[1]) for s in self.specs if s[0] == "freq"))
        # Theo từng key: cột cần mean / std và cột cần đếm giá trị khác nhau
        self.agg_cols: dict[str, list[str]] = {}
        self.uniq_cols: dict[str, list[str]] = {}
        for s in self.specs:
            if s[0] == "agg" and s[1] not in self.agg_cols.setdefault(s[2], []):
                self.agg_cols[s[2]].append(s[1])
            elif s[0] == "nuniq":
                self.uniq_cols.setdefault(s[2], []).append(s[1])
        self.keys: list[str] = list(dict.fromkeys([*self.agg_cols, *self.uniq_cols]))
        # Kế hoạch tính: (loại, cột nguồn hoặc key, vị trí trong nhóm, phép)
        self._plan: list[tuple[str, str, int, str]] = []
        for s in self.specs:
            if s[0] == "freq":
                self._plan.append(("freq", freq_source(s[1]), int(freq_source(s[1]) == s[1]), ""))
            elif s[0] == "agg":
                self._plan.append(("agg", s[2], self.agg_cols[s[2]].index(s[1]), s[3]))
            else:
                self._plan.append(("nuniq", s[2], self.uniq_cols[s[2]].index(s[1]), ""))
        self.n = 0
        self.counts: dict[str, dict[Hashable, int]] = {c: {} for c in self.freq_cols}
        self.groups: dict[str, dict[Hashable, _Group]] = {k: {} for k in self.keys}

    @property
    def input_cols(self) -> list[str]:
        """Cột của bảng base mà sổ đọc."""
        cols = [*self.freq_cols, *(KEY_COLS[k] for k in self.keys)]
        for k in self.keys:
            cols += self.agg_cols.get(k, []) + self.uniq_cols.get(k, [])
        return list(dict.fromkeys(cols))

    def update(self, row: Mapping[str, Any]) -> None:
        """Ghi một giao dịch (một dòng của bảng base) vào sổ."""
        self.n += 1
        for c in self.freq_cols:
            d = self.counts[c]
            d[row[c]] = d.get(row[c], 0) + 1
        for k in self.keys:
            aggs, uniqs = self.agg_cols.get(k, []), self.uniq_cols.get(k, [])
            g = self.groups[k].get(row[KEY_COLS[k]])
            if g is None:
                g = self.groups[k][row[KEY_COLS[k]]] = _Group(len(aggs), len(uniqs))
            for st, c in zip(g.stats, aggs, strict=True):
                x = float(row[c])
                if x == -1:          # ô thiếu không tham gia mean / std
                    continue
                st[0] += 1
                d = x - st[1]
                st[1] += d / st[0]
                st[2] += d * (x - st[1])
            for seen, c in zip(g.seen, uniqs, strict=True):
                seen.add(row[c])

    def features(self, row: Mapping[str, Any]) -> dict[str, float]:
        """Feature nhóm của `row` từ những giao dịch đã ghi (ghi `row` trước nếu muốn tính cả chính nó)."""
        out: dict[str, float] = {}
        for (kind, src, i, how), name in zip(self._plan, self.names, strict=True):
            v = math.nan
            if kind == "freq":
                if i and row[src] == -1:          # cột giá trị: ô thiếu (-1) -> -1
                    v = -1.0
                elif self.n:
                    v = self.counts[src].get(row[src], 0) / self.n
            else:
                g = self.groups[src].get(row[KEY_COLS[src]])
                if kind == "nuniq":
                    v = float(len(g.seen[i])) if g is not None else 0.0
                elif g is not None:
                    cnt, mean, m2 = g.stats[i]
                    if how == "mean" and cnt > 0:
                        v = mean
                    elif how == "std" and cnt > 1:
                        v = math.sqrt(m2 / (cnt - 1))
            out[name] = -1.0 if math.isnan(v) else v
        return out

    def __len__(self) -> int:
        return self.n


def _records(base: pd.DataFrame, cols: list[str], chunk: int = 20_000) -> Iterator[dict[str, Any]]:
    """Từng dòng của `base` dưới dạng dict, đọc theo khối để không dựng cả bảng thành dict cùng lúc."""
    for start in range(0, len(base), chunk):
        yield from base.iloc[start:start + chunk][cols].to_dict("records")


def _frame(rows: list[dict[str, float]], ledger: Ledger, index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(rows, index=index, columns=ledger.names).astype(np.float32)


def load_history(base: pd.DataFrame, ledger: Ledger | None = None, magic: bool = True) -> Ledger:
    """Ghi mọi dòng của `base` vào sổ (vd nạp lịch sử ban đầu cho API); trả về sổ."""
    ledger = Ledger(magic) if ledger is None else ledger
    for row in _records(base, ledger.input_cols):
        ledger.update(row)
    return ledger


def lookup(base: pd.DataFrame, ledger: Ledger) -> pd.DataFrame:
    """Feature nhóm của từng dòng `base` từ sổ hiện có, không ghi thêm gì."""
    return _frame([ledger.features(r) for r in _records(base, ledger.input_cols)], ledger, base.index)


def replay(base: pd.DataFrame, ledger: Ledger | None = None, magic: bool = True) -> pd.DataFrame:
    """Feature nhóm "tính đến thời điểm giao dịch": với từng dòng theo thứ tự, ghi vào sổ rồi tính.

    `base` phải đã sắp theo TransactionDT. Truyền `ledger` đã có lịch sử để tiếp tục từ đó.
    Trả về cùng cột, cùng thứ tự với `kaggle.group_features`.
    """
    if not base[TIME_COL].is_monotonic_increasing:
        raise ValueError("base phải sắp theo thời gian")
    ledger = Ledger(magic) if ledger is None else ledger
    rows = []
    for row in _records(base, ledger.input_cols):
        ledger.update(row)
        rows.append(ledger.features(row))
    return _frame(rows, ledger, base.index)
