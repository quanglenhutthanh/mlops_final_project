"""Sinh dữ liệu giả lập nhỏ, cùng tên cột và kiểu chính với IEEE-CIS, cho test và CI.

Không đọc dữ liệu thật. Ghi hai file giống bộ gốc của Kaggle:
`train_transaction.csv` và `train_identity.csv` (identity chỉ có cho một phần giao dịch).

Một vài tính chất được giữ để test feature có ý nghĩa:
- TransactionDT tăng dần, bắt đầu từ 86.400 như bộ gốc, có vài giao dịch trùng giây.
- card1 lấy từ một tập nhỏ nên nhiều giao dịch có lịch sử; mỗi "khách" có ngày bắt đầu cố định,
  D1 = ngày giao dịch - ngày bắt đầu, nên uid (card1 + addr1 + ngày - D1) lặp lại được.
- Tỉ lệ gian lận cao hơn bộ thật (~10%) để tập nhỏ vẫn đủ dòng dương.

Chạy: `python scripts/make_fixture.py [--rows 1000] [--seed 42] [--out tests/fixtures/raw]`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86_400
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "raw"

# Tên cột giống bộ gốc (src/data/schema.py giữ cùng danh sách; test kiểm tra hai bên khớp nhau)
CARD_COLS = [f"card{i}" for i in range(1, 7)]
C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = [f"D{i}" for i in range(1, 16)]
M_COLS = [f"M{i}" for i in range(1, 10)]
V_COLS = [f"V{i}" for i in range(1, 340)]
ID_COLS = [f"id_{i:02d}" for i in range(1, 39)]
# Cột id_* dạng chuỗi trong bộ gốc; còn lại là số
ID_STR_COLS = {"id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29", "id_30", "id_31",
               "id_33", "id_34", "id_35", "id_36", "id_37", "id_38"}

PRODUCTS = ["W", "C", "R", "H", "S"]
EMAILS = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com", "outlook.com"]
DEVICES = ["Windows", "iOS Device", "MacOS", "SM-G960U", "Trident/7.0"]
STR_VALUES = {
    "id_12": ["Found", "NotFound"], "id_15": ["New", "Found", "Unknown"],
    "id_16": ["Found", "NotFound"], "id_23": ["IP_PROXY:TRANSPARENT", "IP_PROXY:ANONYMOUS"],
    "id_27": ["Found", "NotFound"], "id_28": ["New", "Found"], "id_29": ["Found", "NotFound"],
    "id_30": ["Windows 10", "iOS 11.1.2", "Mac OS X 10_13_6", "Android 7.0"],
    "id_31": ["chrome 63.0", "mobile safari 11.0", "safari generic", "edge 16.0"],
    "id_33": ["1920x1080", "2208x1242", "1366x768"], "id_34": ["match_status:2", "match_status:1"],
    "id_35": ["T", "F"], "id_36": ["T", "F"], "id_37": ["T", "F"], "id_38": ["T", "F"],
}


def _with_missing(rng: np.random.Generator, values: np.ndarray, rate: float) -> np.ndarray:
    out = values.astype(object if values.dtype.kind in "OUS" else "float64")
    out[rng.random(len(values)) < rate] = None if out.dtype == object else np.nan
    return out


def make_fixture(n_rows: int = 1000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về (transaction, identity) giả lập, transaction đã sắp theo TransactionDT."""
    rng = np.random.default_rng(seed)

    # Khách hàng: card1 + addr1 + ngày bắt đầu cố định
    n_cust = max(n_rows // 8, 5)
    cust_card1 = rng.integers(1000, 18400, n_cust)
    cust_addr1 = rng.choice([204.0, 299.0, 325.0, 441.0, np.nan], n_cust, p=[0.3, 0.3, 0.2, 0.1, 0.1])
    cust_start = rng.integers(-200, 1, n_cust)  # D1 luôn >= 0 như bộ gốc
    cust_email = rng.choice(EMAILS, n_cust)
    cust = rng.integers(0, n_cust, n_rows)

    dt = np.sort(86_400 + rng.integers(0, 30 * DAY, n_rows))
    dup = rng.random(n_rows) < 0.02            # vài giao dịch trùng giây với dòng trước
    dt[1:][dup[1:]] = dt[:-1][dup[1:]]
    dt = np.maximum.accumulate(dt)
    day = dt // DAY

    is_fraud = (rng.random(n_rows) < 0.10).astype("int64")
    amount = np.round(np.exp(rng.normal(4.0, 1.0, n_rows)) * (1 + is_fraud), 3)

    tx: dict[str, object] = {
        "TransactionID": np.arange(2_987_000, 2_987_000 + n_rows),
        "isFraud": is_fraud,
        "TransactionDT": dt,
        "TransactionAmt": amount,
        "ProductCD": rng.choice(PRODUCTS, n_rows, p=[0.7, 0.1, 0.08, 0.07, 0.05]),
        "card1": cust_card1[cust],
        "card2": _with_missing(rng, rng.integers(100, 600, n_rows).astype(float), 0.02),
        "card3": _with_missing(rng, rng.choice([150.0, 185.0], n_rows), 0.01),
        "card4": _with_missing(rng, rng.choice(["visa", "mastercard", "discover"], n_rows), 0.01),
        "card5": _with_missing(rng, rng.choice([226.0, 224.0, 166.0, 102.0], n_rows), 0.01),
        "card6": _with_missing(rng, rng.choice(["debit", "credit"], n_rows), 0.01),
        "addr1": cust_addr1[cust],
        "addr2": np.where(np.isnan(cust_addr1[cust]), np.nan, 87.0),
        "dist1": _with_missing(rng, rng.integers(0, 500, n_rows).astype(float), 0.6),
        "dist2": _with_missing(rng, rng.integers(0, 500, n_rows).astype(float), 0.9),
        "P_emaildomain": _with_missing(rng, cust_email[cust], 0.15),
        "R_emaildomain": _with_missing(rng, rng.choice(EMAILS, n_rows), 0.75),
    }
    for c in C_COLS:
        tx[c] = rng.poisson(1.5, n_rows).astype(float)
    d1 = (day - cust_start[cust]).astype(float)
    tx["D1"] = _with_missing(rng, d1, 0.02)
    for c in D_COLS[1:]:
        tx[c] = _with_missing(rng, rng.integers(0, 600, n_rows).astype(float), 0.5)
    for c in M_COLS:
        values = ["M0", "M1", "M2"] if c == "M4" else ["T", "F"]
        tx[c] = _with_missing(rng, rng.choice(values, n_rows), 0.5)
    # Cột V: theo khối, cột trong cùng khối tương quan mạnh (để VReducer có việc làm)
    block = rng.poisson(1.0, (n_rows, 20)).astype(float)
    for i, c in enumerate(V_COLS):
        base = block[:, i % 20]
        noise = rng.random(n_rows) < 0.05
        tx[c] = _with_missing(rng, np.where(noise, base + 1, base), 0.4 if i % 3 else 0.1)
    transaction = pd.DataFrame(tx)

    # Identity cho khoảng 25% giao dịch
    has_id = rng.random(n_rows) < 0.25
    ids = transaction.loc[has_id, "TransactionID"].to_numpy()
    n_id = len(ids)
    idn: dict[str, object] = {"TransactionID": ids}
    for c in ID_COLS:
        if c in ID_STR_COLS:
            idn[c] = _with_missing(rng, rng.choice(STR_VALUES[c], n_id), 0.3)
        else:
            idn[c] = _with_missing(rng, np.round(rng.normal(0, 10, n_id), 1), 0.5)
    idn["DeviceType"] = _with_missing(rng, rng.choice(["desktop", "mobile"], n_id), 0.05)
    idn["DeviceInfo"] = _with_missing(rng, rng.choice(DEVICES, n_id), 0.2)
    identity = pd.DataFrame(idn)
    return transaction, identity


def write_fixture(out_dir: Path = DEFAULT_OUT, n_rows: int = 1000, seed: int = 42) -> list[Path]:
    """Ghi `train_transaction.csv` và `train_identity.csv` vào `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    transaction, identity = make_fixture(n_rows, seed)
    paths = [out_dir / "train_transaction.csv", out_dir / "train_identity.csv"]
    transaction.to_csv(paths[0], index=False)
    identity.to_csv(paths[1], index=False)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    for p in write_fixture(args.out, args.rows, args.seed):
        print(f"Đã ghi {p} ({p.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
