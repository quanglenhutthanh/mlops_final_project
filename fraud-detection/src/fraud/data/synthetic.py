"""Synthetic transactions with the IEEE-CIS schema.

Used ONLY for tests, CI and demos when the Kaggle files are not available.
Metrics obtained on this data say nothing about real-world performance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.constants import CATEGORICAL_FEATURES, IDENTITY_FEATURES, V_FEATURES

EMAILS = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com", "protonmail.com", "outlook.com"]

IDENTITY_VALUES = {
    "id_12": ["NotFound", "Found"], "id_15": ["Found", "New", "Unknown"], "id_16": ["NotFound", "Found"],
    "id_23": ["IP_PROXY:TRANSPARENT", "IP_PROXY:ANONYMOUS"], "id_27": ["Found", "NotFound"],
    "id_28": ["Found", "New"], "id_29": ["Found", "NotFound"],
    "id_30": ["Windows 10", "Windows 7", "iOS 11.1.2", "Android 7.0"],
    "id_31": ["chrome 62.0", "mobile safari 11.0", "ie 11.0 for desktop"],
    "id_33": ["1920x1080", "1366x768", "1334x750"], "id_34": ["match_status:2", "match_status:1"],
    "DeviceInfo": ["Windows", "iOS Device", "MacOS", "Trident/7.0"],
}


def make_transactions(n: int = 20000, seed: int = 0, fraud_rate: float = 0.035) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dt = np.sort(rng.integers(86400, 86400 * 120, size=n))
    amount = np.round(np.exp(rng.normal(4.2, 1.0, n)), 2).clip(1, 5000)
    product = rng.choice(["W", "C", "R", "H", "S"], n, p=[0.72, 0.12, 0.07, 0.06, 0.03])
    card1 = rng.integers(1000, 1400, n)
    card4 = rng.choice(["visa", "mastercard", "american express", "discover"], n, p=[0.65, 0.31, 0.02, 0.02])
    card6 = rng.choice(["debit", "credit"], n, p=[0.74, 0.26])
    p_email = rng.choice(EMAILS, n, p=[0.45, 0.17, 0.09, 0.07, 0.06, 0.02, 0.14])
    has_r = rng.random(n) < 0.25
    r_email = np.where(has_r, rng.choice(EMAILS, n), None)
    device = np.where(rng.random(n) < 0.25, rng.choice(["desktop", "mobile"], n, p=[0.6, 0.4]), None)
    hour = (dt // 3600) % 24
    c1 = rng.poisson(2, n).astype(float)
    d1 = rng.exponential(90, n).round()

    # Planted signal (log-odds) so that models have something to learn.
    logit = (
        -5.0
        + 0.9 * (product == "C")
        + 0.7 * (card6 == "credit")
        + 0.8 * np.isin(p_email, ["protonmail.com", "anonymous.com"])
        + 0.6 * (device == "mobile")
        + 0.5 * ((hour < 6) | (hour > 22))
        + 0.5 * (np.log(amount) > 5.5)
        + 0.35 * np.clip(c1 - 2, 0, 8)
        - 0.6 * (d1 > 120)
    )
    base = 1 / (1 + np.exp(-logit))
    base *= fraud_rate / base.mean()
    y = (rng.random(n) < base.clip(0, 1)).astype(int)
    # Fraud bursts: fraudsters hit many cards quickly -> higher counts, low D1.
    c1 = np.where(y == 1, c1 + rng.poisson(4, n), c1)
    d1 = np.where(y == 1, (d1 * rng.uniform(0, 0.4, n)).round(), d1)

    df = pd.DataFrame(
        {
            "TransactionID": np.arange(2987000, 2987000 + n),
            "isFraud": y,
            "TransactionDT": dt,
            "TransactionAmt": amount,
            "ProductCD": product,
            "card1": card1,
            "card2": rng.integers(100, 600, n).astype(float),
            "card3": rng.choice([150.0, 185.0], n, p=[0.88, 0.12]),
            "card4": card4,
            "card5": rng.choice([226.0, 224.0, 166.0, 102.0], n),
            "card6": card6,
            "addr1": rng.integers(100, 540, n).astype(float),
            "addr2": rng.choice([87.0, 60.0, 96.0], n, p=[0.95, 0.03, 0.02]),
            "dist1": np.where(rng.random(n) < 0.6, np.nan, rng.exponential(100, n).round()),
            "P_emaildomain": p_email,
            "R_emaildomain": r_email,
            "C1": c1,
            "D1": d1,
        }
    )
    for i in range(2, 15):
        df[f"C{i}"] = (c1 * rng.uniform(0.3, 1.2) + rng.poisson(1, n)).round()
    for name in ["D2", "D3", "D4", "D10", "D11", "D15"]:
        df[name] = np.where(rng.random(n) < 0.4, np.nan, (d1 * rng.uniform(0.5, 1.5) + rng.exponential(20, n)).round())
    for i in range(1, 10):
        df[f"M{i}"] = np.where(rng.random(n) < 0.45, None, rng.choice(["T", "F"], n))
    df.loc[rng.random(n) < 0.02, "card2"] = np.nan
    df.loc[rng.random(n) < 0.1, "addr1"] = np.nan
    df.loc[rng.random(n) < 0.15, "P_emaildomain"] = None

    _add_repeat_customers(df, rng)
    df = pd.concat([df, _uninformative_columns(df, rng)], axis=1)

    ident_mask = pd.notna(device)
    identity = pd.DataFrame({"TransactionID": df.loc[ident_mask, "TransactionID"]})
    for name in IDENTITY_FEATURES:
        if name == "DeviceType":
            identity[name] = device[ident_mask]
        elif name in CATEGORICAL_FEATURES:
            values = rng.choice(IDENTITY_VALUES.get(name, ["T", "F"]), len(identity))
            identity[name] = np.where(rng.random(len(identity)) < 0.1, None, values)
        else:
            identity[name] = np.where(rng.random(len(identity)) < 0.3, np.nan, rng.integers(0, 60, len(identity)))
    return df, identity


def _add_repeat_customers(df: pd.DataFrame, rng: np.random.Generator, share: float = 0.4) -> None:
    """Turn a share of legitimate rows into later purchases of an earlier customer (same card1, addr1 and
    first-use day), so that history features and GRU sequences are not empty."""
    day = (df["TransactionDT"] // 86400).to_numpy()
    repeat = np.flatnonzero((rng.random(len(df)) < share) & (df["isFraud"] == 0) & (df.index > 0))
    first = np.flatnonzero(~np.isin(np.arange(len(df)), repeat))
    source = first[(rng.random(len(repeat)) * np.searchsorted(first, repeat)).astype(int)]
    for col in ("card1", "addr1"):
        df.loc[repeat, col] = df[col].to_numpy()[source]
    df.loc[repeat, "D1"] = day[repeat] - day[source] + df["D1"].to_numpy()[source]


def _uninformative_columns(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """The remaining transaction columns, unrelated to the label. V columns come in groups of three:
    a base, a near copy (redundant on purpose) and a noisy version, sharing their missing values."""
    n, out = len(df), {}
    for name in ["dist2", "D5", "D6", "D7", "D8", "D9", "D12", "D13", "D14"]:
        out[name] = np.where(rng.random(n) < 0.8, np.nan, rng.exponential(60, n).round())
    for i in range(0, len(V_FEATURES), 3):
        base = rng.poisson(1.5, n).astype(float)
        base[rng.random(n) < 0.3] = np.nan
        group = [base, base * 2 + rng.integers(0, 2, n), base + rng.poisson(2, n)]
        out |= dict(zip(V_FEATURES[i:i + 3], group, strict=True))
    return pd.DataFrame(out, index=df.index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic IEEE-CIS-like data")
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tx, ident = make_transactions(args.rows, args.seed)
    tx.to_csv(out / "train_transaction.csv", index=False)
    ident.to_csv(out / "train_identity.csv", index=False)
    print(f"Wrote {len(tx)} synthetic transactions ({tx.isFraud.mean():.2%} fraud) to {out}")


if __name__ == "__main__":
    main()
