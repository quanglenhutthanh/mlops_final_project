"""Group fairness metrics for the fraud decision.

IEEE-CIS contains no protected attributes (age, gender, ethnicity...). The
groups below are PROXIES (card type, device, e-mail provider, product, amount
band) that can correlate with income or demographics. The harm we look for is
unequal *false-positive rate*: legitimate customers of one group being
blocked/reviewed more often than others.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.constants import AMOUNT_COL
from fraud.features.builder import email_group


def add_group_columns(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["email_group"] = email_group(df["P_emaildomain"]) if "P_emaildomain" in df else "missing"
    df["amount_bucket"] = pd.cut(df[AMOUNT_COL], [0, 50, 150, 500, np.inf],
                                 labels=["<=50", "50-150", "150-500", ">500"]).astype(str)
    return df


def group_metrics(df: pd.DataFrame, attribute: str, y_true: np.ndarray, flagged: np.ndarray,
                  min_group_size: int = 200) -> pd.DataFrame:
    groups = df[attribute].astype("object").where(df[attribute].notna(), "missing").astype(str)
    frame = pd.DataFrame({"group": groups.to_numpy(), "y": np.asarray(y_true).astype(bool),
                          "flag": np.asarray(flagged).astype(bool)})
    rows = []
    for name, g in frame.groupby("group"):
        pos, neg = g["y"].sum(), (~g["y"]).sum()
        rows.append({
            "attribute": attribute, "group": name, "n": len(g),
            "fraud_rate": g["y"].mean(),
            "flag_rate": g["flag"].mean(),                                   # demographic parity
            "fpr": (g["flag"] & ~g["y"]).sum() / neg if neg else np.nan,     # predictive equality
            "tpr": (g["flag"] & g["y"]).sum() / pos if pos else np.nan,      # equal opportunity
            "precision": (g["flag"] & g["y"]).sum() / g["flag"].sum() if g["flag"].sum() else np.nan,
            "reliable": len(g) >= min_group_size and pos >= 10,
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def disparity_summary(table: pd.DataFrame, fpr_ratio_limit: float = 2.0, tpr_gap_limit: float = 0.15) -> dict:
    """Compare groups with enough data. Limits are project choices, not legal standards."""
    t = table[table["reliable"]]
    if len(t) < 2:
        return {"attribute": table["attribute"].iloc[0], "comparable_groups": int(len(t)), "flagged": False,
                "note": "fewer than 2 groups with enough data"}
    fpr_min, fpr_max = t["fpr"].min(), t["fpr"].max()
    summary = {
        "attribute": t["attribute"].iloc[0],
        "comparable_groups": int(len(t)),
        "fpr_ratio": float(fpr_max / fpr_min) if fpr_min > 0 else float("inf"),
        "fpr_worst_group": str(t.loc[t["fpr"].idxmax(), "group"]),
        "tpr_gap": float(t["tpr"].max() - t["tpr"].min()),
        "tpr_worst_group": str(t.loc[t["tpr"].idxmin(), "group"]),
        "flag_rate_gap": float(t["flag_rate"].max() - t["flag_rate"].min()),
    }
    summary["flagged"] = bool(summary["fpr_ratio"] > fpr_ratio_limit or summary["tpr_gap"] > tpr_gap_limit)
    return summary
