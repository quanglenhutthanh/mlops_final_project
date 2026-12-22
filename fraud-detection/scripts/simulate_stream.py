"""Replay transactions against the API to simulate a real-time stream.

Examples:
    python scripts/simulate_stream.py --rps 20 --limit 2000
    python scripts/simulate_stream.py --rps 50 --drift            # inject data drift halfway through
The last 20% of the dataset (the test window the model never saw) is replayed in time order.
Labels are sent to /feedback so the dashboard can show live precision/recall.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud.config import load_config  # noqa: E402
from fraud.constants import ID_COL, INPUT_FEATURES, TARGET  # noqa: E402
from fraud.data.ingest import load_raw, time_split  # noqa: E402


def apply_drift(record: dict, rng: np.random.Generator) -> dict:
    """Simulated shift: amounts triple, traffic moves to product C on mobile, D1 goes missing."""
    record = dict(record)
    record["TransactionAmt"] = round(float(record["TransactionAmt"]) * 3.0, 2)
    if rng.random() < 0.6:
        record["ProductCD"] = "C"
        record["DeviceType"] = "mobile"
    record.pop("D1", None)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--rps", type=float, default=20, help="target requests per second")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--drift", action="store_true", help="inject drift in the second half of the stream")
    parser.add_argument("--no-feedback", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    d = cfg["data"]
    df = load_raw(d["raw_dir"], d["transaction_file"], d.get("identity_file"), d.get("sample_rows"))
    test = time_split(df, cfg["split"]["train_frac"], cfg["split"]["val_frac"])["test"].head(args.limit)

    headers = {"X-API-Key": os.environ["API_KEY"]} if os.getenv("API_KEY") else {}
    session = requests.Session()
    rng = np.random.default_rng(0)
    counts = {"APPROVE": 0, "REVIEW": 0, "BLOCK": 0, "error": 0}
    latencies = []
    fields = [c for c in INPUT_FEATURES if c in test.columns]

    for i, row in enumerate(test.to_dict("records")):
        tick = time.perf_counter()
        record = {k: row[k] for k in fields if pd.notna(row[k])}
        record["TransactionID"] = str(row[ID_COL])
        if args.drift and i >= len(test) // 2:
            record = apply_drift(record, rng)
        try:
            resp = session.post(f"{args.url}/predict", json=record, headers=headers, timeout=5)
            resp.raise_for_status()
            counts[resp.json()["decision"]] += 1
            latencies.append((time.perf_counter() - tick) * 1000)
            if not args.no_feedback:
                session.post(f"{args.url}/feedback", headers=headers, timeout=5,
                             json={"transaction_id": record["TransactionID"], "is_fraud": bool(row[TARGET])})
        except requests.RequestException as exc:
            counts["error"] += 1
            if counts["error"] <= 3:
                print(f"request failed: {exc}", file=sys.stderr)
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(test)} sent | {counts} | p95={np.percentile(latencies, 95):.1f}ms")
        time.sleep(max(0.0, 1 / args.rps - (time.perf_counter() - tick)))

    if latencies:
        print(f"done: {counts} | p50={np.percentile(latencies, 50):.1f}ms p95={np.percentile(latencies, 95):.1f}ms")
    else:
        print(f"done: {counts} - no successful request; is the API running at {args.url}?")


if __name__ == "__main__":
    main()
