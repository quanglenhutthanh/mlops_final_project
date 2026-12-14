"""Smoke test API: `/health`, vài `/predict` thật, một `/predict` sai (phải 422), `/feedback`, `/metrics`.

Hai cách chạy:
- `--url http://host:8000`: kiểm một API đang chạy (vd container ở giai đoạn 6);
- không có `--url`: tự bật `uvicorn --factory src.api.app:create_app` trên cổng `--port` (mô hình lấy từ
  `--model-dir`, hoặc biến môi trường `FRAUD_MODEL_DIR` / mặc định của config), kiểm xong thì tắt.

Giao dịch gửi đi lấy từ dữ liệu giả lập (`tests/fixtures/raw`, sinh bằng `make fixture`) hoặc `--data`.
Thoát mã 0 nếu mọi kiểm tra đạt, 1 nếu không.

Chạy: `python scripts/smoke_api.py [--url URL] [--model-dir artifacts/fixture/model] [--rows 20]`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _call(url: str, method: str = "GET", body: object | None = None) -> tuple[int, str]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, res.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def _records(data: Path, rows: int) -> list[dict]:
    from src.data import ingest

    df = ingest.read_raw(data).drop(columns=["isFraud"], errors="ignore").head(rows)
    out = []
    for rec in df.to_dict("records"):
        out.append({k: (None if isinstance(v, float) and math.isnan(v) else
                        (v.item() if hasattr(v, "item") else v)) for k, v in rec.items()})
    return out


def wait_healthy(base: str, timeout: float = 60.0) -> tuple[int, str]:
    deadline = time.monotonic() + timeout
    last: tuple[int, str] = (0, "chưa kết nối được")
    while time.monotonic() < deadline:
        try:
            last = _call(f"{base}/health")
            if last[0] in (200, 503):
                return last
        except OSError as exc:
            last = (0, str(exc))
        time.sleep(0.5)
    return last


def smoke(base: str, records: list[dict]) -> list[str]:
    """Trả danh sách lỗi (rỗng = đạt)."""
    fails: list[str] = []
    status, body = wait_healthy(base)
    print(f"/health -> {status} {body}")
    if status != 200:
        return [f"/health trả {status}"]
    latencies = []
    for rec in records:
        start = time.perf_counter()
        status, body = _call(f"{base}/predict", "POST", rec)
        latencies.append(time.perf_counter() - start)
        if status != 200:
            fails.append(f"/predict TransactionID={rec['TransactionID']} trả {status}: {body[:200]}")
            continue
        out = json.loads(body)
        if not 0.0 <= out["score"] <= 1.0:
            fails.append(f"score ngoài [0, 1]: {out}")
    if latencies:
        lat = sorted(latencies)
        print(f"/predict x{len(lat)}: trung vị {lat[len(lat) // 2] * 1000:.1f} ms, "
              f"lớn nhất {lat[-1] * 1000:.1f} ms; mẫu: {body}")
    status, _ = _call(f"{base}/predict", "POST", {**records[0], "TransactionAmt": -1})
    if status != 422:
        fails.append(f"/predict với TransactionAmt âm trả {status}, cần 422")
    status, body = _call(f"{base}/feedback", "POST",
                         {"transaction_id": records[0]["TransactionID"], "is_fraud": False})
    print(f"/feedback -> {status} {body}")
    if status != 200:
        fails.append(f"/feedback trả {status}")
    status, body = _call(f"{base}/metrics")
    if status != 200 or "fraud_prediction_score" not in body:
        fails.append("/metrics thiếu fraud_prediction_score")
    return fails


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--url", help="API đang chạy; bỏ trống để tự bật uvicorn")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model-dir", help="thư mục mô hình khi tự bật uvicorn (đặt FRAUD_MODEL_DIR)")
    p.add_argument("--data", type=Path, default=ROOT / "tests" / "fixtures" / "raw")
    p.add_argument("--rows", type=int, default=20)
    args = p.parse_args(argv)

    records = _records(args.data, args.rows)
    proc = None
    base = args.url.rstrip("/") if args.url else f"http://127.0.0.1:{args.port}"
    if not args.url:
        env = dict(os.environ)
        if args.model_dir:
            env["FRAUD_MODEL_DIR"] = str(Path(args.model_dir).resolve())
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "--factory", "src.api.app:create_app",
             "--host", "127.0.0.1", "--port", str(args.port), "--log-level", "warning"],
            cwd=ROOT, env=env)
    try:
        fails = smoke(base, records)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)
    for f in fails:
        print(f"LỖI: {f}", file=sys.stderr)
    print("Smoke test API: " + ("ĐẠT" if not fails else f"KHÔNG ĐẠT ({len(fails)} lỗi)"))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
