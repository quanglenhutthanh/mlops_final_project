"""Phát lại giao dịch và nhãn vào API để demo dashboard và cảnh báo (giai đoạn 5).

- Đọc một lát giao dịch theo thứ tự thời gian: mặc định tập test của snapshot mà mô hình đang phục vụ đã
  dùng (`<model-dir>/metadata.json` -> `data/validated/<snapshot>/`), hoặc thư mục CSV thô (`--data
  tests/fixtures/raw`, sinh bằng `make fixture`), hoặc thư mục snapshot bất kỳ có `data.parquet`.
- Gửi từng giao dịch vào `/predict` theo nhịp `--rate` (giao dịch/giây, 0 = nhanh nhất có thể).
  API giữ lịch sử theo khoá (uid, card1) nên phải gửi tuần tự, đúng thứ tự thời gian.
- Sau `--feedback-delay` giây, gửi nhãn thật vào `/feedback` (tầng mô hình: precision, recall).
- Tuỳ chọn làm lệch dữ liệu từ giao dịch thứ `--drift-after` trở đi, để kích cảnh báo:
  `amount` (nhân TransactionAmt với `--drift-factor`), `missing` (bỏ trống mọi cột V), `invalid` (cứ 5
  giao dịch có một giao dịch số tiền âm -> 422). Kết hợp bằng dấu phẩy: `--drift amount,missing`.
- `--warmup N`: gửi trước N giao dịch ngay trước lát cần phát (không gửi nhãn), để lịch sử theo khoá của API
  có dữ liệu như lúc phục vụ thật; không có thì giao dịch đầu lát thiếu lịch sử, điểm thấp hơn offline.

Chạy:
- dữ liệu giả lập: `python scripts/replay.py --url http://localhost:8000 --data tests/fixtures/raw`
- dữ liệu thật: `python scripts/replay.py --url http://localhost:8000 --rate 20 --limit 6000 --drift amount
  --drift-after 2000` (cần `data/validated/<snapshot>` của mô hình, tức đã chạy `make data`).

Thoát mã 0 khi chạy xong (kể cả có request lỗi, xem bảng tổng kết); 2 khi không kết nối được API hoặc không
đọc được dữ liệu.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import sys
import time
import urllib.parse
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DRIFT_MODES = ("amount", "missing", "invalid")
INVALID_EVERY = 5   # drift "invalid": cứ chừng này giao dịch có một giao dịch sai
PARTS = ("all", "train", "validation", "test")


# ---- Gọi API --------------------------------------------------------------------------------------

class Client(Protocol):
    def post(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any] | None]: ...

    def get(self, path: str) -> tuple[int, dict[str, Any] | None]: ...


class HttpClient:
    """HTTP/1.1 giữ kết nối (nhanh hơn mở kết nối mới mỗi request); mất kết nối thì mở lại một lần."""

    def __init__(self, url: str, timeout: float = 10.0) -> None:
        u = urllib.parse.urlsplit(url if "://" in url else f"http://{url}")
        if u.scheme not in ("http", "https"):
            raise ValueError(f"URL không hợp lệ: {url}")
        self.scheme, self.host, self.port = u.scheme, u.hostname or "localhost", u.port
        self.prefix = u.path.rstrip("/")
        self.timeout = timeout
        self._conn: http.client.HTTPConnection | None = None

    def _connect(self) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=self.timeout)

    def _request(self, method: str, path: str,
                 body: dict[str, Any] | None) -> tuple[int, dict[str, Any] | None]:
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json"} if data is not None else {}
        for attempt in (0, 1):
            if self._conn is None:
                self._conn = self._connect()
            try:
                self._conn.request(method, self.prefix + path, body=data, headers=headers)
                res = self._conn.getresponse()
                raw = res.read()
                break
            except (http.client.HTTPException, OSError):
                self._conn.close()
                self._conn = None
                if attempt:
                    raise
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = None
        return res.status, parsed if isinstance(parsed, dict) else None

    def post(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        return self._request("POST", path, body)

    def get(self, path: str) -> tuple[int, dict[str, Any] | None]:
        return self._request("GET", path, None)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()


# ---- Dữ liệu --------------------------------------------------------------------------------------

def _model_snapshot(model_dir: Path) -> tuple[str, dict[str, Any] | None]:
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    return meta["snapshot_id"], meta.get("split")


def load_transactions(
    data: Path | None = None,
    part: str = "test",
    model_dir: Path | None = None,
) -> pd.DataFrame:
    """Bảng giao dịch (có cột nhãn nếu nguồn có) sắp theo thời gian.

    - `data` là thư mục CSV thô (có `train_transaction.csv`) hoặc file zip: đọc như bước ingest, `part` bỏ
      qua (luôn là cả bảng).
    - `data` là thư mục snapshot (có `data.parquet`), hoặc không truyền (snapshot của mô hình trong
      `model_dir`): lấy phần `part` theo mốc chia của mô hình (hoặc `split.json` của snapshot).
    """
    from src.data import ingest
    from src.data.schema import TIME_COL
    from src.data.split import SPLIT_FILE, SplitSpec, read_split

    spec_dict: dict[str, Any] | None = None
    if data is None:
        from src.config import load_config
        from src.model.train import model_dir as default_model_dir

        cfg = load_config()
        model_dir = model_dir or default_model_dir(cfg)
        snapshot_id, spec_dict = _model_snapshot(Path(model_dir))
        data = ingest.snapshot_dir(cfg, snapshot_id)
    data = Path(data)
    if not (data / ingest.DATA_FILE).exists():
        return ingest.read_raw(data)

    if spec_dict is None and (data / SPLIT_FILE).exists():
        spec_dict = read_split(data / SPLIT_FILE).to_dict()
    filters = None
    if part != "all":
        if spec_dict is None:
            raise ValueError(f"{data} không có mốc chia, không lấy được phần {part!r}; dùng --part all")
        spec = SplitSpec.from_dict(spec_dict)
        if part == "train":
            filters = [(TIME_COL, "<", spec.validation_start)]
        elif part == "validation":
            filters = [(TIME_COL, ">=", spec.validation_start)]
            if spec.test_start is not None:
                filters.append((TIME_COL, "<", spec.test_start))
        else:
            if spec.test_start is None:
                raise ValueError("Mốc chia không có tập test; dùng --part validation")
            filters = [(TIME_COL, ">=", spec.test_start)]
    df = pd.read_parquet(data / ingest.DATA_FILE, engine="pyarrow", filters=filters)
    return df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)


def to_records(df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[bool | None]]:
    """(giao dịch dạng JSON được — NaN -> None, số numpy -> số Python —, nhãn hoặc None nếu không có)."""
    from src.data.schema import TARGET_COL

    labels: list[bool | None]
    if TARGET_COL in df.columns:
        labels = [None if v != v else bool(v) for v in df[TARGET_COL].tolist()]
    else:
        labels = [None] * len(df)
    body = df.drop(columns=[TARGET_COL], errors="ignore")
    cols = list(body.columns)
    records = []
    for row in body.itertuples(index=False, name=None):
        rec = {}
        for c, v in zip(cols, row, strict=True):
            if isinstance(v, np.generic):
                v = v.item()
            if v is None or (isinstance(v, float) and math.isnan(v)):
                v = None
            rec[c] = v
        records.append(rec)
    return records, labels


def apply_drift(rec: dict[str, Any], i: int, modes: tuple[str, ...], factor: float) -> dict[str, Any]:
    """Bản sao của giao dịch thứ `i` đã làm lệch theo `modes`."""
    out = dict(rec)
    if "amount" in modes and out.get("TransactionAmt") is not None:
        out["TransactionAmt"] = float(out["TransactionAmt"]) * factor
    if "missing" in modes:
        for c in out:
            if c.startswith("V") and c[1:].isdigit():
                out[c] = None
    if "invalid" in modes and i % INVALID_EVERY == 0:
        out["TransactionAmt"] = -1.0
    return out


# ---- Phát lại -------------------------------------------------------------------------------------

@dataclass
class ReplayStats:
    sent: int = 0
    predict_status: Counter = field(default_factory=Counter)
    feedback_status: Counter = field(default_factory=Counter)
    outcomes: Counter = field(default_factory=Counter)   # tp / fp / fn / tn theo phản hồi của API
    flagged: int = 0
    warmup: int = 0
    latencies: list[float] = field(default_factory=list)
    elapsed: float = 0.0

    def summary(self) -> dict[str, Any]:
        tp, fp, fn = (self.outcomes[k] for k in ("tp", "fp", "fn"))
        lat = np.array(self.latencies) * 1000 if self.latencies else np.array([np.nan])
        return {
            "warmup": self.warmup,
            "sent": self.sent,
            "predict_status": dict(sorted(self.predict_status.items(), key=lambda kv: str(kv[0]))),
            "feedback_status": dict(sorted(self.feedback_status.items())),
            "flagged": self.flagged,
            "outcomes": dict(sorted(self.outcomes.items())),
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "latency_ms_p50": round(float(np.nanpercentile(lat, 50)), 2),
            "latency_ms_p95": round(float(np.nanpercentile(lat, 95)), 2),
            "elapsed_s": round(self.elapsed, 1),
            "rate_per_s": round(self.sent / self.elapsed, 1) if self.elapsed else None,
        }


def _outcome(is_fraud: bool, predicted: bool) -> str:
    if predicted:
        return "tp" if is_fraud else "fp"
    return "fn" if is_fraud else "tn"


def replay_records(
    client: Client,
    records: list[dict[str, Any]],
    labels: list[bool | None],
    rate: float = 0.0,
    feedback_delay: float = 0.0,
    drift: tuple[str, ...] = (),
    *,
    drift_after: int = 0,
    drift_factor: float = 5.0,
    feedback: bool = True,
    warmup: list[dict[str, Any]] | None = None,
    progress_every: int = 500,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> ReplayStats:
    """Lõi của `replay`: gửi `records` theo thứ tự, nhãn sau `feedback_delay` giây (đồng hồ thật)."""
    unknown = [d for d in drift if d not in DRIFT_MODES]
    if unknown:
        raise ValueError(f"Kiểu drift không có: {unknown}; chọn trong {DRIFT_MODES}")
    stats = ReplayStats()
    for rec in warmup or ():
        status, _ = client.post("/predict", rec)
        stats.warmup += 1
        stats.predict_status[f"warmup_{status}"] += 1
    if warmup:
        log(f"Đã gửi {stats.warmup} giao dịch khởi động lịch sử")

    pending: deque[tuple[float, int, bool]] = deque()  # (lúc gửi nhãn, TransactionID, nhãn)

    def flush(now: float, force: bool = False) -> None:
        while pending and (force or pending[0][0] <= now):
            _, tid, label = pending.popleft()
            status, _ = client.post("/feedback", {"transaction_id": tid, "is_fraud": label})
            stats.feedback_status[status] += 1

    start = clock()
    interval = 1.0 / rate if rate > 0 else 0.0
    for i, rec in enumerate(records):
        if interval:
            wait = start + i * interval - clock()
            if wait > 0:
                sleep(wait)
        body = apply_drift(rec, i, drift, drift_factor) if drift and i >= drift_after else rec
        t0 = clock()
        status, out = client.post("/predict", body)
        stats.latencies.append(clock() - t0)
        stats.sent += 1
        stats.predict_status[status] += 1
        if status == 200 and out is not None:
            stats.flagged += bool(out.get("is_fraud"))
            label = labels[i] if i < len(labels) else None
            if label is not None:
                stats.outcomes[_outcome(label, bool(out.get("is_fraud")))] += 1
                if feedback:
                    pending.append((clock() + feedback_delay, int(out["transaction_id"]), label))
        flush(clock())
        if progress_every and (i + 1) % progress_every == 0:
            s = stats.summary()
            log(f"[{i + 1}/{len(records)}] /predict {s['predict_status']}, gắn cờ {s['flagged']}, "
                f"nhãn đã gửi {sum(stats.feedback_status.values())}, p95 {s['latency_ms_p95']} ms")
    # nhãn còn lại: chờ đến hạn rồi gửi (không chờ quá feedback_delay)
    if pending:
        wait = pending[-1][0] - clock()
        if wait > 0:
            sleep(wait)
        flush(clock(), force=True)
    stats.elapsed = clock() - start
    return stats


def replay(url: str, data_path: Path | None, rate: float, feedback_delay: float, drift: str | None,
           **options: Any) -> ReplayStats:
    """Gửi giao dịch vào `/predict` và nhãn vào `/feedback` theo nhịp `rate` (giao dịch/giây).

    `options`: `part`, `start`, `limit`, `warmup`, `model_dir`, `drift_after`, `drift_factor`, `feedback`.
    """
    part = options.pop("part", "test")
    start = int(options.pop("start", 0))
    limit = options.pop("limit", None)
    n_warmup = int(options.pop("warmup", 0))
    model_dir = options.pop("model_dir", None)
    df = load_transactions(data_path, part, model_dir)
    if start < 0 or start > len(df):
        raise ValueError(f"--start {start} ngoài bảng {len(df)} dòng")
    end = len(df) if limit is None else min(len(df), start + int(limit))
    warm_df = df.iloc[max(0, start - n_warmup):start] if n_warmup else df.iloc[0:0]
    records, labels = to_records(df.iloc[start:end])
    warm, _ = to_records(warm_df)
    modes = tuple(d.strip() for d in drift.split(",") if d.strip()) if drift else ()
    client = HttpClient(url)
    try:
        status, body = client.get("/health")
        print(f"/health -> {status} {body}")
        if status != 200:
            raise ConnectionError(f"API chưa sẵn sàng (/health trả {status})")
        print(f"Phát lại {len(records)} giao dịch ({part}, dòng {start}..{end - 1}), nhịp "
              f"{rate or 'tối đa'} gd/s, nhãn sau {feedback_delay} s, drift {modes or 'không'}"
              + (f" từ giao dịch thứ {options.get('drift_after', 0)}" if modes else ""))
        return replay_records(client, records, labels, rate, feedback_delay, modes, warmup=warm, **options)
    finally:
        client.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python scripts/replay.py", description=__doc__.splitlines()[0])
    p.add_argument("--url", default="http://localhost:8000", help="địa chỉ API (mặc định %(default)s)")
    p.add_argument("--data", type=Path, default=None,
                   help="thư mục CSV thô / zip / snapshot; mặc định snapshot của mô hình trong --model-dir")
    p.add_argument("--model-dir", type=Path, default=None, help="mặc định <paths.artifacts_dir>/model")
    p.add_argument("--part", choices=PARTS, default="test", help="phần của snapshot (mặc định %(default)s)")
    p.add_argument("--start", type=int, default=0, help="bỏ qua chừng này giao dịch đầu của phần đã chọn")
    p.add_argument("--limit", type=int, default=None, help="số giao dịch tối đa (mặc định: hết)")
    p.add_argument("--warmup", type=int, default=0,
                   help="số giao dịch ngay trước --start gửi để khởi động lịch sử")
    p.add_argument("--rate", type=float, default=20.0,
                   help="giao dịch/giây, 0 = nhanh nhất (mặc định %(default)s)")
    p.add_argument("--feedback-delay", type=float, default=5.0, help="giây chờ trước khi gửi nhãn")
    p.add_argument("--no-feedback", dest="feedback", action="store_false", help="không gửi nhãn")
    p.add_argument("--drift", default=None,
                   help=f"làm lệch dữ liệu: {', '.join(DRIFT_MODES)} (cách nhau dấu phẩy)")
    p.add_argument("--drift-after", type=int, default=0, help="bắt đầu làm lệch từ giao dịch thứ này")
    p.add_argument("--drift-factor", type=float, default=5.0,
                   help="hệ số nhân TransactionAmt cho drift amount")
    p.add_argument("--progress-every", type=int, default=500)
    args = p.parse_args(argv)
    if args.drift:
        bad = [d for d in args.drift.split(",") if d.strip() and d.strip() not in DRIFT_MODES]
        if bad:
            p.error(f"--drift không nhận {bad}; chọn trong {DRIFT_MODES}")
    if args.rate < 0 or args.feedback_delay < 0 or args.warmup < 0:
        p.error("--rate, --feedback-delay, --warmup không được âm")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        stats = replay(args.url, args.data, args.rate, args.feedback_delay, args.drift,
                       part=args.part, start=args.start, limit=args.limit, warmup=args.warmup,
                       model_dir=args.model_dir, drift_after=args.drift_after, drift_factor=args.drift_factor,
                       feedback=args.feedback, progress_every=args.progress_every)
    except (FileNotFoundError, ValueError, KeyError) as exc:  # trước OSError: FileNotFoundError là OSError
        print(f"LỖI: không đọc được dữ liệu: {exc}", file=sys.stderr)
        return 2
    except (ConnectionError, OSError, http.client.HTTPException) as exc:
        print(f"LỖI: không gọi được API {args.url}: {exc}", file=sys.stderr)
        return 2
    print("Tổng kết: " + json.dumps(stats.summary(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
