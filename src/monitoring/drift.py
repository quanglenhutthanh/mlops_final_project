"""Đo drift bằng PSI (Population Stability Index) so với mốc lấy từ tập train.

Trách nhiệm:
- `fit_reference`: chia bin theo phân vị của train cho từng cột số (và cho điểm dự đoán),
  lưu biên bin và tỉ lệ kỳ vọng; lưu kèm mô hình.
- `psi`: PSI giữa hai phân phối theo bin; 0,1 là ngưỡng chú ý, 0,2 là ngưỡng cảnh báo
  (`config.monitoring`).
- `drift_report`: bảng PSI cho một lô dữ liệu mới (dữ liệu phát lại hoặc request đã ghi).
- `build_reference` / `run_drift_step` (bước `drift` của pipeline, hoặc `python -m src.monitoring.drift`):
  dựng mốc cho mô hình đã lưu và ghi `drift_reference.json` vào thư mục mô hình, để image API mang theo.
- `DriftMonitor`: cửa sổ trượt các giao dịch gần nhất ở API; `/metrics` xuất PSI của cửa sổ so với mốc.

Mốc gồm ba loại cột:
- cột thô trong `config.monitoring.psi_features` và `missing_ratio` (tỉ lệ cột thô bị thiếu của một giao
  dịch, cùng định nghĩa với API): lấy trên tập train;
- `score` (điểm dự đoán): lấy trên tập validation, vì điểm của mô hình trên chính dữ liệu nó học bị
  lệch (tập trung về 0 và 1 hơn) so với điểm trên dữ liệu mới.

Đổi mô hình thì phải đặt lại mốc của điểm dự đoán.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import threading
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.config import Config

log = logging.getLogger(__name__)

REFERENCE_FILE = "drift_reference.json"   # nằm trong thư mục mô hình
REFERENCE_FORMAT = 1
SCORE = "score"                  # tên cột điểm dự đoán trong mốc
MISSING_RATIO = "missing_ratio"  # tên cột tỉ lệ ô thiếu trong mốc
LEVELS = ("ok", "warn", "alert")


@dataclass
class FeatureReference:
    name: str
    edges: list[float]      # biên bin, gồm cả -inf và +inf
    expected: list[float]   # tỉ lệ mỗi bin trên train (bin cuối cho NaN)

    @property
    def n_bins(self) -> int:
        """Số bin giá trị (không tính bin NaN)."""
        return len(self.edges) - 1

    def to_dict(self) -> dict[str, Any]:
        # JSON không có inf: ghi biên dạng chuỗi "-inf" / "inf"
        d = asdict(self)
        d["edges"] = [e if math.isfinite(e) else str(e) for e in self.edges]
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FeatureReference:
        return cls(name=str(d["name"]), edges=[float(e) for e in d["edges"]],
                   expected=[float(p) for p in d["expected"]])


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-6) -> float:
    """PSI = sum((a - e) * ln(a / e)) trên các bin, chặn dưới bằng `eps`."""
    e = np.clip(np.asarray(expected, dtype="float64"), eps, None)
    a = np.clip(np.asarray(actual, dtype="float64"), eps, None)
    if e.shape != a.shape:
        raise ValueError(f"Số bin khác nhau: {e.shape} và {a.shape}")
    return float(np.sum((a - e) * np.log(a / e)))


def _numeric(values: pd.Series | np.ndarray | Iterable[Any], name: str) -> np.ndarray:
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    if s.dtype == object:
        s = s.where(s.notna(), np.nan)
        try:
            return s.astype("float64").to_numpy()
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Cột {name} không phải cột số") from exc
    if not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)):
        raise ValueError(f"Cột {name} không phải cột số ({s.dtype})")
    return s.astype("float64").to_numpy()


def bin_proportions(values: pd.Series, ref: FeatureReference) -> np.ndarray:
    """Tỉ lệ giá trị rơi vào từng bin của `ref` (bin i là [edges[i], edges[i+1])), bin cuối là NaN.

    Tổng bằng 1; dãy rỗng trả toàn 0.
    """
    v = _numeric(values, ref.name)
    out = np.zeros(ref.n_bins + 1, dtype="float64")
    if len(v) == 0:
        return out
    nan = np.isnan(v)
    idx = np.searchsorted(np.asarray(ref.edges[1:-1], dtype="float64"), v[~nan], side="right")
    out[: ref.n_bins] = np.bincount(idx, minlength=ref.n_bins)
    out[-1] = nan.sum()
    return out / len(v)


def _edges(v: np.ndarray, bins: int) -> list[float]:
    """Biên bin theo phân vị của phần không NaN; trùng giá trị (cột rời rạc) thì gộp bin.

    Phân vị lấy đúng giá trị có trong dữ liệu (`method="lower"`), không nội suy, để biên của cột rời rạc
    (C1, D1...) rơi đúng vào giá trị thật.
    """
    finite = v[~np.isnan(v)]
    if len(finite) == 0:
        inner: list[float] = []
    else:
        q = np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1], method="lower")
        inner = [float(x) for x in np.unique(q)]
        # Cột gần như hằng: biên duy nhất là giá trị nhỏ nhất -> bin đầu rỗng; vẫn hợp lệ.
    return [-math.inf, *inner, math.inf]


def fit_reference(df: pd.DataFrame, columns: list[str], bins: int = 10) -> dict[str, FeatureReference]:
    """Mốc cho từng cột số của `df`: `bins` bin theo phân vị (ít hơn nếu cột rời rạc) + một bin NaN."""
    if bins < 2:
        raise ValueError("Cần ít nhất 2 bin")
    if len(df) == 0:
        raise ValueError("Không dựng được mốc từ bảng rỗng")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột: {missing}")
    out: dict[str, FeatureReference] = {}
    for c in columns:
        v = _numeric(df[c], c)
        ref = FeatureReference(name=c, edges=_edges(v, bins), expected=[])
        ref.expected = [float(p) for p in bin_proportions(pd.Series(v), ref)]
        out[c] = ref
    return out


def level(value: float, warn: float = 0.1, alert: float = 0.2) -> str:
    if value >= alert:
        return "alert"
    return "warn" if value >= warn else "ok"


def drift_report(
    reference: dict[str, FeatureReference], current: pd.DataFrame, warn: float = 0.1, alert: float = 0.2
) -> pd.DataFrame:
    """Một dòng mỗi cột: psi, mức (ok / warn / alert)."""
    rows = []
    for name, ref in reference.items():
        if name not in current.columns:
            continue
        value = psi(np.asarray(ref.expected), bin_proportions(current[name], ref))
        rows.append({"feature": name, "psi": value, "level": level(value, warn, alert),
                     "n": int(len(current))})
    report = pd.DataFrame(rows, columns=["feature", "psi", "level", "n"])
    return report.sort_values("psi", ascending=False, ignore_index=True)


def save_reference(reference: dict[str, FeatureReference], path: Path,
                   meta: Mapping[str, Any] | None = None) -> Path:
    """Ghi mốc ra JSON (kèm `meta`: mô hình, snapshot, tập dữ liệu đã dùng)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"format_version": REFERENCE_FORMAT, "meta": dict(meta or {}),
           "features": {name: ref.to_dict() for name, ref in reference.items()}}
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def read_reference(path: Path) -> tuple[dict[str, FeatureReference], dict[str, Any]]:
    """(mốc, meta) từ file do `save_reference` ghi."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("format_version") != REFERENCE_FORMAT:
        raise ValueError(f"Mốc drift định dạng {doc.get('format_version')}, chỉ đọc được {REFERENCE_FORMAT}")
    ref = {name: FeatureReference.from_dict(d) for name, d in doc["features"].items()}
    for r in ref.values():
        if len(r.expected) != r.n_bins + 1:
            raise ValueError(f"Mốc của {r.name} hỏng: {len(r.edges)} biên, {len(r.expected)} tỉ lệ")
    return ref, dict(doc.get("meta", {}))


def load_reference(path: Path) -> dict[str, FeatureReference]:
    return read_reference(path)[0]


# ---- Dựng mốc cho mô hình đã lưu -------------------------------------------------------------

def missing_ratio(df: pd.DataFrame) -> pd.Series:
    """Tỉ lệ cột thô bị thiếu của từng giao dịch, cùng định nghĩa với API (`service.raw_frame`).

    Cột thô của schema không có trong `df` được tính là thiếu (như request không gửi cột đó).
    """
    from src.api.service import INPUT_COLS

    present = [c for c in INPUT_COLS if c in df.columns]
    absent = len(INPUT_COLS) - len(present)
    return (df[present].isna().sum(axis=1) + absent) / len(INPUT_COLS)


def build_reference(
    model_dir: Path, cfg: Config
) -> tuple[dict[str, FeatureReference], dict[str, Any]]:
    """Mốc cho mô hình trong `model_dir`, trên đúng snapshot và mốc chia ghi trong `metadata.json`."""
    from src.data.split import SplitSpec, time_split
    from src.features.build import load_feature_frame
    from src.model.train import load_artifacts, score

    model, pipe, meta = load_artifacts(Path(model_dir))
    spec = SplitSpec.from_dict(meta["split"])
    df = load_feature_frame(cfg, meta["snapshot_id"])
    parts = time_split(df, spec, cfg.columns.time)
    del df
    mon = cfg.monitoring
    cols = [c for c in mon.psi_features if c in parts.train.columns]
    if len(cols) != len(mon.psi_features):
        log.warning("Bỏ qua cột không có trong dữ liệu: %s", sorted(set(mon.psi_features) - set(cols)))
    train = parts.train[cols].copy()
    train[MISSING_RATIO] = missing_ratio(parts.train)
    reference = fit_reference(train, [*cols, MISSING_RATIO], mon.psi_bins)
    score_set = "validation" if len(parts.validation) else "train"
    scored = getattr(parts, score_set)
    scores = pd.DataFrame({SCORE: score(model, pipe.transform(scored))})
    reference.update(fit_reference(scores, [SCORE], mon.psi_bins))
    info = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_run_id": meta.get("run_id"),
        "model_created_at": meta.get("created_at"),
        "snapshot_id": meta["snapshot_id"],
        "feature_sets": {"features": "train", SCORE: score_set},
        "n_rows": {"train": int(len(parts.train)), score_set: int(len(scored))},
        "bins": mon.psi_bins,
        "train_mean": {c: float(np.nanmean(train[c].to_numpy(dtype="float64"))) for c in train.columns},
        "score_mean": float(scores[SCORE].mean()),
    }
    return reference, info


def run_drift_step(cfg: Config, model_dir: Path | None = None) -> Path:
    """Bước `drift` của pipeline: dựng mốc cho mô hình đã lưu, ghi `<model_dir>/drift_reference.json`."""
    from src.model.train import model_dir as default_model_dir

    out_dir = Path(model_dir) if model_dir is not None else default_model_dir(cfg)
    reference, info = build_reference(out_dir, cfg)
    path = save_reference(reference, out_dir / REFERENCE_FILE, info)
    log.info("Đã ghi mốc drift (%d cột) vào %s", len(reference), path)
    return path


# ---- Theo dõi online ở API -------------------------------------------------------------------

class DriftMonitor:
    """Cửa sổ trượt `window` giao dịch gần nhất cho mỗi cột của mốc; PSI tính khi được hỏi (lúc scrape).

    An toàn khi nhiều luồng cùng gọi (một khoá cho cả cửa sổ).
    """

    def __init__(self, reference: Mapping[str, FeatureReference], window: int = 2000,
                 min_samples: int = 200, meta: Mapping[str, Any] | None = None) -> None:
        if window < 1 or min_samples < 1:
            raise ValueError("window và min_samples phải dương")
        self.reference = dict(reference)
        self.window = int(window)
        self.min_samples = min(int(min_samples), self.window)
        self.meta = dict(meta or {})
        self._values: dict[str, deque[float]] = {n: deque(maxlen=self.window) for n in self.reference}
        self._lock = threading.Lock()

    @classmethod
    def from_file(cls, path: Path, window: int = 2000, min_samples: int = 200) -> DriftMonitor:
        reference, meta = read_reference(path)
        return cls(reference, window, min_samples, meta)

    @property
    def features(self) -> list[str]:
        return list(self.reference)

    def observe(self, values: Mapping[str, Any]) -> None:
        """Ghi một giao dịch; cột của mốc không có trong `values` hoặc không phải số -> NaN."""
        row = {}
        for name in self.reference:
            v = values.get(name)
            try:
                row[name] = math.nan if v is None else float(v)
            except (TypeError, ValueError):
                row[name] = math.nan
        with self._lock:
            for name, v in row.items():
                self._values[name].append(v)

    def n_samples(self) -> int:
        with self._lock:
            return max((len(d) for d in self._values.values()), default=0)

    def psi(self) -> dict[str, float]:
        """PSI của cửa sổ hiện tại so với mốc, cho các cột đã có ít nhất `min_samples` giá trị."""
        with self._lock:
            snap = {n: np.fromiter(d, dtype="float64", count=len(d)) for n, d in self._values.items()}
        out = {}
        for name, v in snap.items():
            if len(v) < self.min_samples:
                continue
            ref = self.reference[name]
            out[name] = psi(np.asarray(ref.expected), bin_proportions(pd.Series(v), ref))
        return out


def main(argv: list[str] | None = None) -> int:
    """`python -m src.monitoring.drift [--model-dir DIR] [--set k=v]`: dựng mốc cho mô hình đã lưu."""
    from src.config import load_config, parse_overrides

    p = argparse.ArgumentParser(prog="python -m src.monitoring.drift", description=main.__doc__)
    p.add_argument("--model-dir", type=Path, default=None, help="mặc định <paths.artifacts_dir>/model")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KHOÁ=GIÁ_TRỊ")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, parse_overrides(args.overrides))
    try:
        path = run_drift_step(cfg, args.model_dir)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        log.error("Không dựng được mốc drift: %s", exc)
        return 2
    reference, info = read_reference(path)
    for name, ref in reference.items():
        log.info("  %-15s %2d bin", name, ref.n_bins)
    log.info("Trung bình train: %s", info.get("train_mean"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
