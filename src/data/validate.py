"""Kiểm tra dữ liệu: lỗi cứng dừng pipeline, cảnh báo cho qua nhưng ghi lại.

Trách nhiệm:
- Lỗi cứng (`check_hard`): chạy schema của `schema.py`, cộng thêm bảng rỗng và thời gian chưa sắp.
- Cảnh báo (`check_soft`): cột lạ, cột thiếu khi `strict_columns=False`, tỉ lệ thiếu tăng so với mốc,
  tỉ lệ fraud bất thường, giá trị phân loại mới, ít identity, khoảng trống / chồng lấn thời gian, giá trị âm.
  Ngưỡng lấy từ `config.validation`.
- Báo cáo JSON (`validation.json`) không có dấu thời gian: cùng dữ liệu cho cùng file.
- Bước pipeline (`run_validation`): ghi báo cáo vào thư mục snapshot và `paths.reports_dir`;
  không đạt thì chuyển cả snapshot sang `paths.quarantine_dir`.

Mốc so sánh (`reference`) là `profile` của snapshot đã đạt, tạo gần nhất TRƯỚC snapshot đang kiểm tra
(nên chạy lại cùng snapshot luôn có cùng mốc và cùng báo cáo); snapshot đầu tiên không có mốc.
"""
from __future__ import annotations

import json
import logging
import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.config import ValidationConfig
from src.data import schema

if TYPE_CHECKING:
    from src.config import Config

log = logging.getLogger(__name__)

REPORT_FILE = "validation.json"
MAX_EXAMPLES = 5
DAY = 86_400

# Ngưỡng mặc định khi gọi ngoài pipeline (test, notebook); pipeline dùng `cfg.validation`
DEFAULT_RULES = ValidationConfig(
    strict_columns=True,
    max_missing_increase=0.10,
    fraud_rate_min=0.005,
    fraud_rate_max=0.20,
    min_identity_coverage=0.05,
    max_time_gap_days=3,
)


@dataclass
class Issue:
    """Một lỗi hoặc cảnh báo. `rule` là mã luật (ví dụ `duplicate_id`), `examples` tối đa 5 dòng."""

    rule: str
    message: str
    column: str | None = None
    n_failed: int | None = None
    examples: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ValidationReport:
    n_rows: int
    n_cols: int = 0
    snapshot_id: str | None = None
    schema_version: str = schema.SCHEMA_VERSION
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    profile: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.errors

    def rules(self, level: str = "errors") -> set[str]:
        return {i.rule for i in getattr(self, level)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "schema_version": self.schema_version,
            "passed": self.passed,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "errors": [asdict(i) for i in self.errors],
            "warnings": [asdict(i) for i in self.warnings],
            "profile": self.profile,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ValidationReport:
        return cls(
            n_rows=d["n_rows"],
            n_cols=d.get("n_cols", 0),
            snapshot_id=d.get("snapshot_id"),
            schema_version=d.get("schema_version", schema.SCHEMA_VERSION),
            errors=[Issue(**i) for i in d.get("errors", [])],
            warnings=[Issue(**i) for i in d.get("warnings", [])],
            profile=d.get("profile", {}),
        )


# ---- Tiện ích ------------------------------------------------------------------------------

def _jsonable(v: Any) -> Any:
    """Đưa giá trị numpy / NaN về kiểu JSON được."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def _examples(df: pd.DataFrame, index: list[Any], column: str | None) -> list[dict[str, Any]]:
    out = []
    for idx in index[:MAX_EXAMPLES]:
        if idx is None or idx not in df.index:
            continue
        row: dict[str, Any] = {}
        if schema.ID_COL in df.columns:
            row[schema.ID_COL] = _jsonable(df.at[idx, schema.ID_COL])
        if column is not None and column in df.columns:
            row["value"] = _jsonable(df.at[idx, column])
        out.append(row)
    return out


def _rule_of(check: str) -> str:
    if check == "column_in_dataframe":
        return "missing_column"
    if check.startswith(("dtype(", "coerce_dtype(")):
        return "wrong_dtype"
    if check == "not_nullable":
        return "null_in_key"
    if check == "field_uniqueness":
        return "duplicate_id"
    return check  # tên do schema đặt: bad_target, bad_time, bad_amount, bad_card1


_MESSAGES = {
    "missing_column": "thiếu cột bắt buộc",
    "wrong_dtype": "không ép được về kiểu {dtype}",
    "null_in_key": "có ô thiếu ở cột không được thiếu",
    "duplicate_id": "TransactionID bị trùng",
    "bad_target": "nhãn ngoài {{0, 1}}",
    "bad_time": "TransactionDT âm",
    "bad_amount": "TransactionAmt <= 0 hoặc không hữu hạn",
    "bad_card1": "card1 âm",
}


def _issues_from_failures(df: pd.DataFrame, fc: pd.DataFrame) -> list[Issue]:
    fc = fc.copy()
    fc["rule"] = fc["check"].astype(str).map(_rule_of)
    issues: list[Issue] = []
    # Cột thiếu: mỗi cột một lỗi, tên cột nằm ở failure_case
    missing = fc[fc["rule"] == "missing_column"]
    for col in sorted(set(missing["failure_case"].astype(str)), key=schema.ALL_COLS.index):
        issues.append(Issue("missing_column", _MESSAGES["missing_column"], column=col))
    rest = fc[fc["rule"] != "missing_column"]
    bad_dtype_cols = set(rest.loc[rest["rule"] == "wrong_dtype", "column"])
    order = {c: i for i, c in enumerate(schema.ALL_COLS)}
    keys = sorted({(r, c) for r, c in zip(rest["rule"], rest["column"], strict=True)},
                  key=lambda k: (order.get(k[1], len(order)), k[0]))
    for rule, col in keys:
        part = rest[(rest["rule"] == rule) & (rest["column"] == col)]
        idx = [i for i in part["index"].tolist() if i is not None and not pd.isna(i)]
        idx = list(dict.fromkeys(idx))
        if not idx and col in bad_dtype_cols and rule != "wrong_dtype":
            continue  # kiểm tra giá trị không chạy được vì sai kiểu; đã có lỗi wrong_dtype
        n_failed = len(idx) if idx else None
        message = _MESSAGES.get(rule, rule).format(dtype=schema.DTYPES.get(col, "?"))
        issues.append(Issue(rule, message, column=col, n_failed=n_failed, examples=_examples(df, idx, col)))
    return issues


def _has_identity(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in schema.IDENTITY_FEATURE_COLS if c in df.columns]
    if not cols:
        return pd.Series(False, index=df.index)
    return df[cols].notna().any(axis=1)


# ---- Kiểm tra ------------------------------------------------------------------------------

def profile(df: pd.DataFrame) -> dict[str, Any]:
    """Số đo tóm tắt dùng làm mốc so sánh cho lần sau (và cho giám sát dữ liệu)."""
    out: dict[str, Any] = {"n_rows": len(df)}
    tgt = df.get(schema.TARGET_COL)
    out["fraud_rate"] = (
        round(float(tgt.mean()), 6) if tgt is not None and len(df) and pd.api.types.is_numeric_dtype(tgt)
        else None
    )
    t = df.get(schema.TIME_COL)
    out["time_range"] = (
        [int(t.min()), int(t.max())] if t is not None and len(df) and pd.api.types.is_numeric_dtype(t)
        and t.notna().all() else None
    )
    out["identity_coverage"] = round(float(_has_identity(df).mean()), 6) if len(df) else None
    miss = df.isna().mean() if len(df) else pd.Series(dtype=float)
    out["missing_rate"] = {c: round(float(miss[c]), 6) for c in df.columns if c in miss.index}
    return out


def check_hard(
    df: pd.DataFrame,
    require_target: bool = True,
    strict_columns: bool = True,
    require_sorted: bool = False,
) -> list[Issue]:
    """Lỗi cứng: bảng rỗng, thiếu cột, sai kiểu, ô thiếu ở cột khoá, nhãn ngoài {0, 1}, ID trùng,
    thời gian / số tiền / card1 không hợp lệ, và (với snapshot) thời gian chưa sắp tăng dần."""
    if len(df) == 0:
        return [Issue("empty", "bảng không có dòng nào")]
    issues: list[Issue] = []
    fc = schema.schema_failures(df, require_target=require_target, strict_columns=strict_columns)
    if fc is not None:
        issues.extend(_issues_from_failures(df, fc))
    t = df.get(schema.TIME_COL)
    if (require_sorted and t is not None and pd.api.types.is_numeric_dtype(t)
            and not t.is_monotonic_increasing):
        bad = df.index[np.flatnonzero(np.diff(t.to_numpy()) < 0) + 1].tolist()
        issues.append(Issue("not_sorted", "TransactionDT không tăng dần", column=schema.TIME_COL,
                            n_failed=len(bad), examples=_examples(df, bad, schema.TIME_COL)))
    return issues


def check_soft(
    df: pd.DataFrame,
    reference: dict[str, Any] | None = None,
    rules: ValidationConfig = DEFAULT_RULES,
    extra_columns: list[str] | tuple[str, ...] = (),
    current: dict[str, Any] | None = None,
) -> list[Issue]:
    """Cảnh báo, không chặn pipeline.

    `reference` là `profile` của snapshot đạt trước đó; `extra_columns` là cột lạ đã bị bỏ lúc ingest
    (ghi trong manifest); `current` là `profile(df)` nếu đã tính sẵn.
    """
    cur = current if current is not None else profile(df)
    out: list[Issue] = []

    extra = sorted(set(extra_columns) | {c for c in df.columns if c not in schema.DTYPES})
    for c in extra:
        out.append(Issue("extra_column", "cột ngoài schema, bị bỏ qua", column=c))

    if not rules.strict_columns:
        required = set(schema.required_columns(strict_columns=False))
        for c in schema.ALL_COLS:
            if c not in df.columns and c not in required:
                out.append(Issue("missing_column", "thiếu cột (strict_columns=false nên chỉ cảnh báo)",
                                 column=c))

    miss = cur.get("missing_rate", {})
    ref_miss = (reference or {}).get("missing_rate", {})
    for c, rate in miss.items():
        if c in ref_miss and rate - ref_miss[c] > rules.max_missing_increase:
            out.append(Issue("missing_rate_up", f"tỉ lệ thiếu tăng từ {ref_miss[c]:.4f} lên {rate:.4f}",
                             column=c))
        elif not ref_miss and rate == 1.0 and len(df):
            out.append(Issue("all_missing", "cột thiếu toàn bộ", column=c))

    fr = cur.get("fraud_rate")
    if fr is not None and not rules.fraud_rate_min <= fr <= rules.fraud_rate_max:
        out.append(Issue("fraud_rate", f"tỉ lệ fraud {fr:.4f} ngoài khoảng "
                                       f"[{rules.fraud_rate_min}, {rules.fraud_rate_max}]",
                         column=schema.TARGET_COL))

    for c, known in schema.KNOWN_VALUES.items():
        if c not in df.columns:
            continue
        vals = df[c].dropna()
        unseen = vals[~vals.isin(known)]
        if len(unseen):
            seen = sorted(map(str, unseen.unique()))[:MAX_EXAMPLES]
            out.append(Issue("unseen_category", f"giá trị chưa gặp: {', '.join(seen)}", column=c,
                             n_failed=len(unseen), examples=_examples(df, unseen.index.tolist(), c)))

    cov = cur.get("identity_coverage")
    if cov is not None and cov < rules.min_identity_coverage:
        out.append(Issue("identity_coverage", f"chỉ {cov:.4f} giao dịch có identity"))

    t = df.get(schema.TIME_COL)
    if t is not None and len(df) > 1 and pd.api.types.is_numeric_dtype(t) and t.notna().all():
        gap = float(np.diff(np.sort(t.to_numpy())).max()) / DAY
        if gap > rules.max_time_gap_days:
            out.append(Issue("time_gap", f"khoảng trống {gap:.1f} ngày giữa hai giao dịch liên tiếp",
                             column=schema.TIME_COL))
    ref_range = (reference or {}).get("time_range")
    tr = cur.get("time_range")
    if ref_range and tr and tr[0] <= ref_range[1]:
        msg = f"lô bắt đầu ({tr[0]}) trước thời điểm cuối của mốc ({ref_range[1]})"
        out.append(Issue("time_overlap", msg, column=schema.TIME_COL))

    for c in ["D1"] + schema.C_COLS:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            neg = df.index[(df[c] < 0).to_numpy()]
            if len(neg):
                out.append(Issue("negative_value", "giá trị âm", column=c, n_failed=len(neg),
                                 examples=_examples(df, neg.tolist(), c)))
    return out


def validate(
    df: pd.DataFrame,
    reference: dict[str, Any] | None = None,
    rules: ValidationConfig = DEFAULT_RULES,
    *,
    require_target: bool = True,
    require_sorted: bool = False,
    extra_columns: list[str] | tuple[str, ...] = (),
    snapshot_id: str | None = None,
) -> ValidationReport:
    """Chạy cả hai loại kiểm tra, trả về báo cáo."""
    cur = profile(df)
    report = ValidationReport(n_rows=len(df), n_cols=df.shape[1], snapshot_id=snapshot_id, profile=cur)
    report.errors = check_hard(df, require_target=require_target, strict_columns=rules.strict_columns,
                               require_sorted=require_sorted)
    report.warnings = check_soft(df, reference, rules, extra_columns, current=cur)
    return report


# ---- Ghi báo cáo, cách ly ------------------------------------------------------------------

def write_json_if_changed(data: dict[str, Any], path: Path) -> Path:
    """Ghi JSON (thụt lề, khoá giữ thứ tự); nội dung không đổi thì không ghi lại (giữ mtime)."""
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
    return path


def write_report(report: ValidationReport, path: Path) -> Path:
    """Ghi báo cáo kiểm tra ra JSON."""
    return write_json_if_changed(report.to_dict(), Path(path))


def read_report(path: Path) -> ValidationReport:
    return ValidationReport.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def quarantine(snapshot_dir: Path, report: ValidationReport, out_dir: Path) -> Path:
    """Chuyển cả thư mục snapshot không đạt sang vùng cách ly (kèm báo cáo); trả về thư mục mới."""
    snapshot_dir = Path(snapshot_dir)
    dest = Path(out_dir) / snapshot_dir.name
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(snapshot_dir), str(dest))
    write_report(report, dest / REPORT_FILE)
    return dest


def find_reference(
    validated_dir: Path, exclude: str | None = None, before: str | None = None
) -> dict[str, Any] | None:
    """`profile` của snapshot đã đạt kiểm tra, tạo gần nhất (theo `created_at` trong manifest) nhưng trước
    thời điểm `before`; bỏ qua `exclude`."""
    from src.data.ingest import MANIFEST_FILE

    best: tuple[str, dict[str, Any]] | None = None
    for rep_path in Path(validated_dir).glob(f"*/{REPORT_FILE}"):
        snap = rep_path.parent
        if snap.name == exclude or not (snap / MANIFEST_FILE).exists():
            continue
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        if not rep.get("passed"):
            continue
        created = json.loads((snap / MANIFEST_FILE).read_text(encoding="utf-8")).get("created_at", "")
        if before is not None and created >= before:
            continue
        if best is None or created > best[0]:
            best = (created, rep.get("profile", {}))
    return best[1] if best else None


def run_validation(cfg: Config, snapshot_id: str | None = None) -> ValidationReport:
    """Bước validate của pipeline: kiểm tra snapshot (mặc định snapshot mới nhất), ghi báo cáo,
    cách ly nếu không đạt."""
    from src.data import ingest

    snap_dir = ingest.snapshot_dir(cfg, snapshot_id)
    df, manifest = ingest.read_snapshot(snap_dir)
    reference = find_reference(cfg.paths.validated_dir, exclude=manifest.snapshot_id,
                               before=manifest.created_at)
    report = validate(
        df, reference, cfg.validation,
        require_target=manifest.split == "train",
        require_sorted=True,
        extra_columns=manifest.extra_columns,
        snapshot_id=manifest.snapshot_id,
    )
    del df
    write_report(report, cfg.paths.reports_dir / f"data_validation_{manifest.snapshot_id}.json")
    if report.passed:
        write_report(report, snap_dir / REPORT_FILE)
        log.info("Dữ liệu đạt kiểm tra: %s (%d cảnh báo)", manifest.snapshot_id, len(report.warnings))
    else:
        dest = quarantine(snap_dir, report, cfg.paths.quarantine_dir)
        ingest.clear_latest(cfg, manifest.snapshot_id)
        log.error("Dữ liệu KHÔNG đạt kiểm tra (%s): %s. Đã chuyển sang %s",
                  manifest.snapshot_id, ", ".join(sorted(report.rules())), dest)
    for w in report.warnings:
        log.warning("Cảnh báo dữ liệu [%s] %s: %s", w.rule, w.column or "", w.message)
    return report
