"""Hàm đánh giá và ghi kết quả dùng chung.

Quy ước: `y_score` càng CAO thì càng nghi là fraud.
- Với predict_proba: dùng cột xác suất của lớp 1.
- Với IsolationForest / OneClassSVM: score_samples() cho điểm cao = bình thường,
  nên phải đổi dấu: y_score = -model.score_samples(X).
- Với Autoencoder: y_score = reconstruction error.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from .config import RESULTS_DIR, TARGET_PRECISION

RESULTS_FILE = RESULTS_DIR / "results.csv"


@contextmanager
def timer():
    """Đo thời gian một khối lệnh.

    with timer() as t:
        model.fit(X, y)
    print(t["seconds"])
    """
    info = {"seconds": None}
    start = time.perf_counter()
    yield info
    info["seconds"] = round(time.perf_counter() - start, 2)


def recall_at_precision(y_true, y_score, target_precision: float = TARGET_PRECISION) -> float:
    """Recall cao nhất đạt được khi precision >= target_precision."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ok = precision >= target_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def best_f1(y_true, y_score) -> dict:
    """Ngưỡng cho F1 cao nhất trên tập đang đánh giá, kèm precision/recall tại đó."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision, recall = precision[:-1], recall[:-1]  # bỏ điểm cuối không có ngưỡng
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.argmax(f1))
    return {
        "threshold": float(thresholds[i]),
        "precision": float(precision[i]),
        "recall": float(recall[i]),
        "f1": float(f1[i]),
    }


def evaluate(y_true, y_score) -> dict:
    """Tính toàn bộ metric của bảng kết quả chung."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    f1 = best_f1(y_true, y_score)
    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        f"recall_at_p{TARGET_PRECISION}": recall_at_precision(y_true, y_score),
        "best_f1": f1["f1"],
        "precision_at_best_f1": f1["precision"],
        "recall_at_best_f1": f1["recall"],
        "best_f1_threshold": f1["threshold"],
    }


def evaluate_time_cv(fit_predict, X: pd.DataFrame, y: np.ndarray, folds) -> dict:
    """Chạy cùng một phương pháp trên các fold thời gian để đo độ ổn định.

    fit_predict(X_train, y_train, X_valid) -> y_score cho X_valid.
    Mọi tiền xử lý cần fit (scale, impute, resample...) phải nằm TRONG fit_predict.
    folds: kết quả của common.data.time_folds(df) (X, y phải theo cùng thứ tự đã sắp xếp).
    """
    scores = []
    for k, (tr, va) in enumerate(folds):
        y_score = fit_predict(X.iloc[tr], y[tr], X.iloc[va])
        pr = average_precision_score(y[va], y_score)
        scores.append(pr)
        print(f"  fold {k}: PR-AUC = {pr:.4f}  (train {len(tr):,} dòng, valid {len(va):,} dòng)")
    return {
        "cv_pr_auc_mean": float(np.mean(scores)),
        "cv_pr_auc_std": float(np.std(scores)),
        "cv_pr_auc_folds": [round(float(s), 4) for s in scores],
    }


def log_result(method: str, variant: str, metrics: dict, train_seconds=None,
               predict_seconds=None, author: str = "", notes: str = "") -> pd.DataFrame:
    """Ghi một dòng kết quả vào results/results.csv (nối thêm, không ghi đè).

    method: một trong "baseline", "supervised", "reconstruction", "one_class", "smote", "combined".
    variant: tên biến thể cụ thể, VD "lgbm_scale_pos_weight=27".
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "method": method,
        "variant": variant,
        **{k: (str(v) if isinstance(v, list) else v) for k, v in metrics.items()},
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "author": author,
        "notes": notes,
    }
    new = pd.DataFrame([row])
    if RESULTS_FILE.exists():
        old = pd.read_csv(RESULTS_FILE)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(RESULTS_FILE, index=False)
    return new


def load_results() -> pd.DataFrame:
    """Đọc bảng kết quả chung, sắp theo PR-AUC giảm dần."""
    if not RESULTS_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(RESULTS_FILE).sort_values("pr_auc", ascending=False)
