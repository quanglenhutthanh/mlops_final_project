"""09. Ba hướng còn lại (autoencoder, IsolationForest, SMOTE) trên bảng feature Kaggle 263 cột của pilot 08.

CẢNH BÁO — CÓ NHÌN TƯƠNG LAI: feature lấy nguyên từ pilot 08 (`08_kaggle_pipeline.build_features`),
nên label encoding, frequency encoding và thống kê uid được tính trên train + test Kaggle gộp lại.
Kết quả chỉ là mốc tham chiếu "kiểu Kaggle", KHÔNG đưa vào `src/`.

Mỗi hướng giữ nguyên cách làm của pilot tương ứng (02, 03, 04), chỉ thay 431 cột gốc + BasePreprocessor
bằng 263 cột Kaggle. Bước cần fit (chuẩn hoá, cắt quantile, SMOTE, mô hình) chỉ fit trên train,
và fit lại trong từng fold CV.

Chạy từ pilot/:
    ../.venv/bin/python -u 09_kaggle_other_methods.py > results/09_kaggle_other_methods.log 2>&1
    ../.venv/bin/python 09_kaggle_other_methods.py --quick    # thử nhanh trên mẫu nhỏ, không ghi kết quả
"""
import gc
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
# torch PHẢI được nạp trước lightgbm (pilot 08 nạp lightgbm): nếu nạp lightgbm trước, hai bản
# OpenMP xung đột và train autoencoder bị segfault (đã thử trên máy này, torch 2.4.1 + lightgbm 4.7.0).
import torch  # noqa: E402
from torch import nn  # noqa: E402

PILOT_DIR = Path.cwd()
assert PILOT_DIR.name == "pilot", "Phải chạy script với cwd = pilot/"

# Dùng lại toàn bộ thiết lập + feature + fit_tuned của pilot 08 (tên file bắt đầu bằng số nên phải nạp qua importlib)
_spec = importlib.util.spec_from_file_location("p08", PILOT_DIR / "08_kaggle_pipeline.py")
p08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p08)

import lightgbm as lgb  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402

from common import (SEED, DenseTransformer, evaluate, evaluate_time_cv, log_result,  # noqa: E402
                    time_folds, time_split, timer)

_ev = p08._ev
_ev.RESULTS_FILE = _ev.RESULTS_DIR / "results_kaggle_other.csv"
QUICK = "--quick" in sys.argv
log = p08.log
LEAK = "CÓ NHÌN TƯƠNG LAI: feature 263 cột của pilot 08 (encoding và thống kê uid tính trên train + test Kaggle)"


# =====================================================================================
# 02. Autoencoder — giống hệt 02_reconstruction.ipynb
# =====================================================================================
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CLIP_Q = 0.005
MAX_EPOCHS = 20
MAX_SECONDS = 300
BATCH = 1024


class AE(nn.Module):
    def __init__(self, d, h=128, k=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, k), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(Z_normal, verbose=False):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = AE(Z_normal.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X = torch.from_numpy(np.ascontiguousarray(Z_normal))
    start = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(X)))
        total = 0.0
        for i in range(0, len(X), BATCH):
            xb = X[perm[i:i + BATCH]].to(DEVICE)
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        elapsed = time.perf_counter() - start
        if verbose:
            log(f"  epoch {epoch + 1}: loss = {total / len(X):.4f}  ({elapsed:.0f}s)")
        if elapsed > MAX_SECONDS:
            log(f"  dừng sau {epoch + 1} epoch vì quá {MAX_SECONDS}s")
            break
    return model


@torch.no_grad()
def recon_error(model, Z):
    model.eval()
    out = []
    for i in range(0, len(Z), 8192):
        xb = torch.from_numpy(np.ascontiguousarray(Z[i:i + 8192])).to(DEVICE)
        out.append(((model(xb) - xb) ** 2).mean(dim=1).cpu().numpy())
    return np.concatenate(out)


def fit_predict_ae(X_tr, y_tr, X_va, verbose=False):
    dense = DenseTransformer(scale=True).fit(X_tr)
    Z_norm = dense.transform(X_tr[y_tr == 0])
    lo = np.quantile(Z_norm, CLIP_Q, axis=0).astype("float32")
    hi = np.quantile(Z_norm, 1 - CLIP_Q, axis=0).astype("float32")
    ae = train_ae(np.clip(Z_norm, lo, hi), verbose=verbose)
    del Z_norm; gc.collect()
    return recon_error(ae, np.clip(dense.transform(X_va), lo, hi))


# =====================================================================================
# 03. IsolationForest — giống hệt 03_one_class.ipynb
# =====================================================================================
def fit_predict_iforest(X_tr, y_tr, X_va, verbose=False):
    dense = DenseTransformer(scale=True).fit(X_tr)
    m = IsolationForest(random_state=SEED, n_jobs=-1)
    m.fit(dense.transform(X_tr[y_tr == 0]))
    return -m.score_samples(dense.transform(X_va))


# =====================================================================================
# 04. SMOTE — như 04_smote.ipynb, thêm bản dùng mô hình đã tinh chỉnh
# =====================================================================================
def fit_predict_smote_default(X_tr, y_tr, X_va, verbose=False):
    """Đúng cấu hình pilot 04: chuẩn hoá, SMOTE 1:1, LightGBM mặc định."""
    dense = DenseTransformer(scale=True).fit(X_tr)
    Z_res, y_res = SMOTE(random_state=SEED).fit_resample(dense.transform(X_tr), y_tr)
    if verbose:
        log(f"  sau SMOTE: {len(y_res):,} dòng, fraud = {y_res.mean():.2%}")
    m = lgb.LGBMClassifier(random_state=SEED, verbose=-1).fit(Z_res, y_res)
    del Z_res, y_res; gc.collect()
    return m.predict_proba(dense.transform(X_va))[:, 1]


def fit_predict_ctl_default(X_tr, y_tr, X_va, verbose=False):
    """Đối chứng cho smote_default: như trên nhưng không resample."""
    dense = DenseTransformer(scale=True).fit(X_tr)
    m = lgb.LGBMClassifier(random_state=SEED, verbose=-1).fit(dense.transform(X_tr), y_tr)
    return m.predict_proba(dense.transform(X_va))[:, 1]


def fit_predict_smote_tuned(X_tr, y_tr, X_va, verbose=False):
    """SMOTE + fit_tuned của pilot 07/08. Đối chứng là kaggle_263_magic (results_kaggle.csv).

    fit_tuned dừng sớm trên 20% cuối theo thời gian, nên SMOTE chỉ áp lên 80% đầu khi chọn số cây
    (20% cuối giữ nguyên, không có mẫu tổng hợp), rồi SMOTE lại trên toàn bộ train để train lần cuối.
    """
    dense = DenseTransformer(scale=True).fit(X_tr)
    Z_tr = dense.transform(X_tr)
    cut = int(len(Z_tr) * (1 - p08.INNER_FRAC))
    Z_in, y_in = SMOTE(random_state=SEED).fit_resample(Z_tr[:cut], y_tr[:cut])
    inner = lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_estimators=p08.MAX_TREES,
                               metric="average_precision", **p08.TUNED)
    inner.fit(Z_in, y_in, eval_X=Z_tr[cut:], eval_y=y_tr[cut:],
              callbacks=[lgb.early_stopping(p08.PATIENCE, verbose=False)])
    best_iter = inner.best_iteration_
    n_trees = int(round(best_iter / (1 - p08.INNER_FRAC)))
    if verbose:
        log(f"  dừng sớm: {best_iter} cây (PR-AUC tập trong = {inner.best_score_['valid_0']['average_precision']:.4f})"
            f" -> train lại {n_trees} cây")
    del inner, Z_in, y_in; gc.collect()
    Z_res, y_res = SMOTE(random_state=SEED).fit_resample(Z_tr, y_tr)
    del Z_tr; gc.collect()
    m = lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_estimators=n_trees, **p08.TUNED).fit(Z_res, y_res)
    del Z_res, y_res; gc.collect()
    fit_predict_smote_tuned.last_trees = (best_iter, n_trees)
    return m.predict_proba(dense.transform(X_va))[:, 1]


METHODS = [
    # (method, variant, hàm, ghi chú)
    ("one_class", "kaggle263_iforest", fit_predict_iforest,
     "IsolationForest mặc định (100 cây, max_samples=256) fit trên Z (chuẩn hoá) của mẫu y==0; điểm = -score_samples"),
    ("reconstruction", "kaggle263_ae_mlp", fit_predict_ae,
     f"AE MLP 263-128-32-128-263 ReLU, Adam lr=1e-3, batch {BATCH}, tối đa {MAX_EPOCHS} epoch/{MAX_SECONDS}s, thiết bị {DEVICE}; "
     f"train chỉ trên y==0; Z chuẩn hoá rồi cắt mỗi cột về quantile [{CLIP_Q}, {1 - CLIP_Q}] của mẫu bình thường; điểm = MSE tái tạo"),
    ("smote", "kaggle263_lgbm_default_no_resample", fit_predict_ctl_default,
     "Đối chứng cho kaggle263_smote_default: LightGBM mặc định trên Z (chuẩn hoá), không resample"),
    ("smote", "kaggle263_smote_default", fit_predict_smote_default,
     "SMOTE(k_neighbors=5, 1:1) trên Z (chuẩn hoá) chỉ của train, rồi LightGBM mặc định (như pilot 04)"),
    ("smote", "kaggle263_smote_tuned", fit_predict_smote_tuned,
     "SMOTE(k_neighbors=5, 1:1) trên Z (chuẩn hoá) + LightGBM TUNED của pilot 07; dừng sớm trên 20% cuối KHÔNG resample, "
     "rồi SMOTE toàn bộ train và train lại số cây / 0,8. Đối chứng: kaggle_263_magic trong results_kaggle.csv"),
]


def main():
    t0 = time.time()
    with timer() as t_feat:
        X, y, _, cols263 = p08.build_features()
    log(f"Dựng feature: {t_feat['seconds']} s; X {X.shape}")

    df_t = p08.load_data("train")[[p08.TIME_COL]]
    df_t["_pos"] = np.arange(len(df_t))
    tr_pos = time_split(df_t)[0]["_pos"].to_numpy()
    va_pos = time_split(df_t)[1]["_pos"].to_numpy()
    folds = time_folds(df_t)
    del df_t; gc.collect()

    if QUICK:   # mẫu nhỏ để bắt lỗi: 60k dòng đầu train, 20k dòng đầu valid
        tr_pos, va_pos = tr_pos[:60000], va_pos[:20000]
        folds = [(np.arange(0, 30000), np.arange(30000, 45000))]
    y_train, y_valid = y[tr_pos], y[va_pos]
    X_tr, X_va = X.iloc[tr_pos], X.iloc[va_pos]

    if not QUICK and _ev.RESULTS_FILE.exists():
        _ev.RESULTS_FILE.unlink()

    # --- Pha 1: validation cho mọi hướng (ghi ngay) ---
    for method, variant, fn, note in METHODS:
        log(f"=== {variant}")
        with timer() as t_fit:
            y_score = fn(X_tr, y_train, X_va, verbose=True)
        metrics = evaluate(y_valid, y_score)
        extra = ""
        if fn is fit_predict_smote_tuned:
            extra = f"; dừng sớm -> {fit_predict_smote_tuned.last_trees[0]} cây, train lại {fit_predict_smote_tuned.last_trees[1]} cây"
        log(f"  validation: PR-AUC = {metrics['pr_auc']:.4f}, ROC-AUC = {metrics['roc_auc']:.4f}, "
            f"recall@P0.5 = {metrics['recall_at_p0.5']:.4f} (fit + dự đoán {t_fit['seconds']} s) | đã chạy {(time.time() - t0) / 60:.1f} phút")
        if not QUICK:
            # train_seconds ở đây gồm cả chuẩn hoá/resample và dự đoán valid (hàm fit_predict gộp chung)
            log_result(method, variant, metrics, train_seconds=t_fit["seconds"], author=p08.AUTHOR,
                       notes=f"263 cột. {LEAK}. {note}{extra}. train_seconds gồm cả tiền xử lý và dự đoán validation")
        del y_score; gc.collect()
    del X_tr, X_va; gc.collect()

    # --- Pha 2: CV 3 fold ---
    for method, variant, fn, note in METHODS:
        log(f"=== CV {variant}")
        try:
            cv = evaluate_time_cv(fn, X, y, folds)
        except Exception as e:
            log("  CV lỗi:", repr(e))
            continue
        log(f"  CV PR-AUC = {cv['cv_pr_auc_mean']:.4f} | đã chạy {(time.time() - t0) / 60:.1f} phút")
        if QUICK:
            continue
        res = pd.read_csv(_ev.RESULTS_FILE)
        i = res.index[res["variant"] == variant][-1]
        for k, val in cv.items():
            if k not in res.columns:
                res[k] = pd.Series(dtype=object)
            res.loc[i, k] = str(val) if isinstance(val, list) else val
        tail = ["train_seconds", "predict_seconds", "author", "notes"]
        res[[c for c in res.columns if c not in tail] + tail].to_csv(_ev.RESULTS_FILE, index=False)
    log(f"Xong sau {(time.time() - t0) / 60:.1f} phút. Kết quả: {_ev.RESULTS_FILE}")


if __name__ == "__main__":
    main()
