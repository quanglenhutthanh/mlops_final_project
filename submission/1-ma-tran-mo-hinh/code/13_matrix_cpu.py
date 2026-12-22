"""Pilot 13 (luồng CPU): LR, Random Forest, LightGBM trên ba bộ feature, cùng cách chia và cùng tập test.

Bảng "3 bộ feature × 5 mô hình"; MLP và GRU do `13_matrix_dl.py` (luồng GPU) chạy và ghi file riêng.

- Bộ feature (đều ở `cache/`, cùng thứ tự dòng, cùng cột `split`):
  `kaggle263` (`kaggle263_causal.parquet`, ô thiếu = -1), `raw431` và `combo4_330` (dựng bởi
  `13a_build_matrix_cache.py`, ô thiếu = NaN).
- Chia theo TransactionDT: 70% train / 10% val / 20% test. Mọi bước cần fit chỉ fit trên train.
- Chấm từng giao dịch; không SMOTE, không trọng số lớp.
- Metric (val và test): AUC-PR (chính), AUC-ROC, precision / recall / F1 tại ngưỡng tối đa F1 chọn trên val
  rồi áp nguyên cho test, recall tại FPR 1%. Code metric chép từ `10_ml_vs_dl_tabular.py`.
- Mô hình:
  * LightGBM: cấu hình TUNED của pilot 07/10, tối đa 5000 cây, dừng sớm 100 vòng theo AUC-PR val.
    Đưa nguyên giá trị vào (kaggle263 giữ -1 như pilot 10; hai bộ kia giữ NaN).
  * LR: biểu diễn như pilot 10 (cắt quantile, log1p cột lệch, impute median, cờ thiếu, standardize; one-hot
    cột phân loại ít giá trị, cột nhiều giá trị -> số lần xuất hiện ở train), lbfgs, C = 1, tối đa 2000 vòng.
  * Random Forest: cấu hình cố định, KHÔNG tinh chỉnh: 300 cây, min_samples_leaf 5, max_features "sqrt",
    không class_weight. Ô thiếu (NaN; -1 với kaggle263) impute median fit trên train, không cờ thiếu.

Biến môi trường:
  P13_SEED (mặc định 42), P13_QUICK=1 (1/10 dữ liệu, ít cây, ghi file *_quick),
  P13_SETS (mặc định kaggle263,raw431,combo4_330), P13_MODELS (mặc định lgbm,lr,rf).
Chạy từ pilot/:  caffeinate -i ../.venv/bin/python -u 13_matrix_cpu.py
"""
import gc
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

PILOT_DIR = Path.cwd()
assert PILOT_DIR.name == "pilot", "Chạy với cwd = pilot/"
CACHE = PILOT_DIR / "cache"
RES_DIR = PILOT_DIR / "results"

SEED = int(os.environ.get("P13_SEED", "42"))
QUICK = os.environ.get("P13_QUICK") == "1"
SETS = os.environ.get("P13_SETS", "kaggle263,raw431,combo4_330").split(",")
MODELS = os.environ.get("P13_MODELS", "lgbm,lr,rf").split(",")
SUF = "_quick" if QUICK else ""
RESULTS_CSV = RES_DIR / f"results_13_cpu{SUF}.csv"
PREDS = RES_DIR / f"preds_13_cpu{SUF}.parquet"
LOG = RES_DIR / f"13_matrix_cpu{SUF}.log"
FILES = {"kaggle263": "kaggle263_causal", "raw431": "raw431", "combo4_330": "combo4_330"}
PILOT10_LGBM_TEST_PR = 0.5752          # lgbm_none seed 42, results/10_ml_vs_dl_tabular.log
PILOT10_LR_TEST_PR = 0.4393            # lr_none
T0 = time.time()


def log(*a):
    msg = " ".join(str(x) for x in (f"[{time.time() - T0:6.0f}s]", *a))
    print(msg, flush=True)
    with LOG.open("a") as f:
        f.write(msg + "\n")


log("=" * 20, "seed", SEED, "| quick", QUICK, "| sets", SETS, "| models", MODELS)

# --------------------------------------------------------------------------- metric (như pilot 10)


def val_threshold(yv, sv):
    p, r, t = precision_recall_curve(yv, sv)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def metrics(yt, s, thr):
    pred = s >= thr
    tp, fp = int((pred & (yt == 1)).sum()), int((pred & (yt == 0)).sum())
    P = tp / max(tp + fp, 1)
    R = tp / int(yt.sum())
    F1 = 2 * P * R / (P + R) if P + R > 0 else 0.0
    fpr, tpr, _ = roc_curve(yt, s)
    m = {"pr_auc": average_precision_score(yt, s), "roc_auc": roc_auc_score(yt, s),
         "precision": P, "recall": R, "f1": F1, "recall_at_fpr1": float(tpr[fpr <= 0.01].max())}
    fpr_thr = fp / int((yt == 0).sum())
    assert m["roc_auc"] >= R * (1 - fpr_thr) - 1e-9, m
    return m, fpr_thr


KEY = ["feature_set", "model", "seed"]


def record(fs, model, n_feat, s_val, s_test, train_s, pred_s, info, y, ids):
    thr = val_threshold(y["val"], s_val)
    (mv, fv), (mt, ft) = metrics(y["val"], s_val, thr), metrics(y["test"], s_test, thr)
    notes = f"{info}; ngưỡng {thr:.4g} (FPR val {fv:.4f}, test {ft:.4f})" + ("; QUICK 1/10" if QUICK else "")
    row = {"feature_set": fs, "model": model, "seed": SEED, "n_features": n_feat,
           **{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in mt.items()},
           "train_seconds": round(train_s, 1), "predict_seconds": round(pred_s, 2), "notes": notes}
    log(f"== {fs} / {model} / seed {SEED}: val PR {mv['pr_auc']:.4f} | test PR {mt['pr_auc']:.4f} "
        f"ROC {mt['roc_auc']:.4f} F1 {mt['f1']:.4f} R@FPR1% {mt['recall_at_fpr1']:.4f} | "
        f"train {train_s:.0f}s, dự đoán test {pred_s:.1f}s | {notes}")
    # ghi đè dòng cùng khoá (feature_set, model, seed)
    new = pd.DataFrame([row])
    if RESULTS_CSV.exists():
        old = pd.read_csv(RESULTS_CSV)
        old = old[~((old.feature_set == fs) & (old.model == model) & (old.seed == SEED))]
        new = pd.concat([old, new], ignore_index=True) if len(old) else new
    new.to_csv(RESULTS_CSV, index=False)
    col = f"{fs}_{model}_s{SEED}"
    if PREDS.exists():
        P = pd.read_parquet(PREDS)
        assert (P["TransactionID"].to_numpy() == ids["TransactionID"].to_numpy()).all()
    else:
        P = ids.copy()
    P[col] = np.concatenate([s_val, s_test]).astype(np.float32)
    P.to_parquet(PREDS, index=False)
    return mt


# --------------------------------------------------------------------------- biểu diễn cho LR (như pilot 10)
# Cột phân loại của kaggle263 (giống hệt pilot 10)
K263_CAT = ["ProductCD", "card1", "card2", "card3", "card5", "card6", "addr1", "addr2", "P_emaildomain",
            "R_emaildomain", "M1", "M2", "M3", "M4", "M6", "M7", "M8", "M9", "id_12", "id_13", "id_15", "id_16",
            "id_17", "id_18", "id_19", "id_20", "id_28", "id_29", "id_31", "id_35", "id_36", "id_37", "id_38",
            "DeviceType", "DeviceInfo", "card1_addr1", "card1_addr1_P_emaildomain"]
LOW_CARD_MAX = 30
SKEW_LOG = 3.0


class NumBlock:
    """Cột số (ô thiếu = NaN): cắt quantile 0,1–99,9%; log1p cột lệch; impute median; standardize;
    cờ missing gộp theo mẫu thiếu trên train. Như pilot 10, nhưng làm từng cột trên float32 để đỡ RAM."""

    def fit(self, D: pd.DataFrame):
        self.cols = list(D.columns)
        A = D.to_numpy(dtype=np.float32, copy=True)
        k = A.shape[1]
        self.lo, self.hi = np.zeros(k), np.zeros(k)
        for j in range(k):
            c = A[:, j]
            ok = c[~np.isnan(c)]
            if len(ok):
                self.lo[j], self.hi[j] = np.quantile(ok.astype(np.float64), [0.001, 0.999])
            else:
                self.lo[j], self.hi[j] = np.nan, np.nan
        np.clip(A, self.lo.astype(np.float32), self.hi.astype(np.float32), out=A)
        sk = pd.DataFrame(A[:: max(1, len(A) // 100_000)]).skew().to_numpy()
        self.log = (self.lo >= 0) & ((np.nan_to_num(sk) > SKEW_LOG) | np.array(
            [c.startswith("TransactionAmt") or c.endswith("_count") for c in self.cols]))
        self.med, self.mu, self.sd = np.zeros(k), np.zeros(k), np.ones(k)
        miss = np.isnan(A)
        for j in range(k):
            c = A[:, j]
            if self.log[j]:
                np.log1p(c, out=c)
            m = np.nanmedian(c) if (~miss[:, j]).any() else 0.0
            self.med[j] = 0.0 if np.isnan(m) else m
            c[miss[:, j]] = self.med[j]
            self.mu[j] = c.mean(dtype=np.float64)
            s = c.std(dtype=np.float64)
            self.sd[j] = s if s > 0 else 1.0
        self.flag_idx, seen = [], set()
        for j in np.flatnonzero(miss.any(0)):
            key = hash(np.packbits(miss[:, j]).tobytes())
            if key not in seen:
                seen.add(key)
                self.flag_idx.append(j)
        return self

    def transform(self, D: pd.DataFrame) -> np.ndarray:
        A = D[self.cols].to_numpy(dtype=np.float32, copy=True)
        miss = np.isnan(A)
        np.clip(A, self.lo.astype(np.float32), self.hi.astype(np.float32), out=A)
        for j in range(A.shape[1]):
            c = A[:, j]
            if self.log[j]:
                np.log1p(c, out=c)
            c[miss[:, j]] = self.med[j]
            c -= self.mu[j]
            c /= self.sd[j]
        return np.hstack([A, miss[:, self.flag_idx]]).astype(np.float32)


class LRPrep:
    """One-hot cột phân loại ít giá trị (≤ 30 ở train, kể cả 'thiếu'), số lần xuất hiện ở train cho cột
    nhiều giá trị (chưa thấy -> 0, thiếu -> NaN -> impute + cờ), NumBlock cho phần số."""

    def __init__(self, cat_cols, num_cols):
        self.cat_cols, self.num_cols = cat_cols, num_cols

    @staticmethod
    def _cat(X, c):          # cột phân loại: thiếu -> -1 (mọi mã/giá trị hợp lệ đều >= 0, đã assert)
        return X[c].fillna(-1)

    def fit(self, X: pd.DataFrame):
        for c in self.cat_cols:
            assert (X[c].dropna() >= 0).all(), c
        self.low = [c for c in self.cat_cols if self._cat(X, c).nunique() <= LOW_CARD_MAX]
        self.high = [c for c in self.cat_cols if c not in self.low]
        self.onehot = {c: np.sort(self._cat(X, c).unique()) for c in self.low}
        self.counts = {c: X[c].dropna().value_counts() for c in self.high}
        self.num = NumBlock().fit(self._dense(X))
        return self

    def _dense(self, X):
        d = X[self.num_cols].copy()
        for c in self.high:
            cnt = X[c].map(self.counts[c]).fillna(0).astype("float32")
            d[f"{c}_count"] = cnt.where(X[c].notna(), np.nan)
        return d

    def transform(self, X):
        oh = [(self._cat(X, c).to_numpy()[:, None] == v[None, :]) for c, v in self.onehot.items()]
        return np.hstack([self.num.transform(self._dense(X))] + oh).astype(np.float32)


# --------------------------------------------------------------------------- dữ liệu


def load_set(fs):
    stem = FILES[fs]
    meta = json.loads((CACHE / f"{stem}.meta.json").read_text())
    feats = meta["features"]
    df = pd.read_parquet(CACHE / f"{stem}.parquet")
    assert len(df) == meta["rows"]
    if QUICK:   # giữ thứ tự thời gian, lấy 1/10 mỗi split
        df = pd.concat([g.iloc[::10] for _, g in df.groupby("split", observed=True, sort=False)])
    parts = {s: df.loc[df["split"] == s, feats].reset_index(drop=True) for s in ("train", "val", "test")}
    y = {s: df.loc[df["split"] == s, "isFraud"].to_numpy().astype(np.int64) for s in parts}
    ids = pd.concat([df.loc[df["split"] == s, ["TransactionID", "isFraud"]].assign(split=s)
                     for s in ("val", "test")], ignore_index=True)
    dt = {s: df.loc[df["split"] == s, "TransactionDT"] for s in parts}
    assert dt["train"].max() <= dt["val"].min() and dt["val"].max() <= dt["test"].min()
    if fs == "kaggle263":
        cat = K263_CAT
        assert len(feats) == 263
    else:
        cat = meta["cat_cols"] + meta["numeric_code_cols"]
    del df
    gc.collect()
    return feats, parts, y, ids, cat, meta


def to_nan(parts, fs):
    """Bản có ô thiếu = NaN (kaggle263: -1 -> NaN, như pilot 10 coi -1 là thiếu)."""
    if fs != "kaggle263":
        return parts
    return {s: p.mask(p == -1) for s, p in parts.items()}


# --------------------------------------------------------------------------- vòng chính
TUNED = dict(learning_rate=0.03, num_leaves=255, min_child_samples=100,
             colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=1.0)

for fs in SETS:
    t = time.time()
    feats, parts, y, ids, cat, meta = load_set(fs)
    log(f"--- {fs}: {len(feats)} cột | train {len(y['train']):,} (fraud {y['train'].mean():.4f}) | "
        f"val {len(y['val']):,} | test {len(y['test']):,} | đọc {time.time() - t:.0f}s")

    if "lgbm" in MODELS:
        t = time.time()
        m = lgb.LGBMClassifier(n_estimators=200 if QUICK else 5000, random_state=SEED, verbose=-1,
                               metric="average_precision", **TUNED)
        m.fit(parts["train"], y["train"], eval_X=parts["val"], eval_y=y["val"],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        train_s = time.time() - t
        s_val = m.predict_proba(parts["val"])[:, 1]
        t = time.time()
        s_test = m.predict_proba(parts["test"])[:, 1]
        pred_s = time.time() - t
        mt = record(fs, "lgbm", len(feats), s_val, s_test, train_s, pred_s,
                    f"TUNED, {m.best_iteration_} cây (dừng sớm 100 vòng theo AUC-PR val, tối đa "
                    f"{200 if QUICK else 5000})", y, ids)
        del m
        gc.collect()
        if fs == "kaggle263" and not QUICK:
            d = mt["pr_auc"] - PILOT10_LGBM_TEST_PR
            log(f"đối chiếu pilot 10: LightGBM test PR {mt['pr_auc']:.4f} vs {PILOT10_LGBM_TEST_PR} (lệch {d:+.4f})")
            assert abs(d) <= 0.01, "LightGBM kaggle263 lệch pilot 10 quá 0,01: dừng để tìm nguyên nhân"

    if "lr" in MODELS or "rf" in MODELS:
        pn = to_nan(parts, fs)

    if "lr" in MODELS:
        t = time.time()
        num_cols = [c for c in feats if c not in cat]
        lrp = LRPrep(cat, num_cols).fit(pn["train"])
        Xl = {s: lrp.transform(pn[s]) for s in pn}
        prep_s = time.time() - t
        n_oh = sum(len(v) for v in lrp.onehot.values())
        shape = (f"input {Xl['train'].shape[1]} cột (số {len(num_cols)}, đếm {len(lrp.high)}, "
                 f"cờ {len(lrp.num.flag_idx)}, one-hot {n_oh} từ {len(lrp.low)} cột)")
        log(f"LR {shape} sau {prep_s:.0f}s")
        t = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = LogisticRegression(C=1.0, max_iter=2000)
            m.fit(Xl["train"], y["train"])
        train_s = time.time() - t
        s_val = m.predict_proba(Xl["val"])[:, 1]
        t = time.time()
        s_test = m.predict_proba(Xl["test"])[:, 1]
        pred_s = time.time() - t
        conv = "chưa hội tụ" if any("converge" in str(x.message) for x in w) else "hội tụ"
        mt = record(fs, "lr", len(feats), s_val, s_test, train_s, pred_s,
                    f"lbfgs C=1, {int(m.n_iter_[0])} vòng ({conv}); {shape}; tiền xử lý {prep_s:.0f}s", y, ids)
        if fs == "kaggle263" and not QUICK:
            log(f"đối chiếu pilot 10: LR test PR {mt['pr_auc']:.4f} vs {PILOT10_LR_TEST_PR} "
                f"(lệch {mt['pr_auc'] - PILOT10_LR_TEST_PR:+.4f})")
        del Xl, lrp, m
        gc.collect()

    if "rf" in MODELS:
        t = time.time()
        Xr = {s: pn[s].to_numpy(dtype=np.float32, copy=True) for s in pn}
        med = np.array([np.nanmedian(Xr["train"][:, j]) if (~np.isnan(Xr["train"][:, j])).any() else 0.0
                        for j in range(Xr["train"].shape[1])], dtype=np.float32)
        for s in Xr:
            r, c = np.nonzero(np.isnan(Xr[s]))
            Xr[s][r, c] = med[c]
            del r, c
        prep_s = time.time() - t
        n_trees = 50 if QUICK else 300
        t = time.time()
        m = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=5, max_features="sqrt",
                                   n_jobs=-1, random_state=SEED)
        m.fit(Xr["train"], y["train"])
        train_s = time.time() - t
        nodes = sum(e.tree_.node_count for e in m.estimators_)
        s_val = m.predict_proba(Xr["val"])[:, 1]
        t = time.time()
        s_test = m.predict_proba(Xr["test"])[:, 1]
        pred_s = time.time() - t
        record(fs, "rf", len(feats), s_val, s_test, train_s, pred_s,
               f"cấu hình cố định KHÔNG tinh chỉnh: {n_trees} cây, min_samples_leaf 5, max_features sqrt, "
               f"không class_weight; impute median (fit train){', -1 coi là thiếu' if fs == 'kaggle263' else ''}, "
               f"không cờ thiếu; {nodes / len(m.estimators_):.0f} nút/cây; tiền xử lý {prep_s:.0f}s", y, ids)
        del Xr, m
        gc.collect()

    del parts
    if "lr" in MODELS or "rf" in MODELS:
        del pn
    gc.collect()

log("xong")
