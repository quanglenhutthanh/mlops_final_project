# %% [markdown]
# # Pilot 10: LR, LightGBM và MLP có embedding trên feature causal của notebook Kaggle
#
# Bảng A của `refs/03-assignment-ml-vs-dl-ieeecis.pdf`, trừ GRU (notebook 11, GPU Kaggle):
# 3 mô hình × {none, class weight}, cùng 263 cột "XGB Fraud with Magic" (Chris Deotte) tính **causal**.
#
# - Dữ liệu: `cache/kaggle263_causal.parquet` do `10a_build_causal.py` dựng. Bảng mã fit trên 70% đầu,
#   feature nhóm tính causal (mỗi giao dịch chỉ thấy các giao dịch đã đến). Ô thiếu / giá trị chưa thấy = `-1`.
# - Chia theo `TransactionDT`: 70% train / 10% val / 20% test. Mọi thứ cần fit chỉ fit trên train.
# - Metric chính: AUC-PR (`average_precision_score`). Ngưỡng = ngưỡng tối đa F1 trên val, áp nguyên cho test.
# - File này là nguồn của `10_ml_vs_dl_tabular.ipynb` (mỗi `# %%` là một ô).
#
# Chạy từ `pilot/`: `P10_SEEDS=42 ../.venv/bin/python -u 10_ml_vs_dl_tabular.py`
# (`P10_QUICK=1` để thử nhanh trên mẫu nhỏ, không ghi kết quả).

# %%
import gc
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# torch PHẢI nạp trước lightgbm: ngược lại hai bản OpenMP xung đột, tiến trình segfault (xem 09_report.md)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import lightgbm as lgb  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

PILOT_DIR = Path.cwd()
assert PILOT_DIR.name == "pilot", "Chạy với cwd = pilot/"
DATA = PILOT_DIR / "cache" / "kaggle263_causal.parquet"
RES_DIR = PILOT_DIR / "results"
RESULTS_CSV = RES_DIR / "results_10.csv"
PREDS = RES_DIR / "preds_10.parquet"

QUICK = os.environ.get("P10_QUICK") == "1"
SEEDS = [int(s) for s in os.environ.get("P10_SEEDS", "42").split(",")]
MODELS = os.environ.get("P10_MODELS", "lr,lgbm,mlp").split(",")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
T0 = time.time()


LOG = RES_DIR / ("10_ml_vs_dl_tabular_quick.log" if QUICK else "10_ml_vs_dl_tabular.log")
LOG.write_text("")


def log(*a):
    msg = " ".join(str(x) for x in (f"[{time.time() - T0:6.0f}s]", *a))
    print(msg, flush=True)
    with LOG.open("a") as f:   # để theo dõi khi chạy notebook bằng nbclient
        f.write(msg + "\n")


log("device:", DEVICE, "| seeds:", SEEDS, "| models:", MODELS, "| quick:", QUICK)

# %% [markdown]
# ## 1. Đọc parquet và tách split

# %%
df = pd.read_parquet(DATA)
EXTRA = ["TransactionID", "TransactionDT", "isFraud", "uid", "split"]
FEATS = [c for c in df.columns if c not in EXTRA]
assert len(FEATS) == 263
if QUICK:   # giữ thứ tự thời gian, lấy 1/10 mỗi split
    df = pd.concat([g.iloc[::10] for _, g in df.groupby("split", observed=True, sort=False)])
parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
y = {s: parts[s]["isFraud"].to_numpy().astype(np.int64) for s in parts}
for s in parts:
    p = parts[s]
    log(f"{s:5s} {len(p):7,} dòng | fraud {y[s].mean():.4f} | DT {p.TransactionDT.min():.0f}–{p.TransactionDT.max():.0f}")
assert parts["train"].TransactionDT.max() <= parts["val"].TransactionDT.min()
assert parts["val"].TransactionDT.max() <= parts["test"].TransactionDT.min()
del df
gc.collect()
N_POS, N_NEG = int(y["train"].sum()), int((y["train"] == 0).sum())
POS_WEIGHT = N_NEG / N_POS          # dùng cho LightGBM scale_pos_weight và MLP pos_weight
log(f"trọng số lớp (hợp lệ / fraud của train) = {POS_WEIGHT:.2f}")

# %% [markdown]
# ## 2. Lớp biểu diễn cho từng mô hình
#
# Cùng 263 cột, khác cách đưa vào:
#
# | | Categorical | Ô thiếu (`-1`) | Số liên tục |
# |---|---|---|---|
# | LightGBM | mã số nguyên như notebook | giữ `-1` | giữ nguyên |
# | LR | one-hot (≤ 30 giá trị ở train), đếm tần suất trên train (cột nhiều giá trị) | impute median + cờ missing | cắt quantile 0,1–99,9%, log1p cột lệch (gồm số tiền), standardize |
# | MLP | embedding (giá trị xuất hiện ≥ 5 lần ở train; còn lại chung một mã "hiếm/chưa thấy") | như LR; cột categorical: `-1` là một giá trị riêng | như LR |
#
# Cột categorical lấy theo nghĩa của cột gốc (cột chuỗi đã mã hoá, và cột số mang nghĩa mã: card1–5, addr1–2,
# id_13/17/18/19/20, hai cột ghép). Cờ missing gộp các cột có cùng mẫu thiếu trên train (vd nhóm V).

# %%
CAT_COLS = ["ProductCD", "card1", "card2", "card3", "card5", "card6", "addr1", "addr2", "P_emaildomain",
            "R_emaildomain", "M1", "M2", "M3", "M4", "M6", "M7", "M8", "M9", "id_12", "id_13", "id_15", "id_16",
            "id_17", "id_18", "id_19", "id_20", "id_28", "id_29", "id_31", "id_35", "id_36", "id_37", "id_38",
            "DeviceType", "DeviceInfo", "card1_addr1", "card1_addr1_P_emaildomain"]
NUM_COLS = [c for c in FEATS if c not in CAT_COLS]
LOW_CARD_MAX = 30
MIN_EMB_COUNT = 5
SKEW_LOG = 3.0
tr = parts["train"]
LOW_CATS = [c for c in CAT_COLS if tr[c].nunique() <= LOW_CARD_MAX]
HIGH_CATS = [c for c in CAT_COLS if c not in LOW_CATS]
log(f"{len(NUM_COLS)} cột số, {len(LOW_CATS)} categorical ít giá trị, {len(HIGH_CATS)} categorical nhiều giá trị")


class NumBlock:
    """Cột số: -1 -> thiếu; cắt quantile; log1p cột lệch; impute median; standardize; cờ missing gộp theo mẫu."""

    def fit(self, X: pd.DataFrame):
        A = X.to_numpy(dtype=np.float64, copy=True)
        A[A == -1] = np.nan
        self.cols = list(X.columns)
        self.lo = np.nanquantile(A, 0.001, axis=0)
        self.hi = np.nanquantile(A, 0.999, axis=0)
        A = np.clip(A, self.lo, self.hi)
        sk = pd.DataFrame(A[:: max(1, len(A) // 100_000)]).skew().to_numpy()
        self.log = (self.lo >= 0) & ((np.nan_to_num(sk) > SKEW_LOG) | np.array(
            [c.startswith("TransactionAmt") or c.endswith("_count") for c in self.cols]))
        A[:, self.log] = np.log1p(A[:, self.log])
        self.med = np.nan_to_num(np.nanmedian(A, axis=0))
        A = np.where(np.isnan(A), self.med, A)
        self.mu, sd = A.mean(0), A.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        # Cờ missing: một cờ cho mỗi mẫu thiếu khác nhau trên train
        miss = X.to_numpy() == -1
        self.flag_idx, seen = [], {}
        for j in np.flatnonzero(miss.any(0)):
            key = hash(np.packbits(miss[:, j]).tobytes())
            if key not in seen:
                seen[key] = j
                self.flag_idx.append(j)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        A = X[self.cols].to_numpy(dtype=np.float64, copy=True)
        miss = A == -1
        A[miss] = np.nan
        A = np.clip(A, self.lo, self.hi)
        A[:, self.log] = np.log1p(A[:, self.log])
        A = np.where(np.isnan(A), self.med, A)
        A = (A - self.mu) / self.sd
        return np.hstack([A, miss[:, self.flag_idx]]).astype(np.float32)

    @property
    def n_out(self):
        return len(self.cols) + len(self.flag_idx)


class LRPrep:
    """Biểu diễn cho LR: one-hot cột ít giá trị, số lần xuất hiện ở train cho cột nhiều giá trị, NumBlock."""

    def fit(self, X: pd.DataFrame):
        self.onehot = {c: np.sort(X[c].unique()) for c in LOW_CATS}   # gồm cả -1 (= thiếu) nếu có
        self.counts = {c: X.loc[X[c] != -1, c].value_counts() for c in HIGH_CATS}
        self.num = NumBlock().fit(self._dense(X))
        return self

    def _dense(self, X):
        d = X[NUM_COLS].copy()
        for c in HIGH_CATS:   # chưa thấy ở train -> 0; thiếu -> -1 (NumBlock impute + cờ)
            cnt = X[c].map(self.counts[c]).fillna(0).astype("float32")
            d[f"{c}_count"] = cnt.where(X[c] != -1, -1)
        return d

    def transform(self, X):
        oh = [(X[c].to_numpy()[:, None] == v[None, :]) for c, v in self.onehot.items()]
        return np.hstack([self.num.transform(self._dense(X))] + oh).astype(np.float32)


class MLPPrep:
    """Biểu diễn cho MLP: NumBlock cho cột số, chỉ số embedding cho mọi cột categorical."""

    def fit(self, X: pd.DataFrame):
        self.num = NumBlock().fit(X[NUM_COLS])
        self.vocab = {}
        for c in CAT_COLS:
            vc = X[c].value_counts()
            keep = vc.index[vc >= MIN_EMB_COUNT]
            self.vocab[c] = pd.Series(np.arange(1, len(keep) + 1), index=keep)   # 0 = hiếm / chưa thấy
        self.cards = [len(self.vocab[c]) + 1 for c in CAT_COLS]
        return self

    def transform(self, X):
        cat = np.stack([X[c].map(self.vocab[c]).fillna(0).to_numpy(np.int64) for c in CAT_COLS], axis=1)
        return self.num.transform(X[NUM_COLS]), cat


# %% [markdown]
# ## 3. Metric và ghi kết quả
#
# - `pr_auc` = `average_precision_score`; `roc_auc`.
# - Ngưỡng: tối đa F1 trên **val** (`precision_recall_curve`), áp nguyên cho test; báo P / R / F1 tại ngưỡng đó
#   (dự đoán fraud khi điểm ≥ ngưỡng).
# - `recall_at_fpr1`: TPR lớn nhất với FPR ≤ 1%, tính trên đường ROC của chính tập đó.
# - Kiểm tra: F1 = 2PR/(P+R); AUC-ROC ≥ TPR·(1 − FPR) tại ngưỡng báo cáo.

# %%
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
         "precision": P, "recall": R, "f1": F1, "fpr_at_thr": fp / int((yt == 0).sum()),
         "recall_at_fpr1": float(tpr[fpr <= 0.01].max())}
    assert abs(m["f1"] - (2 * P * R / (P + R) if P + R else 0)) < 1e-12
    assert m["roc_auc"] >= R * (1 - m["fpr_at_thr"]) - 1e-9, m
    return m


ROWS, PRED_COLS = [], {}


def record(model, imb, seed, s_val, s_test, prep_s, train_s, pred_s, n_in, info):
    thr = val_threshold(y["val"], s_val)
    mv, mt = metrics(y["val"], s_val, thr), metrics(y["test"], s_test, thr)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "model": model, "imbalance": imb,
           "config": f"{model}_{imb}", "seed": seed, "threshold": thr,
           **{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in mt.items()},
           "prep_seconds": round(prep_s, 1), "train_seconds": round(train_s, 1),
           "predict_seconds_test": round(pred_s, 2), "n_inputs": n_in, "info": info}
    ROWS.append(row)
    PRED_COLS[f"{model}_{imb}_s{seed}"] = np.concatenate([s_val, s_test]).astype(np.float32)
    log(f"== {model}_{imb} seed {seed}: val PR {mv['pr_auc']:.4f} | test PR {mt['pr_auc']:.4f} "
        f"ROC {mt['roc_auc']:.4f} F1 {mt['f1']:.4f} R@FPR1% {mt['recall_at_fpr1']:.4f} | "
        f"train {train_s:.0f}s | {info}")
    if not QUICK:
        pd.DataFrame(ROWS).to_csv(RESULTS_CSV, index=False)
        meta = pd.concat([parts[s][["TransactionID", "TransactionDT", "isFraud", "uid"]].assign(split=s)
                          for s in ("val", "test")], ignore_index=True)
        pd.concat([meta, pd.DataFrame(PRED_COLS)], axis=1).to_parquet(PREDS, index=False)


# %% [markdown]
# ## 4. Logistic Regression
#
# `lbfgs`, C = 1, tối đa 2000 vòng; none và `class_weight='balanced'`. LR tất định nên chỉ chạy một lần
# (không phụ thuộc seed).

# %%
if "lr" in MODELS:
    t = time.time()
    lrp = LRPrep().fit(parts["train"])
    Xl = {s: lrp.transform(parts[s]) for s in parts}
    prep_lr = time.time() - t
    log(f"LR input {Xl['train'].shape[1]} cột (số {len(NUM_COLS) + len(HIGH_CATS)}, "
        f"cờ {len(lrp.num.flag_idx)}, one-hot {sum(len(v) for v in lrp.onehot.values())}) sau {prep_lr:.0f}s")
    for imb in ("none", "weight"):
        t = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced" if imb == "weight" else None)
            m.fit(Xl["train"], y["train"])
        train_s = time.time() - t
        s_val = m.predict_proba(Xl["val"])[:, 1]
        t = time.time()
        s_test = m.predict_proba(Xl["test"])[:, 1]
        conv = "chưa hội tụ" if any("converge" in str(x.message) for x in w) else "hội tụ"
        record("lr", imb, 0, s_val, s_test, prep_lr, train_s, time.time() - t, Xl["train"].shape[1],
               f"lbfgs {int(m.n_iter_[0])} vòng ({conv})")
    del Xl, lrp
    gc.collect()

# %% [markdown]
# ## 5. LightGBM
#
# Cấu hình `TUNED` của pilot 07, tối đa 5000 cây, dừng sớm theo AUC-PR trên val (100 vòng). Không train lại
# trên train + val. Class weight: `scale_pos_weight` = hợp lệ / fraud của train.

# %%
TUNED = dict(learning_rate=0.03, num_leaves=255, min_child_samples=100,
             colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=1.0)
if "lgbm" in MODELS:
    Xg = {s: parts[s][FEATS] for s in parts}
    for seed in SEEDS:
        for imb in ("none", "weight"):
            extra = {"scale_pos_weight": POS_WEIGHT} if imb == "weight" else {}
            t = time.time()
            m = lgb.LGBMClassifier(n_estimators=200 if QUICK else 5000, random_state=seed, verbose=-1,
                                   metric="average_precision", **TUNED, **extra)
            m.fit(Xg["train"], y["train"], eval_X=Xg["val"], eval_y=y["val"],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            train_s = time.time() - t
            s_val = m.predict_proba(Xg["val"])[:, 1]
            t = time.time()
            s_test = m.predict_proba(Xg["test"])[:, 1]
            record("lgbm", imb, seed, s_val, s_test, 0.0, train_s, time.time() - t, len(FEATS),
                   f"{m.best_iteration_} cây (dừng sớm)")
            del m
            gc.collect()
    del Xg

# %% [markdown]
# ## 6. MLP có embedding
#
# Embedding cho 37 cột categorical (kích thước min(16, round(1,6·K^0,56))), nối với khối số →
# 512 → 256 → 1 (BatchNorm, ReLU, dropout 0,3). AdamW lr 1e-3, weight decay 1e-5, batch 2048, tối đa 40 epoch,
# giảm lr ×0,5 khi AUC-PR val không tăng 2 epoch, dừng sớm sau 5 epoch không tăng, giữ trọng số epoch tốt nhất.
# Class weight: `pos_weight` của `BCEWithLogitsLoss` = hợp lệ / fraud của train. Chạy trên MPS.

# %%
class TabMLP(nn.Module):
    def __init__(self, n_num, cards, hidden=(512, 256), drop=0.3):
        super().__init__()
        dims = [min(16, max(2, round(1.6 * k ** 0.56))) for k in cards]
        self.embs = nn.ModuleList([nn.Embedding(k, d) for k, d in zip(cards, dims)])
        for e in self.embs:
            nn.init.normal_(e.weight, std=0.05)
        layers, d_in = [], n_num + sum(dims)
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
            d_in = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d_in, 1))

    def forward(self, xn, xc):
        e = [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        return self.mlp(torch.cat([xn, *e], dim=1)).squeeze(1)


@torch.no_grad()
def mlp_predict(model, xn, xc, bs=16384):
    model.eval()
    out = [torch.sigmoid(model(xn[i:i + bs], xc[i:i + bs])).float().cpu() for i in range(0, len(xn), bs)]
    if DEVICE.type == "mps":
        torch.mps.synchronize()
    return torch.cat(out).numpy().astype(np.float64)


MAX_EPOCHS, PATIENCE, BS = (3 if QUICK else 40), 5, 2048
if "mlp" in MODELS:
    t = time.time()
    mp = MLPPrep().fit(parts["train"])
    T = {}
    for s in parts:
        xn, xc = mp.transform(parts[s])
        T[s] = (torch.from_numpy(xn).to(DEVICE), torch.from_numpy(xc).to(DEVICE))
    prep_mlp = time.time() - t
    log(f"MLP input: {mp.num.n_out} cột số (gồm {len(mp.num.flag_idx)} cờ) + {len(CAT_COLS)} embedding "
        f"(số mã: {dict(zip(CAT_COLS, mp.cards))}) sau {prep_mlp:.0f}s")
    yt_train = torch.from_numpy(y["train"].astype(np.float32)).to(DEVICE)
    for seed in SEEDS:
        for imb in ("none", "weight"):
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = TabMLP(mp.num.n_out, mp.cards).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
            pw = torch.tensor(POS_WEIGHT if imb == "weight" else 1.0, device=DEVICE)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
            gen = torch.Generator().manual_seed(seed)
            best, best_ep, best_state, hist = -1.0, 0, None, []
            xn_tr, xc_tr = T["train"]
            n = len(xn_tr)
            t = time.time()
            for ep in range(1, MAX_EPOCHS + 1):
                model.train()
                perm = torch.randperm(n, generator=gen).to(DEVICE)
                tot = 0.0
                for i in range(0, n, BS):
                    idx = perm[i:i + BS]
                    if len(idx) < 2:
                        continue
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(model(xn_tr[idx], xc_tr[idx]), yt_train[idx])
                    loss.backward()
                    opt.step()
                    tot += loss.item() * len(idx)
                ap = average_precision_score(y["val"], mlp_predict(model, *T["val"]))
                sched.step(ap)
                hist.append(round(float(ap), 4))
                log(f"  mlp_{imb} s{seed} ep {ep:2d} loss {tot / n:.4f} val PR {ap:.4f} "
                    f"lr {opt.param_groups[0]['lr']:.1e} ({time.time() - t:.0f}s)")
                if ap > best:
                    best, best_ep = ap, ep
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                elif ep - best_ep >= PATIENCE:
                    break
            train_s = time.time() - t
            model.load_state_dict(best_state)
            s_val = mlp_predict(model, *T["val"])
            t = time.time()
            s_test = mlp_predict(model, *T["test"])
            record("mlp", imb, seed, s_val, s_test, prep_mlp, train_s, time.time() - t,
                   mp.num.n_out + len(CAT_COLS), f"epoch tốt nhất {best_ep}/{ep}; val PR theo epoch {hist}")
            del model, opt, best_state
            gc.collect()

# %% [markdown]
# ## 7. Bảng kết quả

# %%
res = pd.DataFrame(ROWS)
show = ["config", "seed", "val_pr_auc", "test_pr_auc", "test_roc_auc", "threshold", "test_precision",
        "test_recall", "test_f1", "test_recall_at_fpr1", "prep_seconds", "train_seconds", "predict_seconds_test"]
# Kiểm tra lại từ bảng: F1 = 2PR/(P+R) ở mọi dòng, cả val và test
for sp in ("val", "test"):
    P, R, F = res[f"{sp}_precision"], res[f"{sp}_recall"], res[f"{sp}_f1"]
    assert np.allclose(F, 2 * P * R / (P + R)), sp
log("Kiểm tra F1 = 2PR/(P+R): đạt ở mọi dòng")
log("Tổng thời gian:", f"{time.time() - T0:.0f}s")
res[show].round(4)
