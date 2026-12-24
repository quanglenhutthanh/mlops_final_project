# %% [markdown]
# # Pilot 13 (luồng DL): MLP và GRU trên ba bộ feature, chấm từng giao dịch
#
# Một phần của bảng "3 bộ feature × 5 mô hình" (LR / RF / LightGBM ở `13_matrix_cpu.py`). Cùng cách chia 70/10/20 theo
# `TransactionDT` (cột `split` của cache), cùng tập test, mỗi giao dịch được chấm một điểm.
#
# - Bộ feature: `cache/kaggle263_causal.parquet` (263 cột, ô thiếu = −1, cột phân loại theo pilot 10),
#   `cache/raw431.parquet` và `cache/combo4_330.parquet` (ô thiếu = NaN, cột phân loại = `cat_cols` trong meta).
#   Cache của hai bộ sau do session khác dựng; script chỉ đọc khi thấy file `.meta.json` (ghi sau cùng).
# - Biểu diễn như MLP của pilot 10, fit chỉ trên train: cột số cắt quantile 0,1–99,9%, log1p cột không âm lệch,
#   impute median, cờ thiếu (gộp cột cùng mẫu thiếu), standardize; cột phân loại → embedding (giá trị xuất hiện ≥ 5
#   lần ở train có mã riêng; ô thiếu là một giá trị riêng; hiếm / chưa thấy chung mã 0).
# - **MLP:** pilot 10 (512 → 256 → 1, BatchNorm, ReLU, dropout 0,3).
# - **GRU:** chuỗi K = 10 bước (giao dịch đang xét + tối đa 9 giao dịch trước của cùng `uid`, theo thời gian trên toàn
#   bảng, đệm trái + mask). Mỗi bước = cùng biểu diễn như MLP + log1p(giờ từ giao dịch trước của `uid`).
#   Linear 128 + ReLU → GRUCell hidden 128 (bước đệm giữ nguyên trạng thái) → Linear → 1. Không có nhãn của giao dịch
#   trước trong đầu vào.
# - Không SMOTE, không pos_weight. AdamW lr 1e-3, wd 1e-5, batch 2048, ReduceLROnPlateau(×0,5, patience 2) theo AUC-PR
#   val, tối đa 100 epoch, dừng sớm sau 10 epoch không cải thiện, giữ trọng số epoch tốt nhất.
#
# Chạy từ `pilot/`: `caffeinate -i ../.venv/bin/python -u 13_matrix_dl.py`
# Biến môi trường: `P13_SEED` (mặc định 42), `P13_QUICK=1` (1/10 dữ liệu, 2 epoch, ghi file `_quick`),
# `P13_SETS` (mặc định `kaggle263,raw431,combo4_330`), `P13_MODELS` (mặc định `mlp,gru`), `P13_K` (mặc định 10),
# `P13_WAIT_MIN` (số phút chờ cache chưa có, mặc định 30).

# %%
import gc
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import torch  # noqa: E402  (nạp torch trước mọi thư viện OpenMP khác; script không dùng LightGBM)
import torch.nn as nn  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

PILOT_DIR = Path.cwd()
assert PILOT_DIR.name == "pilot", "Chạy với cwd = pilot/"
CACHE = PILOT_DIR / "cache"
RES_DIR = PILOT_DIR / "results"

SEED = int(os.environ.get("P13_SEED", "42"))
QUICK = os.environ.get("P13_QUICK") == "1"
SETS = os.environ.get("P13_SETS", "kaggle263,raw431,combo4_330").split(",")
MODELS = os.environ.get("P13_MODELS", "mlp,gru").split(",")
K_DEFAULT = int(os.environ.get("P13_K", "10"))
WAIT_MIN = float(os.environ.get("P13_WAIT_MIN", "30"))
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SFX = "_quick" if QUICK else ""
RESULTS_CSV = RES_DIR / f"results_13_dl{SFX}.csv"
PREDS = RES_DIR / f"preds_13_dl{SFX}.parquet"
LOG = RES_DIR / f"13_matrix_dl{SFX}.log"
FILES = {"kaggle263": "kaggle263_causal", "raw431": "raw431", "combo4_330": "combo4_330"}
EXTRA = ["TransactionID", "TransactionDT", "isFraud", "uid", "split"]
# Cột phân loại của kaggle263 (meta không có cat_cols): như pilot 10
KAGGLE_CATS = ["ProductCD", "card1", "card2", "card3", "card5", "card6", "addr1", "addr2", "P_emaildomain",
               "R_emaildomain", "M1", "M2", "M3", "M4", "M6", "M7", "M8", "M9", "id_12", "id_13", "id_15", "id_16",
               "id_17", "id_18", "id_19", "id_20", "id_28", "id_29", "id_31", "id_35", "id_36", "id_37", "id_38",
               "DeviceType", "DeviceInfo", "card1_addr1", "card1_addr1_P_emaildomain"]
MIN_EMB_COUNT, SKEW_LOG = 5, 3.0
MAX_EPOCHS, PATIENCE, BS = (2 if QUICK else 100), 10, 2048
GRU_SLOW_S = 180          # epoch đầu chậm hơn mức này → giảm còn 5 bước lịch sử (K = 6)
T0 = time.time()

with LOG.open("a") as f:
    f.write(f"\n===== chạy lúc {datetime.now().isoformat(timespec='seconds')} =====\n")


def log(*a):
    msg = " ".join(str(x) for x in (f"[{time.time() - T0:6.0f}s]", *a))
    print(msg, flush=True)
    with LOG.open("a") as f:
        f.write(msg + "\n")


log(f"device {DEVICE} | seed {SEED} | quick {QUICK} | sets {SETS} | models {MODELS} | K {K_DEFAULT}")

# %% [markdown]
# ## 1. Biểu diễn đầu vào (fit trên train)
#
# Làm theo từng cột để không phải giữ cả ma trận float64 trong RAM.

# %%
class NumBlock:
    """Cột số: thiếu → NaN; cắt quantile; log1p cột không âm lệch; impute median; standardize; cờ thiếu gộp theo mẫu."""

    def __init__(self, missing_code):
        self.missing_code = missing_code

    def _col(self, s: pd.Series) -> np.ndarray:
        a = s.to_numpy(dtype=np.float64, copy=True)
        if self.missing_code is not None:
            a[a == self.missing_code] = np.nan
        return a

    def fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        d = len(self.cols)
        self.lo, self.hi = np.full(d, -np.inf), np.full(d, np.inf)
        self.log, self.med = np.zeros(d, bool), np.zeros(d)
        self.mu, self.sd = np.zeros(d), np.ones(d)
        self.flag_idx, seen = [], set()
        step = max(1, len(X) // 100_000)
        for j, c in enumerate(self.cols):
            a = self._col(X[c])
            miss = np.isnan(a)
            if miss.all():
                continue
            self.lo[j], self.hi[j] = np.nanquantile(a, 0.001), np.nanquantile(a, 0.999)
            a = np.clip(a, self.lo[j], self.hi[j])
            sk = pd.Series(a[::step]).skew()
            self.log[j] = self.lo[j] >= 0 and ((np.nan_to_num(sk) > SKEW_LOG)
                                               or c.startswith("TransactionAmt") or c.endswith("_count"))
            if self.log[j]:
                a = np.log1p(a)
            self.med[j] = np.nanmedian(a)
            a = np.where(miss, self.med[j], a)
            self.mu[j], sd = a.mean(), a.std()
            self.sd[j] = sd if sd > 0 else 1.0
            if miss.any():
                key = np.packbits(miss).tobytes()
                if key not in seen:
                    seen.add(key)
                    self.flag_idx.append(j)
        return self

    @property
    def n_out(self):
        return len(self.cols) + len(self.flag_idx)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), self.n_out), dtype=np.float32)
        fpos = {j: len(self.cols) + i for i, j in enumerate(self.flag_idx)}
        for j, c in enumerate(self.cols):
            a = self._col(X[c])
            miss = np.isnan(a)
            a = np.clip(a, self.lo[j], self.hi[j])
            if self.log[j]:
                a = np.log1p(a)
            out[:, j] = (np.where(miss, self.med[j], a) - self.mu[j]) / self.sd[j]
            if j in fpos:
                out[:, fpos[j]] = miss
        return out


class CatBlock:
    """Cột phân loại → chỉ số embedding; ô thiếu (−1 hoặc NaN) là một giá trị riêng; hiếm / chưa thấy = 0."""

    NA = -9.99e8

    def fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        self.vocab = {}
        for c in self.cols:
            vc = X[c].fillna(self.NA).value_counts()
            keep = vc.index[vc >= MIN_EMB_COUNT]
            self.vocab[c] = pd.Series(np.arange(1, len(keep) + 1), index=keep)
        self.cards = [len(self.vocab[c]) + 1 for c in self.cols]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.stack([X[c].fillna(self.NA).map(self.vocab[c]).fillna(0).to_numpy(np.int64)
                         for c in self.cols], axis=1)


# %% [markdown]
# ## 2. Metric và ghi kết quả (như pilot 10)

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
    m = {"pr_auc": average_precision_score(yt, s), "roc_auc": roc_auc_score(yt, s), "threshold": thr,
         "precision": P, "recall": R, "f1": F1, "fpr_at_thr": fp / int((yt == 0).sum()),
         "recall_at_fpr1": float(tpr[fpr <= 0.01].max())}
    assert m["roc_auc"] >= R * (1 - m["fpr_at_thr"]) - 1e-9, m
    return m


def record(fs, model, n_feat, yv, yt, s_val, s_test, train_s, pred_s, notes, meta_vt):
    thr = val_threshold(yv, s_val)
    mv, mt = metrics(yv, s_val, thr), metrics(yt, s_test, thr)
    row = {"feature_set": fs, "model": model, "seed": SEED, "n_features": n_feat,
           **{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in mt.items()},
           "train_seconds": round(train_s, 1), "predict_seconds": round(pred_s, 2), "notes": notes,
           "timestamp": datetime.now().isoformat(timespec="seconds")}
    log(f"== {fs} {model} s{SEED}: val PR {mv['pr_auc']:.4f} | test PR {mt['pr_auc']:.4f} ROC {mt['roc_auc']:.4f} "
        f"F1 {mt['f1']:.4f} R@FPR1% {mt['recall_at_fpr1']:.4f} | train {train_s:.0f}s | {notes}")
    # Ghép với kết quả cũ: thay dòng cùng (feature_set, model, seed), giữ các dòng khác
    old = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame()
    if len(old):
        old = old[~((old.feature_set == fs) & (old.model == model) & (old.seed == SEED))]
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS_CSV, index=False)
    col = f"{fs}_{model}_s{SEED}"
    pr = pd.read_parquet(PREDS) if PREDS.exists() else meta_vt.copy()
    assert len(pr) == len(meta_vt) and (pr["TransactionID"].to_numpy() == meta_vt["TransactionID"].to_numpy()).all()
    pr[col] = np.concatenate([s_val, s_test]).astype(np.float32)
    pr.to_parquet(PREDS, index=False)


# %% [markdown]
# ## 3. Mô hình

# %%
def emb_dims(cards):
    return [min(16, max(2, round(1.6 * k ** 0.56))) for k in cards]


class Embeds(nn.Module):
    def __init__(self, cards):
        super().__init__()
        self.dims = emb_dims(cards)
        self.embs = nn.ModuleList([nn.Embedding(k, d) for k, d in zip(cards, self.dims)])
        for e in self.embs:
            nn.init.normal_(e.weight, std=0.05)

    def forward(self, xc):
        return [emb(xc[..., i]) for i, emb in enumerate(self.embs)]


class TabMLP(nn.Module):
    def __init__(self, n_num, cards, hidden=(512, 256), drop=0.3):
        super().__init__()
        self.emb = Embeds(cards)
        layers, d_in = [], n_num + sum(self.emb.dims)
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
            d_in = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d_in, 1))

    def forward(self, xn, xc):
        return self.mlp(torch.cat([xn, *self.emb(xc)], dim=1)).squeeze(1)


class SeqGRU(nn.Module):
    def __init__(self, n_num, cards, proj=128, hidden=128):
        super().__init__()
        self.emb = Embeds(cards)
        self.inp = nn.Sequential(nn.Linear(n_num + sum(self.emb.dims), proj), nn.ReLU())
        self.cell = nn.GRUCell(proj, hidden)
        self.head = nn.Linear(hidden, 1)
        self.hidden = hidden

    def forward(self, xn, xc, m):          # xn B×K×d, xc B×K×c, m B×K (1 = giao dịch thật)
        x = self.inp(torch.cat([xn, *self.emb(xc)], dim=-1))
        h = x.new_zeros(x.shape[0], self.hidden)
        for t in range(x.shape[1]):
            mt = m[:, t:t + 1]
            h = mt * self.cell(x[:, t], h) + (1 - mt) * h
        return self.head(h).squeeze(1)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def predict(model, inputs, pos, bs=8192):
    model.eval()
    out = [torch.sigmoid(model(*inputs(pos[i:i + bs]))).float().cpu() for i in range(0, len(pos), bs)]
    if DEVICE.type == "mps":
        torch.mps.synchronize()
    return torch.cat(out).numpy().astype(np.float64)


class TooSlow(Exception):
    pass


def train_one(tag, make_model, inputs, P, Y, slow_limit=None):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = make_model().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(SEED)
    y_tr = torch.from_numpy(Y["train"].astype(np.float32)).to(DEVICE)
    p_tr = P["train"]
    best, best_ep, best_state, hist = -1.0, 0, None, []
    t = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(p_tr), generator=gen).to(DEVICE)
        tot = 0.0
        for i in range(0, len(p_tr), BS):
            idx = perm[i:i + BS]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*inputs(p_tr[idx])), y_tr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        ap = average_precision_score(Y["val"], predict(model, inputs, P["val"]))
        sched.step(ap)
        hist.append(round(float(ap), 4))
        log(f"  {tag} ep {ep:3d} loss {tot / len(p_tr):.4f} val PR {ap:.4f} lr {opt.param_groups[0]['lr']:.1e} "
            f"({time.time() - t:.0f}s)")
        if ep == 1 and slow_limit is not None and time.time() - t > slow_limit:
            raise TooSlow(f"epoch 1 mất {time.time() - t:.0f}s")
        if ap > best:
            best, best_ep = ap, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= PATIENCE:
            break
    train_s = time.time() - t
    model.load_state_dict(best_state)
    return model, train_s, best_ep, ep, hist


def to_dev(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE)


# %% [markdown]
# ## 4. Chờ cache, nạp, chạy

# %%
def wait_for(fs):
    meta_p = CACHE / f"{FILES[fs]}.meta.json"
    t = time.time()
    while not meta_p.exists():
        if time.time() - t > WAIT_MIN * 60:
            return None
        if int(time.time() - t) % 600 < 60:
            log(f"chờ {meta_p.name} ({(time.time() - t) / 60:.0f} phút)")
        time.sleep(60)
    if time.time() - t > 1:
        log(f"{meta_p.name} có sau {(time.time() - t) / 60:.1f} phút chờ")
        time.sleep(30)    # để chắc parquet đã ghi xong hẳn
    return json.loads(meta_p.read_text())


def build_ctx(uid, dt, K):
    """CTX (n × K): vị trí của K giao dịch gần nhất của cùng uid, cũ → mới, cột cuối là chính dòng đó; −1 = đệm."""
    n = len(uid)
    codes, _ = pd.factorize(uid)
    miss = codes < 0
    codes = codes.astype(np.int64)
    codes[miss] = codes.max() + 1 + np.arange(miss.sum())    # uid thiếu → mỗi dòng một nhóm riêng (chuỗi dài 1)
    order = np.lexsort((np.arange(n), dt, codes))             # theo uid, rồi thời gian, rồi thứ tự dòng
    dd = pd.DataFrame({"g": codes[order], "pos": order, "dt": dt[order].astype(np.float64)})
    gg = dd.groupby("g", sort=False)
    ctx = np.full((n, K), -1, dtype=np.int64)
    for j in range(K):
        ctx[order, K - 1 - j] = gg["pos"].shift(j).fillna(-1).to_numpy(np.int64)
    gap_h = np.empty(n)
    gap_h[order] = gg["dt"].diff().to_numpy() / 3600
    assert (ctx[:, -1] == np.arange(n)).all()
    prev = ctx[:, :-1]
    assert ((prev == -1) | (dt[np.clip(prev, 0, None)] <= dt[:, None])).all()     # không dùng giao dịch tương lai
    return ctx, gap_h


def run_set(fs):
    meta = wait_for(fs) if fs != "kaggle263" else json.loads((CACHE / f"{FILES[fs]}.meta.json").read_text())
    if meta is None:
        log(f"!! {fs}: sau {WAIT_MIN:.0f} phút vẫn chưa có {FILES[fs]}.meta.json, bỏ qua")
        return f"{fs}: cache chưa có sau {WAIT_MIN:.0f} phút chờ"
    feats = meta["features"]
    missing_code = meta.get("missing_code")
    cat_cols = KAGGLE_CATS if fs == "kaggle263" else meta["cat_cols"]
    assert set(cat_cols) <= set(feats), set(cat_cols) - set(feats)
    num_cols = [c for c in feats if c not in cat_cols]
    t = time.time()
    df = pd.read_parquet(CACHE / f"{FILES[fs]}.parquet", columns=EXTRA + feats)
    split = df["split"].astype(str).to_numpy()
    yall = df["isFraud"].to_numpy().astype(np.int64)
    dt = df["TransactionDT"].to_numpy()
    n = len(df)
    pos = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}
    if QUICK:
        pos = {s: p[::10] for s, p in pos.items()}
    log(f"--- {fs}: {n:,} dòng, {len(feats)} feature ({len(num_cols)} số, {len(cat_cols)} phân loại), "
        f"ô thiếu = {missing_code if missing_code is not None else 'NaN'}, đọc {time.time() - t:.0f}s | "
        + " | ".join(f"{s} {len(p):,} fraud {yall[p].mean():.4f}" for s, p in pos.items()))
    assert dt[pos["train"]].max() <= dt[pos["val"]].min() and dt[pos["val"]].max() <= dt[pos["test"]].min()
    meta_vt = pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy()[np.r_[pos["val"], pos["test"]]],
                            "split": np.r_[np.full(len(pos["val"]), "val"), np.full(len(pos["test"]), "test")]})
    Y = {s: yall[p] for s, p in pos.items()}

    # Biểu diễn: fit trên train, áp cho toàn bảng
    t = time.time()
    tr = df.iloc[pos["train"]]
    nb = NumBlock(missing_code).fit(tr[num_cols])
    cb = CatBlock().fit(tr[cat_cols])
    del tr
    XN = to_dev(nb.transform(df[num_cols]))
    XC = to_dev(cb.transform(df[cat_cols]))
    uid = df["uid"].to_numpy(dtype=object)
    del df
    gc.collect()
    log(f"{fs}: khối số {nb.n_out} cột ({len(num_cols)} + {len(nb.flag_idx)} cờ; log1p {int(nb.log.sum())} cột) "
        f"+ {len(cat_cols)} embedding (số mã: tổng {sum(cb.cards):,}, lớn nhất "
        f"{sorted(zip(cb.cards, cat_cols), reverse=True)[:5]}) | prep {time.time() - t:.0f}s")
    P = {s: to_dev(p) for s, p in pos.items()}
    status = []

    if "mlp" in MODELS:
        def inputs(p):
            return XN[p], XC[p]

        def make_model():
            return TabMLP(nb.n_out, cb.cards)
        log(f"{fs} MLP: {n_params(make_model()):,} tham số")
        model, train_s, best_ep, last_ep, hist = train_one(f"{fs} mlp", make_model, inputs, P, Y)
        sv = predict(model, inputs, P["val"])
        t = time.time()
        st = predict(model, inputs, P["test"])
        record(fs, "mlp", len(feats), Y["val"], Y["test"], sv, st, train_s, time.time() - t,
               f"epoch tốt nhất {best_ep}/{last_ep}; input {nb.n_out} số + {len(cat_cols)} embedding; "
               f"val PR theo epoch {hist}", meta_vt)
        status.append(f"{fs} mlp xong")
        del model
        gc.collect()

    if "gru" in MODELS:
        K = K_DEFAULT
        note_k = ""
        while True:
            t = time.time()
            ctx, gap_h = build_ctx(uid, dt, K)
            L = (ctx >= 0).sum(1)
            for s, p in pos.items():
                vc = pd.Series(L[p]).value_counts(normalize=True).sort_index()
                log(f"{fs} GRU K={K} độ dài chuỗi {s}: tỉ lệ dài 1 = {vc.get(1, 0):.4f}, trung bình {L[p].mean():.2f}, "
                    f"phân bố {vc.round(4).to_dict()}")
            # log1p(giờ từ giao dịch trước): median + cờ thiếu + standardize, fit trên train
            g = np.log1p(gap_h)
            gt = g[pos["train"]]
            med = np.nanmedian(gt)
            gi = np.where(np.isnan(g), med, g)
            mu, sd = gi[pos["train"]].mean(), gi[pos["train"]].std()
            GAP = to_dev(np.column_stack([(gi - mu) / sd, np.isnan(g)]).astype(np.float32))
            CTX_T = to_dev(ctx)
            n_num = nb.n_out + 2

            def inputs(p, CTX_T=CTX_T, GAP=GAP):
                c = CTX_T[p]
                m = c >= 0
                ci = c.clamp(min=0)
                mf = m.unsqueeze(-1)
                xn = torch.cat([XN[ci], GAP[ci]], dim=-1) * mf
                return xn, XC[ci] * mf, m.float()

            def make_model(n_num=n_num):
                return SeqGRU(n_num, cb.cards)
            log(f"{fs} GRU K={K}: {n_params(make_model()):,} tham số, bước {n_num} số + {len(cat_cols)} embedding | "
                f"dựng chuỗi {time.time() - t:.0f}s")
            try:
                model, train_s, best_ep, last_ep, hist = train_one(
                    f"{fs} gru K{K}", make_model, inputs, P, Y,
                    slow_limit=GRU_SLOW_S if (K == 10 and not QUICK) else None)
                break
            except TooSlow as e:
                log(f"!! {fs} GRU K=10 quá chậm ({e}); giảm còn 5 bước lịch sử (K = 6)")
                note_k = f"K giảm 10 → 6 vì {e}; "
                K = 6
                del CTX_T, GAP
                gc.collect()
                if DEVICE.type == "mps":
                    torch.mps.empty_cache()
        sv = predict(model, inputs, P["val"])
        t = time.time()
        st = predict(model, inputs, P["test"])
        L1 = {s: float((L[p] == 1).mean()) for s, p in pos.items()}
        record(fs, "gru", len(feats) + 1, Y["val"], Y["test"], sv, st, train_s, time.time() - t,
               f"{note_k}K={K}; epoch tốt nhất {best_ep}/{last_ep}; bước {n_num} số + {len(cat_cols)} embedding; "
               f"tỉ lệ chuỗi dài 1 train/val/test {L1['train']:.3f}/{L1['val']:.3f}/{L1['test']:.3f}; "
               f"val PR theo epoch {hist}", meta_vt)
        status.append(f"{fs} gru xong (K={K})")
        del model, CTX_T, GAP
    del XN, XC, P
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    return "; ".join(status)


summary = []
for fs in SETS:
    summary.append(run_set(fs))
    log(f"### {summary[-1]}")

# %% [markdown]
# ## 5. Bảng kết quả

# %%
if RESULTS_CSV.exists():
    res = pd.read_csv(RESULTS_CSV)
    res = res[res.seed == SEED]
    for sp in ("val", "test"):
        Pp, R, F = res[f"{sp}_precision"], res[f"{sp}_recall"], res[f"{sp}_f1"]
        assert np.allclose(F, 2 * Pp * R / (Pp + R)), sp
    show = ["feature_set", "model", "n_features", "val_pr_auc", "test_pr_auc", "test_roc_auc", "test_f1",
            "test_recall_at_fpr1", "train_seconds", "predict_seconds"]
    log("\n" + res[show].round(4).to_string(index=False))
log("tóm tắt:", " | ".join(summary), f"| tổng {time.time() - T0:.0f}s")
