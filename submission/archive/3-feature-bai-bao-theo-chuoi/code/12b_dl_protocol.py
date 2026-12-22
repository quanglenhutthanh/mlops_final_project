# %% [markdown]
# # Pilot 12b: thêm MLP và GRU vào so sánh giao thức của pilot 12 (bài báo TAT-CTGAN)
#
# Pilot 12 (`12_paper_protocol.py`) đo LR và LightGBM trên cùng 28 feature kiểu bài báo, chỉ đổi giao thức
# (A1, A10 = chuỗi thẻ kiểu bài báo; B = mọi giao dịch, causal; B10 = giao dịch thật rút âm về 10% dương). Pilot này
# thêm hai mô hình DL trong CÙNG thiết kế để hỏi: DL thu hẹp hay nới rộng khoảng cách A10 − B, và GRU (đọc chuỗi
# giao dịch thô của thẻ) có hơn MLP / LightGBM ở B không.
#
# - Phần 1–4 (dữ liệu, khóa thẻ, 28 feature, các tập A1/A10/B/B10, metric, `record`) **chép nguyên** từ
#   `12_paper_protocol.py` (không import, không sửa), cùng seed 42 nên cùng các tập. Chỉ đổi tên file log/CSV và
#   bỏ import LightGBM / LR.
# - **MLP:** 28 feature (24 số + 4 categorical có embedding), kiến trúc của pilot 10.
# - **GRU:** chuỗi k = 10 giao dịch gần nhất của thẻ, tới và gồm giao dịch cuối (causal, đệm trái + mask).
#
# Chạy từ `pilot/`: `caffeinate -i ../.venv/bin/python -u 12b_dl_protocol.py`
# (`P12B_QUICK=1`: 2 epoch, không ghi CSV; `P12B_MODELS=mlp` hoặc `gru` để chạy một mô hình).

# %%
import gc
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# torch nạp trước mọi thư viện dùng OpenMP (xem 09_report.md); script này không nạp LightGBM
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

PILOT_DIR = Path.cwd()
assert PILOT_DIR.name == "pilot", "Chạy với cwd = pilot/"
sys.path.insert(0, str(PILOT_DIR.parent))
from common import load_data  # noqa: E402

RES_DIR = PILOT_DIR / "results"
QUICK = os.environ.get("P12B_QUICK") == "1"
K = int(os.environ.get("P12B_K", "10"))
SEED = int(os.environ.get("P12B_SEED", "42"))
MODELS = os.environ.get("P12B_MODELS", "mlp,gru").split(",")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
RESULTS_CSV = RES_DIR / ("results_12b_quick.csv" if QUICK else "results_12b.csv")
LOG = RES_DIR / ("12b_dl_protocol_quick.log" if QUICK else "12b_dl_protocol.log")
LOG.write_text("")
T0 = time.time()


def log(*a):
    msg = " ".join(str(x) for x in (f"[{time.time() - T0:6.0f}s]", *a))
    print(msg, flush=True)
    with LOG.open("a") as f:
        f.write(msg + "\n")


log(f"K = {K} | seed = {SEED} | quick = {QUICK}")
log(f"device {DEVICE} | torch {torch.__version__} | models {MODELS}")

# %% [markdown]
# ## 1. Dữ liệu, split, khóa thẻ
#
# - `load_data("train")`: 590.540 dòng đã sắp theo `TransactionDT`. Chia theo vị trí: 70% / 10% / 20% như pilot 10.
# - Khóa thẻ = ghép chuỗi `str(card1)|…|str(card6)`; ô thiếu thành chuỗi `"nan"` (một giá trị riêng). Bài báo chỉ
#   nói "derived from card1–card6".

# %%
CARD_COLS = ["card1", "card2", "card3", "card4", "card5", "card6"]
LAST_NUM = ["TransactionAmt"] + [f"C{i}" for i in range(1, 15)] + ["D1", "dist1"]
LAST_CAT = ["ProductCD", "card4", "card6", "P_emaildomain"]
cols = ["TransactionID", "TransactionDT", "isFraud", "TransactionAmt", "ProductCD", "P_emaildomain",
        *CARD_COLS, *[c for c in LAST_NUM if c != "TransactionAmt"]]
df = load_data("train")[list(dict.fromkeys(cols))].copy()
n = len(df)
assert df["TransactionDT"].is_monotonic_increasing
n_tr, n_va = int(n * 0.7), int(n * 0.8)
df["split"] = np.r_[np.zeros(n_tr), np.ones(n_va - n_tr), np.full(n - n_va, 2)].astype(np.int8)
SPLITS = {0: "train", 1: "val", 2: "test"}
df["card"] = df[CARD_COLS].astype(str).agg("|".join, axis=1)
df["card_n"] = df["card"].map(df["card"].value_counts()).astype(np.int32)
for s, name in SPLITS.items():
    p = df[df.split == s]
    log(f"{name:5s} {len(p):7,} giao dịch | fraud {p.isFraud.mean():.4f}")
vc = df["card"].value_counts()
log(f"số thẻ {len(vc):,}; thẻ ≥ 3 giao dịch {int((vc >= 3).sum()):,} (giữ {int(vc[vc >= 3].sum()):,} giao dịch, "
    f"mất {int(df.loc[df.card_n < 3, 'isFraud'].sum())} fraud)")
v3 = vc[vc >= 3]
log(f"giao dịch/thẻ (thẻ ≥ 3): mean {v3.mean():.1f}, std {v3.std():.1f}, min {v3.min()}, max {v3.max()} "
    f"(bài báo: 12,4 / 8,7 / 1 / 156)")

# %% [markdown]
# ## 2. Feature kiểu bài báo (§5.1.2), tính trên k giao dịch gần nhất của thẻ, tới và gồm giao dịch đang xét
#
# Một hàm dùng chung cho A và B, nên feature của một chuỗi A kết thúc ở giao dịch i đúng bằng feature của dòng i ở B.
# - `amt_mean/std/min/max`: TransactionAmt trong cửa sổ (std với ddof = 0, = 0 khi cửa sổ có 1 giao dịch).
# - `gap_mean_h`: khoảng thời gian trung bình giữa các giao dịch liên tiếp trong cửa sổ (giờ); thiếu nếu chỉ 1 giao dịch.
# - `win_n`: số giao dịch trong cửa sổ (= min(k, số giao dịch tới nay của thẻ)).
# - `freq_per_day`: win_n / max(độ dài cửa sổ tính theo ngày, 1 giờ).
# - Cột của giao dịch gần nhất (chính giao dịch đang xét): TransactionAmt, ProductCD, card4, card6, P_emaildomain,
#   C1–C14, D1, dist1. Categorical mã hoá bằng bảng mã fit trên giao dịch train; thiếu / chưa thấy = NaN.

# %%
t = time.time()
order = np.lexsort((np.arange(n), df["card"].to_numpy()))   # ổn định: trong một thẻ giữ thứ tự thời gian
d = df.iloc[order].reset_index()                              # cột "index" = vị trí gốc
g = d.groupby("card", sort=False)
pos = g.cumcount().to_numpy()
win_n = np.minimum(pos + 1, K)
amt = np.full((len(d), K), np.nan)
dtm = np.full((len(d), K), np.nan)
frm = np.zeros((len(d), K), dtype=bool)
for j in range(K):
    amt[:, j] = g["TransactionAmt"].shift(j).to_numpy()
    dtm[:, j] = g["TransactionDT"].shift(j).to_numpy()
    frm[:, j] = g["isFraud"].shift(j).fillna(0).to_numpy() == 1
span_s = dtm[:, 0] - np.nanmin(dtm, axis=1)
F = pd.DataFrame({
    "amt_mean": np.nanmean(amt, 1), "amt_std": np.nanstd(amt, 1), "amt_min": np.nanmin(amt, 1),
    "amt_max": np.nanmax(amt, 1),
    "gap_mean_h": np.where(win_n > 1, span_s / np.maximum(win_n - 1, 1) / 3600, np.nan),
    "win_n": win_n.astype(np.float32),
    "freq_per_day": win_n / np.maximum(span_s / 86400, 1 / 24),
})
F["win_has_fraud"] = frm.any(1)       # KHÔNG phải feature: dùng để kiểm nhãn "chuỗi có chứa fraud"
for c in LAST_NUM:
    F[c] = d[c].to_numpy(np.float64)
tr_mask = d["split"].to_numpy() == 0
CAT_LEVELS = {c: pd.Index(d.loc[tr_mask, c].dropna().unique()) for c in LAST_CAT}
for c in LAST_CAT:
    codes = CAT_LEVELS[c].get_indexer(d[c])
    F[c] = np.where(codes == -1, np.nan, codes)
F.index = d["index"].to_numpy()
F = F.sort_index()                    # về lại thứ tự thời gian gốc
del amt, dtm, frm, d, g
gc.collect()
FEATS = [c for c in F.columns if c != "win_has_fraud"]
NUM_FEATS = [c for c in FEATS if c not in LAST_CAT]
log(f"{len(FEATS)} feature ({len(NUM_FEATS)} số + {len(LAST_CAT)} categorical) dựng trong {time.time() - t:.0f}s; "
    f"số mức categorical ở train: {({c: len(v) for c, v in CAT_LEVELS.items()})}")

# %% [markdown]
# ## 3. Dựng ba tập dữ liệu
#
# Mỗi dòng của mọi tập là "giao dịch cuối chuỗi" (vị trí trong bảng gốc), split theo `TransactionDT` của nó.
# Ngữ cảnh của chuỗi có thể lùi về split trước (đó là lịch sử, không phải tương lai).
#
# **A:** thẻ có ≥ 3 giao dịch trên toàn bộ dữ liệu (bài báo lọc thẻ, không nói lọc theo split). Trong mỗi split:
# - dương: mọi giao dịch fraud của split (thẻ có fraud ⇒ mỗi fraud một chuỗi kết thúc tại nó);
# - âm: chỉ lấy từ thẻ sạch = thẻ không có fraud nào trong split đó. Giao dịch hợp lệ của thẻ có fraud KHÔNG được
#   lấy làm âm (đúng Algorithm 1: thẻ có fraud chỉ sinh chuỗi fraud). Cửa sổ âm kết thúc ở một giao dịch chọn ngẫu
#   nhiên đều trong các giao dịch của thẻ sạch thuộc split (seed cố định), rồi lùi k giao dịch như chuỗi dương, nên
#   phân phối độ dài cửa sổ của hai lớp giống nhau. Bỏ cửa sổ âm nào chứa fraud từ split trước (nhãn "chứa fraud").
#   - A1: 1 cửa sổ / thẻ sạch. A10: rút không hoàn lại 9 × số dương cửa sổ âm (tỉ lệ dương 10%), không giới hạn
#     số cửa sổ mỗi thẻ.
# - val/test dựng y hệt train — đây chính là chỗ nghi rò nhãn: cách chọn mẫu phụ thuộc nhãn (thẻ có fraud không bao giờ
#   góp mẫu âm, cửa sổ dương luôn kết thúc đúng tại fraud), điều không làm được khi chấm thật.
#
# **B:** mọi giao dịch của split, nhãn `isFraud` của chính nó.

# %%
rng = np.random.default_rng(SEED)
y_all = df["isFraud"].to_numpy()
split_all = df["split"].to_numpy()
keep3 = df["card_n"].to_numpy() >= 3
has_fraud_win = F["win_has_fraud"].to_numpy()
card_all = df["card"].to_numpy()

DATASETS = {"A1": {}, "A10": {}, "B": {}, "B10": {}}
for s, name in SPLITS.items():
    in_s = split_all == s
    DATASETS["B"][name] = np.flatnonzero(in_s)
    pos_idx = np.flatnonzero(in_s & keep3 & (y_all == 1))
    fraud_cards = set(card_all[pos_idx])
    clean = in_s & keep3 & ~pd.Series(card_all).isin(fraud_cards).to_numpy() & ~has_fraud_win
    clean_idx = np.flatnonzero(clean)
    # A1: một giao dịch cuối ngẫu nhiên cho mỗi thẻ sạch
    perm = rng.permutation(clean_idx)
    _, first = np.unique(card_all[perm], return_index=True)
    neg1 = np.sort(perm[first])
    n10 = min(9 * len(pos_idx), len(clean_idx))
    neg10 = np.sort(rng.choice(clean_idx, size=n10, replace=False))
    DATASETS["A1"][name] = np.sort(np.r_[pos_idx, neg1])
    DATASETS["A10"][name] = np.sort(np.r_[pos_idx, neg10])
    # B10: cùng tập dương, âm rút từ mọi giao dịch hợp lệ của thẻ ≥ 3 giao dịch trong split
    negb = np.sort(rng.choice(np.flatnonzero(in_s & keep3 & (y_all == 0)), size=9 * len(pos_idx), replace=False))
    DATASETS["B10"][name] = np.sort(np.r_[pos_idx, negb])
    n_clean_cards = len(np.unique(card_all[clean_idx]))
    log(f"A {name:5s}: {len(pos_idx):6,} chuỗi dương | {n_clean_cards:5,} thẻ sạch, {len(clean_idx):7,} giao dịch "
        f"sạch | A1 {len(DATASETS['A1'][name]):6,} chuỗi (dương {len(pos_idx) / len(DATASETS['A1'][name]):.3f}) | "
        f"A10 {len(DATASETS['A10'][name]):7,} chuỗi (dương {len(pos_idx) / len(DATASETS['A10'][name]):.3f})")
for a in ("A1", "A10"):
    tot = sum(len(v) for v in DATASETS[a].values())
    npos = sum(int(y_all[v].sum()) for v in DATASETS[a].values())
    log(f"{a}: tổng {tot:,} chuỗi, {npos:,} dương ({npos / tot:.3f}); bài báo: 89.432 chuỗi, 8.941 dương (0,100)")
# Kiểm nhãn: chuỗi dương chứa fraud, chuỗi âm không chứa fraud
for a in ("A1", "A10"):
    for name, idx in DATASETS[a].items():
        assert has_fraud_win[idx][y_all[idx] == 1].all() and not has_fraud_win[idx][y_all[idx] == 0].any()
log("kiểm nhãn 'chuỗi có chứa fraud': đạt")

# %% [markdown]
# ## 4. Metric (như pilot 10, thêm FPR @ recall 90% của bài báo)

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
    m = {"n": len(yt), "pos_rate": float(yt.mean()), "pr_auc": average_precision_score(yt, s),
         "roc_auc": roc_auc_score(yt, s), "precision": P, "recall": R, "f1": F1,
         "fpr_at_thr": fp / int((yt == 0).sum()), "recall_at_fpr1": float(tpr[fpr <= 0.01].max()),
         "fpr_at_recall90": float(fpr[tpr >= 0.9].min())}
    assert m["roc_auc"] >= R * (1 - m["fpr_at_thr"]) - 1e-9, m
    return m


ROWS = []


def record(train_on, eval_on, model, imb, s_val, s_test, yv, yt, train_s, pred_s, info):
    thr = val_threshold(yv, s_val)
    mv, mt = metrics(yv, s_val, thr), metrics(yt, s_test, thr)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "train_on": train_on, "eval_on": eval_on,
           "model": model, "imbalance": imb, "config": f"{train_on}->{eval_on}_{model}_{imb}", "seed": SEED, "k": K,
           "threshold": thr, **{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in mt.items()},
           "train_seconds": round(train_s, 1), "predict_seconds_test": round(pred_s, 2), "info": info}
    ROWS.append(row)
    log(f"== {row['config']:28s} test PR {mt['pr_auc']:.4f} ROC {mt['roc_auc']:.4f} P {mt['precision']:.3f} "
        f"R {mt['recall']:.3f} F1 {mt['f1']:.3f} R@FPR1% {mt['recall_at_fpr1']:.3f} FPR@R90 {mt['fpr_at_recall90']:.3f}"
        f" | dương test {mt['pos_rate']:.3f} | val PR {mv['pr_auc']:.4f} | train {train_s:.0f}s | {info}")
    if not QUICK:
        pd.DataFrame(ROWS).to_csv(RESULTS_CSV, index=False)

# %% [markdown]
# ## 5. Đầu vào cho DL
#
# Mọi mô hình nhận một **vị trí** (dòng trong bảng gốc = giao dịch cuối chuỗi); đầu vào được tra từ bảng trên thiết bị.
#
# - **Ngữ cảnh chuỗi** `CTX` (n × K): vị trí của K giao dịch gần nhất của thẻ, cũ → mới, cột cuối là chính giao dịch
#   đang xét; thiếu (thẻ có ít hơn K giao dịch tới nay) = −1 ở bên trái (đệm trái). Cùng cách sắp như phần 2.
# - **Bước của GRU:** `amt_log` = log1p(TransactionAmt), `gap_log` = log1p(giờ tới giao dịch trước của thẻ; thiếu với
#   giao dịch đầu tiên của thẻ), C1–C14, D1, dist1. Xử lý như cột số của LR (cắt quantile 0,1–99,9%, log1p cột không âm
#   lệch, impute median, cờ thiếu, standardize), fit trên các giao dịch nằm trong chuỗi train của tập đang dùng.
#   4 categorical (ProductCD, card4, card6, P_emaildomain): mã của phần 2 + 1, 0 = thiếu / chưa thấy → embedding.
#   KHÔNG có nhãn của giao dịch trước trong đầu vào.

# %%
t = time.time()
order = np.lexsort((np.arange(n), card_all))
dd = pd.DataFrame({"card": card_all[order], "pos": order, "dt": df["TransactionDT"].to_numpy()[order]})
gg = dd.groupby("card", sort=False)
CTX = np.full((n, K), -1, dtype=np.int64)
for j in range(K):
    CTX[order, K - 1 - j] = gg["pos"].shift(j).fillna(-1).to_numpy(np.int64)
gap_h = np.empty(n)
gap_h[order] = gg["dt"].diff().to_numpy() / 3600
del dd, gg
assert (CTX[:, -1] == np.arange(n)).all()
assert ((CTX >= 0).sum(1) == F["win_n"].to_numpy()).all()          # khớp win_n của phần 2
assert ((CTX[:, :-1] < np.arange(n)[:, None]) | (CTX[:, :-1] == -1)).all()   # ngữ cảnh chỉ gồm giao dịch trước
STEP_NUM = ["amt_log", "gap_log"] + [f"C{i}" for i in range(1, 15)] + ["D1", "dist1"]
STEP_RAW = np.column_stack([np.log1p(df["TransactionAmt"].to_numpy(np.float64)), np.log1p(gap_h),
                            *[df[c].to_numpy(np.float64) for c in STEP_NUM[2:]]])
CAT_IDX = np.column_stack([np.nan_to_num(F[c].to_numpy(), nan=-1).astype(np.int64) + 1 for c in LAST_CAT])
CARDS = [len(CAT_LEVELS[c]) + 1 for c in LAST_CAT]
log(f"ngữ cảnh chuỗi K = {K} dựng trong {time.time() - t:.0f}s; độ dài chuỗi B: "
    f"{pd.Series((CTX >= 0).sum(1)).value_counts().sort_index().to_dict()}")


class NumPrep:
    """Cột số như LRPrep của pilot 12: cắt quantile, log1p cột không âm lệch (trừ cột `no_log`), median, cờ, chuẩn hoá."""

    def fit(self, A, no_log=()):
        A = A.astype(np.float64, copy=True)
        self.lo, self.hi = np.nanquantile(A, 0.001, 0), np.nanquantile(A, 0.999, 0)
        A = np.clip(A, self.lo, self.hi)
        sk = pd.DataFrame(A).skew().to_numpy()
        self.log = (np.nan_to_num(self.lo) >= 0) & (np.nan_to_num(sk) > 3)
        self.log[list(no_log)] = False
        A[:, self.log] = np.log1p(A[:, self.log])
        self.med = np.nan_to_num(np.nanmedian(A, 0))
        self.flag = np.isnan(A).any(0)
        A = np.where(np.isnan(A), self.med, A)
        self.mu, sd = A.mean(0), A.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, A):
        A = A.astype(np.float64, copy=True)
        miss = np.isnan(A)
        A = np.clip(A, self.lo, self.hi)
        A[:, self.log] = np.log1p(A[:, self.log])
        A = (np.where(np.isnan(A), self.med, A) - self.mu) / self.sd
        return np.hstack([A, miss[:, self.flag]]).astype(np.float32)


# %% [markdown]
# ## 6. Mô hình
#
# - **MLP** (như pilot 10): embedding cho 4 categorical (kích thước min(16, round(1,6·K^0,56))), nối với 24 cột số đã
#   xử lý + cờ thiếu → 512 → 256 → 1 (BatchNorm, ReLU, dropout 0,3).
# - **GRU:** mỗi bước = cột số + embedding → Linear 64 + ReLU → GRUCell 1 lớp, hidden 128. Bước đệm giữ nguyên trạng
#   thái (h ← m·h_mới + (1 − m)·h, h₀ = 0), nên kết quả không phụ thuộc phần đệm. Trạng thái sau giao dịch cuối →
#   Linear 128 → 64, ReLU, dropout 0,2 → 1.
# - Huấn luyện chung (như pilot 10): AdamW lr 1e-3, weight decay 1e-5, batch 2048, tối đa 40 epoch, giảm lr ×0,5 khi
#   AUC-PR val không tăng 2 epoch, dừng sớm sau 5 epoch không tăng, giữ trọng số epoch tốt nhất. none / class weight
#   (`pos_weight` của `BCEWithLogitsLoss` = âm / dương của train đang dùng). Seed 42 cho khởi tạo và thứ tự batch.

# %%
def emb_dims(cards):
    return [min(16, max(2, round(1.6 * k ** 0.56))) for k in cards]


class TabMLP(nn.Module):
    def __init__(self, n_num, cards, hidden=(512, 256), drop=0.3):
        super().__init__()
        dims = emb_dims(cards)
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


class SeqGRU(nn.Module):
    def __init__(self, n_num, cards, proj=64, hidden=128, drop=0.2):
        super().__init__()
        dims = emb_dims(cards)
        self.embs = nn.ModuleList([nn.Embedding(k, d) for k, d in zip(cards, dims)])
        for e in self.embs:
            nn.init.normal_(e.weight, std=0.05)
        self.inp = nn.Sequential(nn.Linear(n_num + sum(dims), proj), nn.ReLU())
        self.cell = nn.GRUCell(proj, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))
        self.hidden = hidden

    def forward(self, xn, xc, m):          # xn B×K×d, xc B×K×4, m B×K (1 = giao dịch thật)
        e = [emb(xc[..., i]) for i, emb in enumerate(self.embs)]
        x = self.inp(torch.cat([xn, *e], dim=-1))
        h = x.new_zeros(x.shape[0], self.hidden)
        for t in range(x.shape[1]):
            mt = m[:, t:t + 1]
            h = mt * self.cell(x[:, t], h) + (1 - mt) * h
        return self.head(h).squeeze(1)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def predict(model, inputs, pos, bs=16384):
    model.eval()
    out = [torch.sigmoid(model(*inputs(pos[i:i + bs]))).float().cpu() for i in range(0, len(pos), bs)]
    if DEVICE.type == "mps":
        torch.mps.synchronize()
    return torch.cat(out).numpy().astype(np.float64)


MAX_EPOCHS, PATIENCE, BS = (2 if QUICK else 40), 5, 2048


def train_one(tag, make_model, inputs, P, Y, pw):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = make_model().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEVICE))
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
        log(f"  {tag} ep {ep:2d} loss {tot / len(p_tr):.4f} val PR {ap:.4f} lr {opt.param_groups[0]['lr']:.1e} "
            f"({time.time() - t:.0f}s)")
        if ap > best:
            best, best_ep = ap, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= PATIENCE:
            break
    train_s = time.time() - t
    model.load_state_dict(best_state)
    return model, train_s, f"epoch tốt nhất {best_ep}/{ep}; val PR theo epoch {hist}"


def to_dev(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE)


EVAL_EXTRA = {"A1": ["B", "B10"], "A10": ["B", "B10"], "B": ["B10"]}   # như pilot 12
YE = {e: {s: y_all[DATASETS[e][s]] for s in ("val", "test")} for e in ("B", "B10")}
CTX_T = to_dev(CTX)
CAT_T = to_dev(CAT_IDX)
for train_on in ("A1", "A10", "B"):
    idx = DATASETS[train_on]
    Y = {name: y_all[idx[name]] for name in SPLITS.values()}
    P = {name: to_dev(idx[name]) for name in SPLITS.values()}
    PE = {e: {s: to_dev(DATASETS[e][s]) for s in ("val", "test")} for e in EVAL_EXTRA[train_on]}
    spw = float((Y["train"] == 0).sum() / Y["train"].sum())
    log(f"--- train trên {train_on}: {len(Y['train']):,} dòng train, dương {Y['train'].mean():.3f}, "
        f"pos_weight {spw:.2f}")
    for model_name in MODELS:
        t = time.time()
        if model_name == "mlp":
            prep = NumPrep().fit(F.iloc[idx["train"]][NUM_FEATS].to_numpy())
            XN = to_dev(prep.transform(F[NUM_FEATS].to_numpy()))
            n_num = XN.shape[1]

            def inputs(p, XN=XN):
                return XN[p], CAT_T[p]

            def make_model(n_num=n_num):
                return TabMLP(n_num, CARDS)
            desc = (f"MLP input {n_num} cột số ({len(NUM_FEATS)} + {int(prep.flag.sum())} cờ; log1p: "
                    f"{[c for c, f in zip(NUM_FEATS, prep.log) if f]}) + {len(LAST_CAT)} embedding {CARDS}")
        else:
            rows = np.unique(CTX[idx["train"]])
            rows = rows[rows >= 0]                       # mọi giao dịch nằm trong chuỗi train (đều thuộc split train)
            assert (split_all[rows] == 0).all()
            prep = NumPrep().fit(STEP_RAW[rows], no_log=(0, 1))
            XS = to_dev(prep.transform(STEP_RAW))
            n_num = XS.shape[1]

            def inputs(p, XS=XS):
                c = CTX_T[p]
                m = c >= 0
                ci = c.clamp(min=0)
                return XS[ci] * m.unsqueeze(-1), CAT_T[ci] * m.unsqueeze(-1), m.float()

            def make_model(n_num=n_num):
                return SeqGRU(n_num, CARDS)
            desc = (f"GRU bước: {n_num} cột số ({len(STEP_NUM)} + {int(prep.flag.sum())} cờ; fit trên {len(rows):,} "
                    f"giao dịch; log1p thêm: {[c for c, f in zip(STEP_NUM, prep.log) if f]}) + {len(LAST_CAT)} "
                    f"embedding {CARDS}")
        log(f"{desc} | {n_params(make_model()):,} tham số | prep {time.time() - t:.0f}s")
        for imb in ("none", "weight"):
            model, train_s, info = train_one(f"{train_on} {model_name}_{imb}", make_model, inputs, P, Y,
                                             spw if imb == "weight" else 1.0)
            sv = predict(model, inputs, P["val"])
            t = time.time()
            st = predict(model, inputs, P["test"])
            record(train_on, train_on, model_name, imb, sv, st, Y["val"], Y["test"], train_s, time.time() - t, info)
            for e, PP in PE.items():
                t = time.time()
                stb = predict(model, inputs, PP["test"])
                record(train_on, e, model_name, imb, predict(model, inputs, PP["val"]), stb, YE[e]["val"],
                       YE[e]["test"], train_s, time.time() - t, info)
            del model
            gc.collect()
            if DEVICE.type == "mps":
                torch.mps.empty_cache()

# %% [markdown]
# ## 7. Bảng kết quả

# %%
res = pd.DataFrame(ROWS)
for sp in ("val", "test"):
    Pp, R, F1 = res[f"{sp}_precision"], res[f"{sp}_recall"], res[f"{sp}_f1"]
    assert np.allclose(F1, np.where(Pp + R > 0, 2 * Pp * R / (Pp + R).clip(lower=1e-12), 0)), sp
log("Kiểm tra F1 = 2PR/(P+R): đạt ở mọi dòng")
show = ["config", "test_n", "test_pos_rate", "val_pr_auc", "test_pr_auc", "test_roc_auc", "test_precision",
        "test_recall", "test_f1", "test_recall_at_fpr1", "test_fpr_at_recall90", "train_seconds"]
with pd.option_context("display.width", 250, "display.max_columns", 30):
    log("\n" + res[show].round(4).to_string(index=False))
log("Tổng thời gian:", f"{time.time() - T0:.0f}s")
