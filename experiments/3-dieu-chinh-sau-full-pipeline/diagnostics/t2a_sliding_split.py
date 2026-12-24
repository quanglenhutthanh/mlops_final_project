"""T2a: cửa sổ trượt trên uid (W=20, bước 1), XGBoost trên đặc trưng tổng hợp của chuỗi,
so các cách chia train/val/test. Không ghi gì vào repo."""
import sys, time, numpy as np, pandas as pd
import xgboost as xgb                                   # import trước mọi thứ khác (ghi chú ASSUMPTIONS)
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "tat-ctgan/data/processed"; RAW = ROOT / "tat-ctgan/data/raw"
OUT = Path(__file__).resolve().parent; W = 20; t0 = time.time()

import pickle
FC = [c for c in pickle.load(open(PROC / "feature_cols.pkl", "rb")) if c != "card_key"]
parts = []
for i, n in enumerate(["train", "val", "test"]):
    d = pd.read_parquet(PROC / f"{n}.parquet", columns=["TransactionID", "TransactionDT", "isFraud"] + FC)
    d["part"] = i; parts.append(d)
df = pd.concat(parts, ignore_index=True); del parts
raw = pd.read_csv(RAW / "train_transaction.csv", usecols=["TransactionID", "card1", "addr1", "D1"])
df = df.merge(raw, on="TransactionID", how="left", suffixes=("", "_raw"))
c1 = df["card1_raw"] if "card1_raw" in df else df["card1"]
a1 = df["addr1_raw"] if "addr1_raw" in df else df["addr1"]
d1 = df["D1_raw"] if "D1_raw" in df else df["D1"]
day = np.floor(df["TransactionDT"] / 86400)
df["uid"] = pd.factorize(c1.astype(str) + "_" + a1.astype(str) + "_" + (day - d1).astype(str))[0]
print("giao dịch:", len(df), "| nhóm uid:", df["uid"].nunique(), "(kỳ vọng 217.850)", flush=True)
df = df.sort_values(["uid", "TransactionDT"], kind="stable").reset_index(drop=True)

def windows(gid):
    """Chuỗi 'full': nhóm n<=W giữ cả nhóm (n>=3); nhóm dài hơn lấy mọi cửa sổ đủ W, bước 1."""
    b = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1], True]); S, E = [], []
    for s, e in zip(b[:-1], b[1:]):
        n = e - s
        if n < 3: continue
        if n <= W: S.append(s); E.append(e)
        else:
            st = np.arange(s, e - W + 1); S.extend(st); E.extend(st + W)
    return np.asarray(S), np.asarray(E)

def featurize(sub):
    """sub: DataFrame đã sắp theo (uid, DT). Trả đặc trưng = [giao dịch cuối | trung bình chuỗi | độ dài, khoảng thời gian]."""
    gid = sub["uid"].values; S, E = windows(gid); L = (E - S).astype(np.float32)
    X = sub[FC].values.astype(np.float32); n, F = X.shape
    out = np.empty((len(S), 2 * F + 2), dtype=np.float32)
    out[:, :F] = X[E - 1]
    for j in range(0, F, 40):
        cs = np.vstack([np.zeros((1, min(40, F - j))), np.cumsum(X[:, j:j + 40], axis=0, dtype=np.float64)])
        out[:, F + j:F + j + cs.shape[1]] = (cs[E] - cs[S]) / L[:, None]
    dt = sub["TransactionDT"].values
    out[:, 2 * F] = L; out[:, 2 * F + 1] = dt[E - 1] - dt[S]
    cy = np.r_[0, np.cumsum(sub["isFraud"].values)]
    y = ((cy[E] - cy[S]) > 0).astype(int)
    return out, y, S, E, gid[S], dt[E - 1]

def metrics(yv, pv, yt, pt):
    pr, rc, th = precision_recall_curve(yv, pv); f = 2 * pr * rc / np.maximum(pr + rc, 1e-12); t = th[np.argmax(f[:-1])]
    fpr, tpr, _ = roc_curve(yt, pt); pred = pt >= t
    return dict(auc_roc=roc_auc_score(yt, pt), auc_pr=average_precision_score(yt, pt), precision=precision_score(yt, pred),
                recall=recall_score(yt, pred), f1=f1_score(yt, pred), fpr_at_90=float(fpr[np.searchsorted(tpr, 0.9)]))

def fit_eval(Xtr, ytr, Xv, yv, Xt, yt):
    m = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", n_jobs=6, random_state=42, eval_metric="logloss",
                          scale_pos_weight=(len(ytr) - ytr.sum()) / max(ytr.sum(), 1))
    m.fit(Xtr, ytr)
    return metrics(yv, m.predict_proba(Xv)[:, 1], yt, m.predict_proba(Xt)[:, 1])

X, y, S, E, G, T = featurize(df)
N = len(y); print(f"chuỗi: {N} | có gian lận: {y.sum()} ({y.mean():.1%}) (kỳ vọng 86.348 / 8.950) | {time.time()-t0:.0f}s", flush=True)
rng = np.random.default_rng(42); rows = []

def overlap(tr, te):
    cov = np.zeros(len(df) + 1); np.add.at(cov, S[tr], 1); np.add.at(cov, E[tr], -1)
    c = np.r_[0, np.cumsum(np.cumsum(cov)[:-1] > 0)]
    return float(((c[E[te]] - c[S[te]]) > 0).mean()), float(np.isin(G[te], np.unique(G[tr])).mean())

def run(name, tr, va, te):
    m = fit_eval(X[tr], y[tr], X[va], y[va], X[te], y[te]); ov, og = overlap(tr, te)
    rows.append({"cách chia": name, "chuỗi train": len(tr), "chuỗi test": len(te), "tỷ lệ dương test": y[te].mean(),
                 "test chung giao dịch với train": ov, "test có uid trong train": og, **m})
    print(rows[-1], f"| {time.time()-t0:.0f}s", flush=True)

p = rng.permutation(N); a, b = int(.7 * N), int(.8 * N)
run("1. Ngẫu nhiên theo chuỗi", p[:a], p[a:b], p[b:])
o = np.argsort(T, kind="stable")
run("2. Theo thời điểm giao dịch cuối của chuỗi", o[:a], o[a:b], o[b:])
ug = rng.permutation(np.unique(G)); ua, ub = int(.7 * len(ug)), int(.8 * len(ug))
run("3. Ngẫu nhiên theo uid (không chung thẻ)", np.flatnonzero(np.isin(G, ug[:ua])), np.flatnonzero(np.isin(G, ug[ua:ub])), np.flatnonzero(np.isin(G, ug[ub:])))
del X
F3 = [featurize(df[df["part"] == i]) for i in range(3)]
m = fit_eval(F3[0][0], F3[0][1], F3[1][0], F3[1][1], F3[2][0], F3[2][1])
rows.append({"cách chia": "4. Chia giao dịch 70/10/20 trước, dựng cửa sổ trong từng phần", "chuỗi train": len(F3[0][1]), "chuỗi test": len(F3[2][1]),
             "tỷ lệ dương test": F3[2][1].mean(), "test chung giao dịch với train": 0.0,
             "test có uid trong train": float(np.isin(F3[2][4], np.unique(F3[0][4])).mean()), **m})
print(rows[-1], flush=True)
r = pd.DataFrame(rows); r.to_csv(OUT / "t2a_results.csv", index=False)
print(r.round(4).to_string(index=False)); print(f"tổng {time.time()-t0:.0f}s")
