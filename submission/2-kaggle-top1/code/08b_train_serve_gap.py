"""08b. Doi chieu src/features/kaggle.py voi pilot 08 tren du lieu that, roi do do lech train / phuc vu.

Chay tu pilot/:  ../.venv/bin/python -u 08b_train_serve_gap.py > results/08b_train_serve_gap.log 2>&1
"""
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results") / "08b_train_serve_gap.json"
spec = importlib.util.spec_from_file_location("p08", "08_kaggle_pipeline.py")
p08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p08)
sys.path.insert(0, str(p08.ROOT))
import lightgbm as lgb  # noqa: E402

from common import SEED, evaluate  # noqa: E402
from src.features import kaggle as K  # noqa: E402
from src.features import kaggle_state as S  # noqa: E402

log = p08.log
res = {}

# 1. Pilot 08
Xp, y, cols216, cols263 = p08.build_features()
Xp = Xp.astype("float32").reset_index(drop=True)
log("pilot xong", Xp.shape)

# 2. src: cung hai bang dau vao nhu pilot
X_train, X_test, y2 = p08.load_frames()
assert (y == y2).all()
t = time.time()
enc = K.KaggleEncoder().fit([X_train, X_test])
base_tr, base_te = enc.encode(X_train), enc.encode(X_test)
n_tr = len(base_tr)
base = pd.concat([base_tr, base_te], ignore_index=True)
G = K.group_features(base)
Xs = K.assemble(base, G).iloc[:n_tr].reset_index(drop=True)
log(f"src batch xong {Xs.shape} sau {time.time() - t:.0f}s")
assert list(Xs.columns) == cols263 == K.feature_names() and K.feature_names(False) == cols216
diff = (Xs - Xp).abs().max().sort_values(ascending=False)
res["max_abs_diff_vs_pilot"] = float(diff.iloc[0])
res["n_cols_not_identical"] = int((diff > 0).sum())
res["worst_cols"] = {c: float(v) for c, v in diff.head(8).items()}
log("src vs pilot: max abs", res["max_abs_diff_vs_pilot"], "| so cot khac:", res["n_cols_not_identical"])
log(diff.head(8).to_string())
res["encoder"] = {"card1_addr1": len(enc.combo_labels["card1_addr1"]),
                  "card1_addr1_P_emaildomain": len(enc.combo_labels["card1_addr1_P_emaildomain"]),
                  "json_mb": len(json.dumps(enc.to_dict())) / 1e6}
OUT.write_text(json.dumps(res, indent=1))
del Xp, X_train, X_test, base_te, base, G
gc.collect()

# 3. Feature "tinh den thoi diem giao dich" cho train.csv (so bat dau rong)
cut = int(n_tr * 0.8)
t = time.time()
ledger = S.Ledger()
R = S.replay(base_tr, ledger)
log(f"replay {n_tr:,} dong sau {time.time() - t:.0f}s")
X_asof = K.assemble(base_tr, R)
# Cach 1: bang tra dong bang tu 80% dau, dong validation chi tra
t = time.time()
static = S.lookup(base_tr.iloc[cut:], S.load_history(base_tr.iloc[:cut]))
X_static = K.assemble(base_tr.iloc[cut:], static)
log(f"bang tra tinh sau {time.time() - t:.0f}s")
magic_cols = [K.spec_name(s) for s in K.MAGIC_SPECS]
va = slice(cut, n_tr)
changed = (np.abs(X_asof[magic_cols].iloc[va].to_numpy() - Xs[magic_cols].iloc[va].to_numpy()) > 1e-3)
res["valid_rows_any_magic_differs_asof"] = float(changed.any(axis=1).mean())
res["valid_mean_share_magic_cols_differ_asof"] = float(changed.mean())
res["valid_rows_static_uid_missing"] = float((X_static["uid_FE"] == 0).mean())
del ledger, R, static, base_tr
gc.collect()
OUT.write_text(json.dumps(res, indent=1))

# 4. Mo hinh: cung cau hinh va so cay nhu pilot 08 (2512 cay, khong dung som lai)
N_TREES = 2512
y_tr, y_va = y[:cut], y[cut:]


def fit(X):
    t0 = time.time()
    m = lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_estimators=N_TREES, **p08.TUNED)
    m.fit(X.iloc[:cut], y_tr)
    log(f"  train {time.time() - t0:.0f}s")
    return m


def score(m, X, name):
    r = evaluate(y_va, m.predict_proba(X)[:, 1])
    res[name] = {k: round(float(r[k]), 4) for k in ("pr_auc", "roc_auc", "recall_at_p0.5")}
    log(name, res[name])
    OUT.write_text(json.dumps(res, indent=1))


log("=== Mo hinh train tren feature ca vong doi (nhu notebook / pilot 08)")
m = fit(Xs)
score(m, Xs.iloc[va], "train_lifetime__serve_lifetime")
score(m, X_asof.iloc[va], "train_lifetime__serve_asof")
score(m, X_static, "train_lifetime__serve_static_table")
del m
gc.collect()
log("=== Mo hinh train tren feature tinh den thoi diem giao dich")
m = fit(X_asof)
score(m, X_asof.iloc[va], "train_asof__serve_asof")
log("XONG")
