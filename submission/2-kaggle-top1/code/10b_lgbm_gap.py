"""10b. Chẩn đoán: vì sao LightGBM causal của pilot 10 có PR-AUC test (0,58) thấp hơn mốc 0,633 của pilot 08b,
còn val lại cao (0,73)?

1. Theo thời gian: PR-AUC trên từng nửa của test, và theo việc uid của giao dịch đã xuất hiện ở train chưa.
2. Train lại LightGBM (none, TUNED, 2512 cây cố định như 08b) trên train + val (80% đầu), đo trên test
   (= đúng 20% cuối mà 08b dùng làm validation). Khác 08b chỉ ở bảng mã: ở đây fit trên 70% đầu.

Chạy từ pilot/ SAU khi 10_ml_vs_dl_tabular đã ghi results/preds_10.parquet:
    ../.venv/bin/python -u 10b_lgbm_gap.py > results/10b_lgbm_gap.log 2>&1
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score as ap

D = pd.read_parquet("cache/kaggle263_causal.parquet")
P = pd.read_parquet("results/preds_10.parquet")
FEATS = [c for c in D.columns if c not in ("TransactionID", "TransactionDT", "isFraud", "uid", "split")]
TUNED = dict(learning_rate=0.03, num_leaves=255, min_child_samples=100,
             colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=1.0)
OUT = Path("results/10b_lgbm_gap.json")
res = {}

tr = D[D.split == "train"]
uid_tr, uid_fraud_tr = set(tr.uid), set(tr.uid[tr.isFraud == 1])
P["uid_in_train"] = P.uid.isin(uid_tr)
P["uid_fraud_in_train"] = P.uid.isin(uid_fraud_tr)
cfgs = [c for c in P.columns if c.endswith("_s42") or c.endswith("_s0")]
for sp in ("val", "test"):
    q = P[P.split == sp]
    f = q[q.isFraud == 1]
    res[f"{sp}_share_fraud_uid_in_train"] = round(float(f.uid_in_train.mean()), 3)
    res[f"{sp}_share_fraud_uid_had_fraud_in_train"] = round(float(f.uid_fraud_in_train.mean()), 3)
    res[f"{sp}_share_rows_uid_in_train"] = round(float(q.uid_in_train.mean()), 3)
    for c in cfgs:
        r = res.setdefault(c, {})
        r[f"{sp}_uid_in_train"] = round(ap(q.isFraud[q.uid_in_train], q[c][q.uid_in_train]), 4)
        r[f"{sp}_uid_new"] = round(ap(q.isFraud[~q.uid_in_train], q[c][~q.uid_in_train]), 4)
te = P[P.split == "test"].reset_index(drop=True)
h = len(te) // 2
for c in cfgs:
    res[c]["test_first_half"] = round(ap(te.isFraud[:h], te[c][:h]), 4)
    res[c]["test_second_half"] = round(ap(te.isFraud[h:], te[c][h:]), 4)
print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))

t = time.time()
fit = D[D.split != "test"]
m = lgb.LGBMClassifier(n_estimators=2512, random_state=42, verbose=-1, **TUNED)
m.fit(fit[FEATS], fit.isFraud)
s = m.predict_proba(D.loc[D.split == "test", FEATS])[:, 1]
res["lgbm_none_train80_2512trees_test_pr_auc"] = round(ap(D.isFraud[D.split == "test"], s), 4)
res["lgbm_none_train80_seconds"] = round(time.time() - t)
print("train 80% (2512 cây) -> test PR-AUC", res["lgbm_none_train80_2512trees_test_pr_auc"],
      f"({res['lgbm_none_train80_seconds']}s)", flush=True)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
