"""10a. Dựng bảng feature causal 263 cột của notebook Kaggle "XGB Fraud with Magic", lưu parquet.

- Dữ liệu: train_transaction + train_identity (qua `common.load_data`, đã sắp theo TransactionDT). Không dùng
  test Kaggle.
- Chia theo thời gian: 70% đầu = train, 10% kế = val, 20% cuối = test (cắt theo vị trí sau khi sắp).
- `KaggleEncoder` (bảng mã cột chuỗi, min từng cột số, bảng mã cột ghép) fit CHỈ trên phần train.
  Giá trị chưa thấy ở val/test thành mã -1 (giống ô thiếu).
- Feature nhóm (tần suất, mean/std, nunique theo card1, card1_addr1, uid...) tính CAUSAL bằng
  `kaggle_state.replay`: dòng i chỉ dùng các giao dịch từ đầu tới chính nó (không dùng nhãn).
- Parquet tự đủ cho notebook GRU sau này: 263 cột feature + TransactionID, TransactionDT (gốc), isFraud,
  uid (khóa dựng chuỗi, KHÔNG phải feature), split.

Chạy từ pilot/:  ../.venv/bin/python -u 10a_build_causal.py > results/10a_build_causal.log 2>&1
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PILOT_DIR = Path.cwd()
ROOT = PILOT_DIR.parent
assert PILOT_DIR.name == "pilot" and (ROOT / "common").is_dir(), "Phải chạy script với cwd = pilot/"
sys.path.insert(0, str(ROOT))

from common import TARGET, TIME_COL, load_data  # noqa: E402
from src.features import kaggle as K  # noqa: E402
from src.features import kaggle_state as S  # noqa: E402

OUT = PILOT_DIR / "cache" / "kaggle263_causal.parquet"
META = PILOT_DIR / "cache" / "kaggle263_causal.meta.json"
TRAIN_FRAC, VAL_FRAC = 0.7, 0.1
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


df = load_data("train")
assert df[TIME_COL].is_monotonic_increasing
n = len(df)
n_tr, n_va = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
split = np.array(["train"] * n_tr + ["val"] * (n_va - n_tr) + ["test"] * (n - n_va))
log(f"{n:,} dòng | train {n_tr:,} | val {n_va - n_tr:,} | test {n - n_va:,}")

enc = K.KaggleEncoder().fit([df.iloc[:n_tr]])
log("encoder fit trên train:", {c: len(v) for c, v in enc.combo_labels.items()})
base = enc.encode(df)
log("encode xong", base.shape)

t = time.time()
R = S.replay(base)
log(f"replay causal {n:,} dòng sau {time.time() - t:.0f}s")
X = K.assemble(base, R)
assert list(X.columns) == K.feature_names() and X.shape[1] == 263

out = X.copy()
out["TransactionID"] = df["TransactionID"].to_numpy()
out[TIME_COL] = df[TIME_COL].to_numpy()          # thời gian gốc (cột TransactionDT không nằm trong 263 cột)
out[TARGET] = df[TARGET].astype("int8").to_numpy()
out["uid"] = base["_k_uid"].to_numpy()           # card1_addr1_D1n — chỉ là khóa, không phải feature
out["split"] = pd.Categorical(split, categories=["train", "val", "test"])
del X, R, base
gc.collect()

OUT.parent.mkdir(exist_ok=True)
out.to_parquet(OUT, index=False)
meta = {
    "rows": n, "n_train": n_tr, "n_val": n_va - n_tr, "n_test": n - n_va,
    "fraud_rate": {s: float(out.loc[out["split"] == s, TARGET].mean()) for s in ("train", "val", "test")},
    "features": K.feature_names(),
    "extra_cols": ["TransactionID", TIME_COL, TARGET, "uid", "split"],
    "encoder_fit_on": "train (70% đầu)",
    "group_features": "causal (kaggle_state.replay, tính tới và gồm chính giao dịch)",
    "missing_code": -1,
    "n_uid": int(out["uid"].nunique()),
}
META.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
log(f"ghi {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)", meta["fraud_rate"], "uid:", meta["n_uid"])
