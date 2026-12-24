"""13a. Dựng cache cho hai bộ feature của bảng so sánh "3 bộ feature × 5 mô hình" (pilot 13).

- `raw431`: 431 cột gốc qua `common.BasePreprocessor` (cột chuỗi -> mã số nguyên, giữ NaN).
- `combo4_330`: cấu hình `combo_4_all_v_reduce` của `07_tuned_plus_features.ipynb`:
  `F.FEPipeline(TIME_AMT + UID_PAST, freq=True, vreduce=True)`.

Hợp đồng định dạng (session luồng GPU đọc đúng mô tả này):
- Cùng thứ tự dòng và cùng cách chia như `10a_build_causal.py`: sắp theo TransactionDT, 70% đầu train,
  10% kế val, 20% cuối test. `TransactionID` và `split` được assert trùng từng dòng với
  `cache/kaggle263_causal.parquet`.
- Cột: feature (float32, ô thiếu NaN, cột chuỗi là mã số nguyên dạng float với bảng mã fit trên train,
  giá trị chưa thấy -> NaN) + TransactionID, TransactionDT, isFraud, uid (lấy nguyên từ kaggle263), split.
- Meta: features, cat_cols, missing_code = null (NaN), rows, n_train, n_val, n_test. Meta ghi SAU parquet.
- Mọi bước cần fit (bảng mã, FreqEncoder, VReducer) chỉ fit trên 70% train. `past_features` tính trên
  toàn bảng đã sắp theo thời gian (chỉ nhìn quá khứ, không dùng nhãn).

Chạy từ pilot/:  ../.venv/bin/python -u 13a_build_matrix_cache.py > results/13a_build_matrix_cache.log 2>&1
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
sys.path.insert(0, str(PILOT_DIR))

from common import TARGET, TIME_COL, BasePreprocessor, load_data  # noqa: E402
import features as F  # noqa: E402

CACHE = PILOT_DIR / "cache"
REF = CACHE / "kaggle263_causal.parquet"
TRAIN_FRAC, VAL_FRAC = 0.7, 0.1
# Cột số mang nghĩa mã (không phải chuỗi nên BasePreprocessor giữ nguyên giá trị gốc, KHÔNG phải mã 0..K-1).
# Ghi riêng trong meta để mô hình nào muốn coi chúng là phân loại thì tự xử lý.
NUMERIC_CODE_COLS = ["card1", "card2", "card3", "card5", "addr1", "addr2",
                     "id_13", "id_17", "id_18", "id_19", "id_20"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


df = load_data("train")
assert df[TIME_COL].is_monotonic_increasing
n = len(df)
n_tr, n_va = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
split = np.array(["train"] * n_tr + ["val"] * (n_va - n_tr) + ["test"] * (n - n_va))
log(f"{n:,} dòng | train {n_tr:,} | val {n_va - n_tr:,} | test {n - n_va:,}")

ref = pd.read_parquet(REF, columns=["TransactionID", "split", "uid"])
assert len(ref) == n
assert (ref["TransactionID"].to_numpy() == df["TransactionID"].to_numpy()).all(), "thứ tự dòng khác kaggle263"
assert (ref["split"].astype(str).to_numpy() == split).all(), "cách chia khác kaggle263"
assert n_tr == 413_378
log("TransactionID và split trùng từng dòng với kaggle263_causal.parquet")


def write(name: str, X: pd.DataFrame, cat_cols: list[str], expect: int, extra_meta: dict):
    feats = list(X.columns)
    if len(feats) != expect:
        log(f"!! {name}: {len(feats)} cột feature, KHÁC số dự kiến {expect} (giữ số thực tế, không ép)")
    else:
        log(f"{name}: {len(feats)} cột feature (đúng dự kiến)")
    assert all(X[c].dtype == np.float32 for c in feats)
    out = X.copy()
    out["TransactionID"] = df["TransactionID"].to_numpy()
    out[TIME_COL] = df[TIME_COL].to_numpy()
    out[TARGET] = df[TARGET].astype("int8").to_numpy()
    out["uid"] = ref["uid"].to_numpy()
    out["split"] = pd.Categorical(split, categories=["train", "val", "test"])
    # kiểm lại sau khi ghép
    assert (out["TransactionID"].to_numpy() == ref["TransactionID"].to_numpy()).all()
    assert (out["split"].astype(str).to_numpy() == ref["split"].astype(str).to_numpy()).all()
    path, meta_path = CACHE / f"{name}.parquet", CACHE / f"{name}.meta.json"
    if meta_path.exists():
        meta_path.unlink()          # meta là tín hiệu "sẵn sàng": xoá trước khi ghi lại parquet
    out.to_parquet(path, index=False)
    # đọc lại phần khoá để chắc parquet ghi đủ
    chk = pd.read_parquet(path, columns=["TransactionID", "split"])
    assert len(chk) == n and (chk["TransactionID"].to_numpy() == ref["TransactionID"].to_numpy()).all()
    meta = {
        "features": feats,
        "cat_cols": [c for c in cat_cols if c in feats],
        "numeric_code_cols": [c for c in NUMERIC_CODE_COLS if c in feats],
        "missing_code": None,
        "rows": n, "n_train": n_tr, "n_val": n_va - n_tr, "n_test": n - n_va,
        "fraud_rate": {s: float(out.loc[out["split"] == s, TARGET].mean()) for s in ("train", "val", "test")},
        "extra_cols": ["TransactionID", TIME_COL, TARGET, "uid", "split"],
        "fit_on": "train (70% đầu)",
        **extra_meta,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    log(f"ghi {path.name} ({path.stat().st_size / 1e6:.0f} MB) rồi {meta_path.name}; "
        f"cat_cols {len(meta['cat_cols'])}, fraud {meta['fraud_rate']}")
    del out, chk
    gc.collect()


# ---------------------------------------------------------------- raw431
prep = BasePreprocessor().fit(df.iloc[:n_tr])
X = prep.transform(df)
write("raw431", X, prep.cat_cols, 431,
      {"recipe": "common.BasePreprocessor() fit trên train; cột chuỗi -> mã 0..K-1 (float), chưa thấy/thiếu -> NaN"})
del X, prep
gc.collect()

# ---------------------------------------------------------------- combo4_330
t = time.time()
extra = pd.concat([F.time_features(df), F.amount_features(df), F.past_features(df)], axis=1)
log(f"time/amount/past features {extra.shape} sau {time.time() - t:.0f}s")
df = pd.concat([df, extra], axis=1)
del extra
gc.collect()
TIME_AMT = ["fe_hour", "fe_dow", "fe_amt_log", "fe_amt_cents", "fe_amt_decimals"]
UID_PAST = [c for c in df.columns if c.startswith("fe_uid_") or c.startswith("fe_card1_")]
log(f"TIME_AMT {len(TIME_AMT)} cột, UID_PAST {len(UID_PAST)} cột")
pipe = F.FEPipeline(TIME_AMT + UID_PAST, freq=True, vreduce=True).fit(df.iloc[:n_tr])
log(f"VReducer (fit trên 70% train): giữ {len(pipe.vred.keep)}/{len(pipe.vred.v_cols)} cột V")
X = pipe.transform(df)
write("combo4_330", X, pipe.prep.cat_cols, 330,
      {"recipe": "features.FEPipeline(TIME_AMT + UID_PAST, freq=True, vreduce=True) fit trên train "
                 "(combo_4_all_v_reduce của pilot 07)",
       "v_kept": len(pipe.vred.keep), "v_total": len(pipe.vred.v_cols)})
log("xong")
