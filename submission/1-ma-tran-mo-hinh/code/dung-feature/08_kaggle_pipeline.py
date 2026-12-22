"""08. Pipeline dữ liệu của notebook Kaggle "XGB Fraud with Magic" (Chris Deotte), đổi XGBoost -> LightGBM.

CẢNH BÁO — CÓ NHÌN TƯƠNG LAI: giống notebook gốc, label encoding, frequency encoding và mọi
thống kê nhóm (theo card1, card1_addr1, uid...) được tính trên train + test Kaggle GỘP LẠI.
Như vậy feature của một giao dịch dùng thông tin của các giao dịch sau nó (kể cả trong tập
validation và test Kaggle). Điều này trái quy tắc "chỉ fit trên train, chỉ nhìn quá khứ" của
`common/`, nên kết quả chỉ là mốc tham chiếu "kiểu Kaggle", KHÔNG đưa vào `src/`.

Chạy từ pilot/:
    ../.venv/bin/python 08_kaggle_pipeline.py            # train + đo (validation rồi CV)
    ../.venv/bin/python 08_kaggle_pipeline.py --check    # chỉ dựng feature và kiểm tra số cột
"""
import gc
import warnings
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# --- Thiết lập pilot (như ô đầu của 07_tuned_plus_features.ipynb) ---
PILOT_DIR = Path.cwd()
ROOT = PILOT_DIR.parent
assert PILOT_DIR.name == "pilot" and (ROOT / "common").is_dir(), "Phải chạy script với cwd = pilot/"
sys.path.insert(0, str(ROOT))

import common.config as _cfg  # noqa: E402
import common  # noqa: E402,F401
_ev = sys.modules["common.evaluate"]   # `common.evaluate` bị hàm evaluate() che tên
assert (_cfg.CACHE_DIR / "train.pkl").exists(), "Thiếu cache/train.pkl ở thư mục gốc"
_ev.RESULTS_DIR = PILOT_DIR / "results"
_ev.RESULTS_FILE = _ev.RESULTS_DIR / "results_kaggle.csv"

import lightgbm as lgb  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)   # cảnh báo frame phân mảnh khi thêm cột như notebook

from common import (SEED, TARGET, TIME_COL, evaluate, evaluate_time_cv,  # noqa: E402
                    load_data, log_result, time_folds, time_split, timer)

DM_DIR = Path("/Users/quang/Documents/1. Work/3. Data Mining/FinalProject")
TEST_DIR = DM_DIR / "ieee-fraud-detection"
NOTEBOOK = DM_DIR / "Refs" / "xgb-fraud-with-magic-0-9600.ipynb"

AUTHOR = "pilot"
LEAK_NOTE = "CÓ NHÌN TƯƠNG LAI: encoding và thống kê uid tính trên train + test Kaggle"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# =====================================================================================
# Cell 3 của notebook: danh sách cột
# =====================================================================================
str_type = ['ProductCD', 'card4', 'card6', 'P_emaildomain', 'R_emaildomain', 'M1', 'M2', 'M3', 'M4', 'M5',
            'M6', 'M7', 'M8', 'M9', 'id_12', 'id_15', 'id_16', 'id_23', 'id_27', 'id_28', 'id_29', 'id_30',
            'id_31', 'id_33', 'id_34', 'id_35', 'id_36', 'id_37', 'id_38', 'DeviceType', 'DeviceInfo']
str_type += ['id-12', 'id-15', 'id-16', 'id-23', 'id-27', 'id-28', 'id-29', 'id-30',
             'id-31', 'id-33', 'id-34', 'id-35', 'id-36', 'id-37', 'id-38']

cols = ['TransactionID', 'TransactionDT', 'TransactionAmt',
        'ProductCD', 'card1', 'card2', 'card3', 'card4', 'card5', 'card6',
        'addr1', 'addr2', 'dist1', 'dist2', 'P_emaildomain', 'R_emaildomain',
        'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11',
        'C12', 'C13', 'C14', 'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8',
        'D9', 'D10', 'D11', 'D12', 'D13', 'D14', 'D15', 'M1', 'M2', 'M3', 'M4',
        'M5', 'M6', 'M7', 'M8', 'M9']

v = [1, 3, 4, 6, 8, 11]
v += [13, 14, 17, 20, 23, 26, 27, 30]
v += [36, 37, 40, 41, 44, 47, 48]
v += [54, 56, 59, 62, 65, 67, 68, 70]
v += [76, 78, 80, 82, 86, 88, 89, 91]
v += [107, 108, 111, 115, 117, 120, 121, 123]
v += [124, 127, 129, 130, 136]
v += [138, 139, 142, 147, 156, 162]
v += [165, 160, 166]
v += [178, 176, 173, 182]
v += [187, 203, 205, 207, 215]
v += [169, 171, 175, 180, 185, 188, 198, 210, 209]
v += [218, 223, 224, 226, 228, 229, 235]
v += [240, 258, 257, 253, 252, 260, 261]
v += [264, 266, 267, 274, 277]
v += [220, 221, 234, 238, 250, 271]
v += [294, 284, 285, 286, 291, 297]
v += [303, 305, 307, 309, 310, 320]
v += [281, 283, 289, 296, 301, 314]
cols += ['V' + str(x) for x in v]

ID_COLS = ['id_0' + str(x) for x in range(1, 10)] + ['id_' + str(x) for x in range(10, 39)] + ['DeviceType', 'DeviceInfo']

dtypes = {}
for c in cols + ['id_0' + str(x) for x in range(1, 10)] + ['id_' + str(x) for x in range(10, 34)] + \
        ['id-0' + str(x) for x in range(1, 10)] + ['id-' + str(x) for x in range(10, 34)]:
    dtypes[c] = 'float32'
for c in str_type:
    dtypes[c] = 'category'


# =====================================================================================
# Cell 4: đọc dữ liệu
# =====================================================================================
def load_frames():
    """Train lấy từ common (đã sắp theo TransactionDT); test Kaggle đọc từ CSV như notebook."""
    df = load_data("train")
    assert df[TIME_COL].is_monotonic_increasing
    y = df[TARGET].astype(int).to_numpy()
    # bỏ TransactionID (notebook dùng nó làm index). Giữ thứ tự cột như trong file CSV, vì
    # read_csv(usecols=...) của notebook trả cột theo thứ tự file chứ không theo thứ tự danh sách v.
    wanted = set(cols[1:] + ID_COLS)
    keep = [c for c in df.columns if c in wanted]
    assert len(keep) == len(wanted) == 213, len(keep)
    X_train = df[keep].copy()
    # Notebook đọc mọi cột số bằng float32 (kể cả TransactionDT, card1) -> ép kiểu y hệt
    for c in X_train.columns:
        if X_train[c].dtype != object:
            X_train[c] = X_train[c].astype('float32')
    del df; gc.collect()

    X_test = pd.read_csv(TEST_DIR / 'test_transaction.csv', index_col='TransactionID', dtype=dtypes, usecols=cols)
    test_id = pd.read_csv(TEST_DIR / 'test_identity.csv', index_col='TransactionID', dtype=dtypes)
    test_id.columns = [c.replace('-', '_') for c in test_id.columns]   # id-01 -> id_01
    X_test = X_test.merge(test_id, how='left', left_index=True, right_index=True)
    del test_id; gc.collect()
    X_test = X_test[keep].reset_index(drop=True)
    # Cột chuỗi: train là object, test là category -> đưa test về object (factorize cho kết quả như nhau)
    for c in X_test.columns:
        if str(X_test[c].dtype) == 'category':
            X_test[c] = X_test[c].astype(object)
    assert list(X_train.columns) == list(X_test.columns)
    log('Train shape', X_train.shape, 'test shape', X_test.shape)
    return X_train, X_test, y


# =====================================================================================
# Cell 11: các hàm encode (giữ nguyên logic notebook)
# =====================================================================================
def encode_FE(df1, df2, cols):
    for col in cols:
        df = pd.concat([df1[col], df2[col]])
        vc = df.value_counts(dropna=True, normalize=True).to_dict()
        vc[-1] = -1
        nm = col + '_FE'
        df1[nm] = df1[col].map(vc).astype('float32')
        df2[nm] = df2[col].map(vc).astype('float32')


def encode_LE(col, train, test):
    df_comb = pd.concat([train[col], test[col]], axis=0)
    df_comb, _ = df_comb.factorize(sort=True)
    dt = 'int32' if df_comb.max() > 32000 else 'int16'
    train[col] = df_comb[:len(train)].astype(dt)
    test[col] = df_comb[len(train):].astype(dt)


def encode_AG(main_columns, uids, aggregations, train_df, test_df, fillna=True, usena=False):
    for main_column in main_columns:
        for col in uids:
            for agg_type in aggregations:
                new_col_name = main_column + '_' + col + '_' + agg_type
                temp_df = pd.concat([train_df[[col, main_column]], test_df[[col, main_column]]])
                if usena:
                    temp_df.loc[temp_df[main_column] == -1, main_column] = np.nan
                temp_df = temp_df.groupby([col])[main_column].agg([agg_type]).reset_index().rename(
                    columns={agg_type: new_col_name})
                temp_df.index = list(temp_df[col])
                temp_df = temp_df[new_col_name].to_dict()
                train_df[new_col_name] = train_df[col].map(temp_df).astype('float32')
                test_df[new_col_name] = test_df[col].map(temp_df).astype('float32')
                if fillna:
                    train_df[new_col_name] = train_df[new_col_name].fillna(-1)
                    test_df[new_col_name] = test_df[new_col_name].fillna(-1)


def encode_CB(col1, col2, df1, df2):
    nm = col1 + '_' + col2
    df1[nm] = df1[col1].astype(str) + '_' + df1[col2].astype(str)
    df2[nm] = df2[col1].astype(str) + '_' + df2[col2].astype(str)
    encode_LE(nm, df1, df2)


def encode_AG2(main_columns, uids, train_df, test_df):
    for main_column in main_columns:
        for col in uids:
            comb = pd.concat([train_df[[col] + [main_column]], test_df[[col] + [main_column]]], axis=0)
            mp = comb.groupby(col)[main_column].agg(['nunique'])['nunique'].to_dict()
            train_df[col + '_' + main_column + '_ct'] = train_df[col].map(mp).astype('float32')
            test_df[col + '_' + main_column + '_ct'] = test_df[col].map(mp).astype('float32')


def drop_list(columns, magic):
    """Cell 15 / cell 32: loại cột."""
    out = list(columns)
    out.remove('TransactionDT')
    for c in ['D6', 'D7', 'D8', 'D9', 'D12', 'D13', 'D14']:
        out.remove(c)
    if magic:
        for c in ['DT_M', 'day', 'uid']:      # 'oof' không tồn tại ở đây (notebook thêm ở cell 24)
            out.remove(c)
    for c in ['C3', 'M5', 'id_08', 'id_33']:
        out.remove(c)
    for c in ['card4', 'id_07', 'id_14', 'id_21', 'id_30', 'id_32', 'id_34']:
        out.remove(c)
    for c in ['id_' + str(x) for x in range(22, 28)]:
        out.remove(c)
    return out


def build_features():
    X_train, X_test, y = load_frames()

    # Cell 7: chuẩn hóa D (TransactionDT là float32 như notebook)
    for i in range(1, 16):
        if i in [1, 2, 3, 5, 9]:
            continue
        X_train['D' + str(i)] = X_train['D' + str(i)] - X_train.TransactionDT / np.float32(24 * 60 * 60)
        X_test['D' + str(i)] = X_test['D' + str(i)] - X_test.TransactionDT / np.float32(24 * 60 * 60)

    # Cell 9: label encode cột phân loại trên train + test; cột số trừ min chung, NaN -> -1
    for f in X_train.columns:
        if X_train[f].dtype == object:
            df_comb = pd.concat([X_train[f], X_test[f]], axis=0)
            df_comb, _ = df_comb.factorize(sort=True)
            assert df_comb.max() <= 32000, f
            X_train[f] = df_comb[:len(X_train)].astype('int16')
            X_test[f] = df_comb[len(X_train):].astype('int16')
        elif f not in ['TransactionAmt', 'TransactionDT']:
            mn = np.min((X_train[f].min(), X_test[f].min()))
            X_train[f] = (X_train[f] - np.float32(mn)).fillna(-1)
            X_test[f] = (X_test[f] - np.float32(mn)).fillna(-1)
    gc.collect()

    # Cell 13: 28 feature cơ bản
    X_train['cents'] = (X_train['TransactionAmt'] - np.floor(X_train['TransactionAmt'])).astype('float32')
    X_test['cents'] = (X_test['TransactionAmt'] - np.floor(X_test['TransactionAmt'])).astype('float32')
    encode_FE(X_train, X_test, ['addr1', 'card1', 'card2', 'card3', 'P_emaildomain'])
    encode_CB('card1', 'addr1', X_train, X_test)
    encode_CB('card1_addr1', 'P_emaildomain', X_train, X_test)
    encode_FE(X_train, X_test, ['card1_addr1', 'card1_addr1_P_emaildomain'])
    encode_AG(['TransactionAmt', 'D9', 'D11'], ['card1', 'card1_addr1', 'card1_addr1_P_emaildomain'],
              ['mean', 'std'], X_train, X_test, usena=True)
    cols216 = drop_list(X_train.columns, magic=False)
    log('Không magic:', len(cols216), 'cột')
    assert len(cols216) == 216, len(cols216)

    # Cell 22: DT_M (tháng). Viết vector hóa, cùng kết quả với .apply(timedelta) của notebook
    START_DATE = pd.Timestamp('2017-11-30')
    for X in (X_train, X_test):
        dt = START_DATE + pd.to_timedelta(X['TransactionDT'].astype('float64'), unit='s')
        X['DT_M'] = (dt.dt.year - 2017) * 12 + dt.dt.month

    # Cell 29: uid
    for X in (X_train, X_test):
        X['day'] = X.TransactionDT / (24 * 60 * 60)
        X['uid'] = X.card1_addr1.astype(str) + '_' + np.floor(X.day - X.D1).astype(str)

    # Cell 31: 47 feature magic
    encode_FE(X_train, X_test, ['uid'])
    encode_AG(['TransactionAmt', 'D4', 'D9', 'D10', 'D15'], ['uid'], ['mean', 'std'], X_train, X_test, fillna=True, usena=True)
    encode_AG(['C' + str(x) for x in range(1, 15) if x != 3], ['uid'], ['mean'], X_train, X_test, fillna=True, usena=True)
    encode_AG(['M' + str(x) for x in range(1, 10)], ['uid'], ['mean'], X_train, X_test, fillna=True, usena=True)
    encode_AG2(['P_emaildomain', 'dist1', 'DT_M', 'id_02', 'cents'], ['uid'], X_train, X_test)
    encode_AG(['C14'], ['uid'], ['std'], X_train, X_test, fillna=True, usena=True)
    encode_AG2(['C13', 'V314'], ['uid'], X_train, X_test)
    encode_AG2(['V127', 'V136', 'V309', 'V307', 'V320'], ['uid'], X_train, X_test)
    X_train['outsider15'] = (np.abs(X_train.D1 - X_train.D15) > 3).astype('int8')
    X_test['outsider15'] = (np.abs(X_test.D1 - X_test.D15) > 3).astype('int8')
    cols263 = drop_list(X_train.columns, magic=True)
    log('Có magic:', len(cols263), 'cột')
    assert len(cols263) == 263, len(cols263)

    del X_test; gc.collect()
    X_train = X_train[cols263]   # bỏ TransactionDT, uid (chuỗi), ... để giảm RAM
    gc.collect()
    return X_train, y, cols216, cols263


def notebook_cols(cell_idx):
    """Danh sách cột notebook in ra ở cell 16 / 33 (để so khớp tên và thứ tự)."""
    nb = json.load(open(NOTEBOOK))
    for o in nb['cells'][cell_idx]['outputs']:
        if 'data' in o and 'text/plain' in o['data']:
            txt = ''.join(o['data']['text/plain'])
            return [s.strip("' ") for s in txt[txt.index('[') + 1: txt.rindex(']')].replace('\n', '').split(',')]


# =====================================================================================
# Mô hình: nguyên fit_tuned + TUNED của pilot 07
# =====================================================================================
TUNED = dict(learning_rate=0.03, num_leaves=255, min_child_samples=100,
             colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=1.0)
INNER_FRAC = 0.2
MAX_TREES = 3000
PATIENCE = 100


def fit_tuned(X, y, params, verbose=False):
    """Chọn số cây bằng dừng sớm trên 20% cuối của CHÍNH tập train truyền vào, rồi train lại trên toàn bộ."""
    cut = int(len(X) * (1 - INNER_FRAC))
    inner = lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_estimators=MAX_TREES,
                               metric="average_precision", **params)
    inner.fit(X.iloc[:cut], y[:cut], eval_X=X.iloc[cut:], eval_y=y[cut:],
              callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    best_iter = inner.best_iteration_
    n_trees = int(round(best_iter / (1 - INNER_FRAC)))
    if verbose:
        log(f"  dừng sớm: {best_iter} cây (PR-AUC tập trong = {inner.best_score_['valid_0']['average_precision']:.4f})"
            f" -> train lại {n_trees} cây")
    del inner
    final = lgb.LGBMClassifier(random_state=SEED, verbose=-1, n_estimators=n_trees, **params)
    final.fit(X, y)
    return final, best_iter


def notes_for(r, params):
    return (f"{r['n_cols']} cột. {LEAK_NOTE}. {r['note']}. Ô thiếu = -1 như notebook. Mô hình LightGBM {params}; "
            f"dừng sớm trên 20% cuối của train -> {r['best_iter']} cây, train lại {r['n_trees']} cây")


def main(check_only=False):
    t0 = time.time()
    with timer() as t_feat:
        X, y, cols216, cols263 = build_features()
    log(f"Dựng feature: {t_feat['seconds']} s; X {X.shape}, {X.memory_usage().sum() / 1e9:.2f} GB")

    if NOTEBOOK.exists():
        nb216, nb263 = notebook_cols(16), notebook_cols(33)
        log('Khớp tên + thứ tự cột với notebook:', nb216 == cols216, nb263 == cols263)
        assert nb216 == cols216 and nb263 == cols263
    if check_only:
        print(X[cols263].describe().T.head(60).to_string())
        return

    # Cách chia giống hệt pilot 07: time_split(df) và time_folds(df) trên bảng đã sắp theo thời gian
    df_t = load_data("train")[[TIME_COL]]
    df_t["_pos"] = np.arange(len(df_t))
    tr_pos = time_split(df_t)[0]["_pos"].to_numpy()
    va_pos = time_split(df_t)[1]["_pos"].to_numpy()
    folds = time_folds(df_t)
    del df_t
    y_train, y_valid = y[tr_pos], y[va_pos]
    log(f"train {len(tr_pos):,} dòng, valid {len(va_pos):,} dòng; fraud train = {y_train.mean():.2%}, valid = {y_valid.mean():.2%}")

    VARIANTS = [
        ("kaggle_216_no_magic", cols216, "216 cột: pipeline notebook Kaggle trước magic (cell 7-13, cột cơ bản + 28 feature)"),
        ("kaggle_263_magic", cols263, "263 cột: như trên + 47 feature magic theo uid (cell 22-31)"),
    ]
    params = dict(TUNED)

    # --- Pha 1: validation cho cả hai biến thể (ghi ngay vào CSV, CV điền thêm ở pha 2) ---
    if _ev.RESULTS_FILE.exists():
        _ev.RESULTS_FILE.unlink()   # chạy lại từ đầu thì mỗi biến thể đúng một dòng
    rows = {}
    for name, fcols, note in VARIANTS:
        log(f"=== {name}: {note}")
        X_tr, X_va = X.iloc[tr_pos][fcols], X.iloc[va_pos][fcols]
        with timer() as t_fit:
            model, best_iter = fit_tuned(X_tr, y_train, params, verbose=True)
        with timer() as t_pred:
            y_score = model.predict_proba(X_va)[:, 1]
        metrics = evaluate(y_valid, y_score)
        rows[name] = dict(metrics=metrics, t_fit=t_fit["seconds"], t_pred=t_pred["seconds"],
                          best_iter=best_iter, n_trees=model.n_estimators, note=note, n_cols=len(fcols))
        del X_tr, X_va, model; gc.collect()
        log_result("kaggle", name, metrics, train_seconds=t_fit["seconds"], predict_seconds=t_pred["seconds"],
                   author=AUTHOR, notes=notes_for(rows[name], params))
        log(f"  {len(fcols)} cột | validation: PR-AUC = {metrics['pr_auc']:.4f}, ROC-AUC = {metrics['roc_auc']:.4f}, "
            f"recall@P0.5 = {metrics['recall_at_p0.5']:.4f} (train {t_fit['seconds']} s) | đã chạy {(time.time() - t0) / 60:.1f} phút")

    # --- Pha 2: CV 3 fold (feature đã tính sẵn, mỗi fold chỉ fit lại mô hình) ---
    for name, fcols, note in VARIANTS:
        r = rows[name]
        log(f"=== CV {name}")

        def fit_predict(X_f, y_f, X_v, fcols=fcols):
            m, _ = fit_tuned(X_f[fcols], y_f, params)
            return m.predict_proba(X_v[fcols])[:, 1]
        try:
            cv = evaluate_time_cv(fit_predict, X, y, folds)
        except Exception as e:   # CV hỏng vẫn giữ kết quả validation
            log("  CV lỗi:", repr(e))
            cv = {}
        log(f"  CV PR-AUC = {cv.get('cv_pr_auc_mean', float('nan')):.4f} | đã chạy {(time.time() - t0) / 60:.1f} phút")
        if cv:   # ghi CV vào dòng validation đã có của biến thể
            res = pd.read_csv(_ev.RESULTS_FILE)
            i = res.index[res["variant"] == name][-1]
            for k, val in cv.items():
                if k not in res.columns:
                    res[k] = pd.Series(dtype=object)
                res.loc[i, k] = str(val) if isinstance(val, list) else val
            front = [c for c in res.columns if c not in ("train_seconds", "predict_seconds", "author", "notes")]
            res[front + ["train_seconds", "predict_seconds", "author", "notes"]].to_csv(_ev.RESULTS_FILE, index=False)
    log(f"Xong sau {(time.time() - t0) / 60:.1f} phút. Kết quả: {_ev.RESULTS_FILE}")


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
