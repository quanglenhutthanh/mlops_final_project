"""Single source of truth for the raw columns used by the pipeline and the API."""

TARGET = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"
AMOUNT_COL = "TransactionAmt"

# Raw categorical (string) inputs.
CATEGORICAL_FEATURES = [
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    *[f"M{i}" for i in range(1, 10)],
    *[f"id_{i}" for i in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38)],
    "DeviceType", "DeviceInfo",
]

V_FEATURES = [f"V{i}" for i in range(1, 340)]
IDENTITY_FEATURES = [*[f"id_{i:02d}" for i in range(1, 39)], "DeviceType", "DeviceInfo"]

# The 431 raw model inputs in the column order of the Kaggle files (transaction, then identity).
# The order matters: it is the column order of the feature matrix.
MODEL_COLUMNS = [
    "TransactionAmt", "ProductCD", *[f"card{i}" for i in range(1, 7)], "addr1", "addr2", "dist1", "dist2",
    "P_emaildomain", "R_emaildomain",
    *[f"C{i}" for i in range(1, 15)], *[f"D{i}" for i in range(1, 16)], *[f"M{i}" for i in range(1, 10)],
    *V_FEATURES, *IDENTITY_FEATURES,
]
# Raw numeric inputs. card*/addr* and some id_* are anonymised codes stored as numbers.
NUMERIC_FEATURES = [c for c in MODEL_COLUMNS if c not in set(CATEGORICAL_FEATURES)]
# Numbers that are really codes: categories for the linear model, plain numbers for the others.
NUMERIC_CODE_FEATURES = ["card1", "card2", "card3", "card5", "addr1", "addr2",
                         "id_13", "id_17", "id_18", "id_19", "id_20"]
RAW_FEATURES = [TIME_COL, *MODEL_COLUMNS]

# Past-only aggregates per approximate customer (uid) and per card1, computed at ingestion
# (fraud.features.history). The API accepts them as optional inputs; it does not compute them.
_HISTORY_STATS = ["cnt_prev", "dt_since_prev", "amt_mean_prev", "amt_ratio_prev", "days_since_first"]
HISTORY_DISTINCT_COLUMNS = {
    "uid": ["P_emaildomain", "R_emaildomain", "DeviceInfo", "dist1"],  # addr1 is part of uid
    "card1": ["P_emaildomain", "R_emaildomain", "DeviceInfo", "addr1", "dist1"],
}
HISTORY_FEATURES = [
    f"fe_{key}_{name}"
    for key, distinct in HISTORY_DISTINCT_COLUMNS.items()
    for name in [*_HISTORY_STATS, *[f"nuniq_prev_{c}" for c in distinct]]
]

# Everything the feature builder reads and the API accepts.
INPUT_FEATURES = [*RAW_FEATURES, *HISTORY_FEATURES]
REQUIRED_TRAIN_COLUMNS = [ID_COL, TARGET, TIME_COL, AMOUNT_COL, "ProductCD"]
KNOWN_PRODUCT_CODES = {"W", "C", "R", "H", "S"}

# Columns used as *proxy* sensitive attributes in the fairness analysis.
FAIRNESS_ATTRIBUTES = ["card6", "card4", "DeviceType", "ProductCD", "email_group", "amount_bucket"]

# Features whose live distribution is compared with the training reference.
DRIFT_NUMERIC = ["TransactionAmt", "C1", "D1", "dist1"]
DRIFT_CATEGORICAL = ["ProductCD", "card6", "DeviceType"]
