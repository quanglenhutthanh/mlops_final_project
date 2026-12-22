"""Single source of truth for the raw columns used by the pipeline and the API."""

TARGET = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"
AMOUNT_COL = "TransactionAmt"

# Raw numeric inputs (IEEE-CIS naming). card*/addr* are anonymised codes.
NUMERIC_FEATURES = [
    "TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1",
    *[f"C{i}" for i in range(1, 15)],
    "D1", "D2", "D3", "D4", "D10", "D11", "D15",
]

# Raw categorical inputs.
CATEGORICAL_FEATURES = [
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    *[f"M{i}" for i in range(1, 10)],
    "DeviceType",
]

RAW_FEATURES = [TIME_COL, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
REQUIRED_TRAIN_COLUMNS = [ID_COL, TARGET, TIME_COL, AMOUNT_COL, "ProductCD"]
KNOWN_PRODUCT_CODES = {"W", "C", "R", "H", "S"}

# Columns used as *proxy* sensitive attributes in the fairness analysis.
FAIRNESS_ATTRIBUTES = ["card6", "card4", "DeviceType", "ProductCD", "email_group", "amount_bucket"]

# Features whose live distribution is compared with the training reference.
DRIFT_NUMERIC = ["TransactionAmt", "C1", "D1", "dist1"]
DRIFT_CATEGORICAL = ["ProductCD", "card6", "DeviceType"]
