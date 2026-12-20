"""Cấu hình dùng chung cho cả nhóm. Muốn sửa file này phải báo cả nhóm."""
from pathlib import Path

# Thư mục gốc của project (thư mục chứa `common/`)
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "ieee-fraud-detection"   # dữ liệu gốc từ Kaggle
CACHE_DIR = ROOT / "cache"                 # bản đã nối + giảm bộ nhớ, đọc nhanh hơn CSV
RESULTS_DIR = ROOT / "results"             # nơi mọi notebook ghi kết quả

SEED = 42
TARGET = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"

# Tỉ lệ validation cuối theo thời gian và số fold thời gian để đo độ ổn định
VALID_FRAC = 0.2
N_TIME_FOLDS = 3

# Ngưỡng precision dùng cho metric "Recall @ Precision"
TARGET_PRECISION = 0.5
