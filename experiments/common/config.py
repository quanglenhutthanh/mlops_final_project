"""Cấu hình dùng chung cho cả nhóm. Muốn sửa file này phải báo cả nhóm."""
from pathlib import Path

# Thư mục gốc của project. Trong repo, `common/` nằm ở `experiments/common/` nên phải lùi thêm một cấp.
# Nơi khác (ví dụ Kaggle, notebook 02 chép `common/` vào thư mục làm việc) thì là thư mục chứa `common/`.
_PARENT = Path(__file__).resolve().parent.parent
ROOT = _PARENT.parent if _PARENT.name == "experiments" else _PARENT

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
