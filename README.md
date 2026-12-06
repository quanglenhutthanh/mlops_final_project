# Xử lý Imbalance — IEEE-CIS Fraud Detection

So sánh 4 hướng xử lý mất cân bằng lớp (fraud khoảng 3,5%) trên cùng một quy trình, rồi chọn cách tốt nhất.

## Cấu trúc

```
Final Project/
├── ieee-fraud-detection/    # dữ liệu gốc Kaggle (không sửa)
├── common/                  # code DÙNG CHUNG, sửa phải báo cả nhóm
│   ├── config.py            # đường dẫn, SEED, tỉ lệ validation, số fold
│   ├── data.py              # load_data, time_split, time_folds, split_xy
│   ├── preprocess.py        # BasePreprocessor, DenseTransformer
│   └── evaluate.py          # evaluate, evaluate_time_cv, log_result, load_results, timer
├── 00_eda.ipynb             # khám phá dữ liệu, đọc trước khi làm thí nghiệm
├── 00_baseline.ipynb        # LightGBM mặc định — chạy đầu tiên
├── 01_supervised.ipynb
├── 02_reconstruction.ipynb
├── 03_one_class.ipynb
├── 04_smote.ipynb
├── cache/                   # tự sinh: dữ liệu đã nối, đọc nhanh
└── results/results.csv      # tự sinh: bảng kết quả chung
```

## Cài đặt

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Trên macOS, LightGBM cần OpenMP: `brew install libomp`.

Dữ liệu không có trong repo: tải từ [Kaggle IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) và giải nén vào thư mục `ieee-fraud-detection/` ở gốc project.

## Thứ tự làm việc

1. Chạy `00_baseline.ipynb` một lần: tạo cache dữ liệu và dòng baseline.
2. Mỗi người làm notebook của hướng mình (01–04).
3. Mỗi biến thể ghi một dòng bằng `log_result(...)`; xem bảng chung bằng `load_results()`.

## Quy ước

- **Chia dữ liệu theo thời gian** (`TransactionDT`): 80% đầu train, 20% sau validation. Không chia ngẫu nhiên.
- **Mọi bước cần `fit`** (impute, scale, resample, model) chỉ fit trên train.
- **`y_score` càng cao càng nghi là fraud.** IsolationForest / OneClassSVM: `-model.score_samples(X)`. Autoencoder: reconstruction error.
- **Metric chính là PR-AUC.** Không dùng Accuracy.
- `SEED = 42` cho mọi thí nghiệm.
- Code riêng của một hướng viết trong notebook đó, không sửa `common/`.
