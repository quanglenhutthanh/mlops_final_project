# Fraud Detection — IEEE-CIS (DDM501 Final Project)

Đồ án cuối môn DDM501: hệ thống phát hiện giao dịch gian lận trên bộ dữ liệu [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection).

Repo gồm ba phần:

- **Mô hình final và pipeline MLOps** trong `fraud-detection/`: 325 feature, năm mô hình (Logistic Regression, Random Forest, LightGBM, MLP, GRU), cổng kiểm định, API FastAPI, MLflow, Prometheus và Grafana, Docker, CI/CD bằng GitHub Actions (`.github/workflows/ci.yml`). Cách cài đặt và chạy hệ thống: [fraud-detection/README.md](fraud-detection/README.md).
- **Thực nghiệm làm nguồn cho số liệu trên slide** trong `experiments/`, kèm báo cáo `experiments/BAO-CAO.md`.
- **Giai đoạn khám phá ban đầu** ở gốc repo: notebook EDA, baseline và khung so sánh bốn hướng xử lý mất cân bằng lớp (fraud chỉ chiếm 3,5% số giao dịch, tỉ lệ 1:28). Phần lớn README này mô tả giai đoạn đó.

Kiến trúc hệ thống: [ARCHITECTURE.md](ARCHITECTURE.md). Thành viên, vai trò và quy trình đóng góp: [CONTRIBUTING.md](CONTRIBUTING.md).

Slide thuyết trình là `slide_draft.pdf`, file nguồn ở `slides/`.

## Mục lục

- [Dữ liệu](#dữ-liệu)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Các notebook](#các-notebook)
- [Module dùng chung `common/`](#module-dùng-chung-common)
- [Quy trình làm việc](#quy-trình-làm-việc)
- [Quy ước bắt buộc](#quy-ước-bắt-buộc)
- [Bảng kết quả](#bảng-kết-quả)
- [Số liệu trên slide lấy từ đâu](#số-liệu-trên-slide-lấy-từ-đâu)

## Dữ liệu

| | |
|---|---|
| Nguồn | Kaggle IEEE-CIS Fraud Detection (dữ liệu giao dịch thật của Vesta) |
| Train | 590.540 giao dịch, 434 cột, trải 182 ngày |
| Nhãn | `isFraud`: 20.663 fraud (3,50%) |
| Bảng | `*_transaction.csv` nối với `*_identity.csv` qua `TransactionID`; chỉ 24% giao dịch có identity |
| Thời gian | `TransactionDT` là số giây tính từ một mốc ẩn |
| Đặc điểm | 45% số ô bị thiếu; 31 cột kiểu chuỗi; 339 cột `V` ẩn danh |

Dữ liệu **không nằm trong repo** (file lớn, và luật cuộc thi không cho phát tán lại). Mỗi người tự tải từ Kaggle.

## Cấu trúc thư mục

```
.
├── common/                  # code DÙNG CHUNG, sửa phải báo cả nhóm
│   ├── config.py            # đường dẫn, SEED, tỉ lệ validation, số fold
│   ├── data.py              # đọc dữ liệu, chia theo thời gian
│   ├── preprocess.py        # tiền xử lý cơ bản
│   └── evaluate.py          # metric, fold thời gian, ghi kết quả
├── 00_eda.ipynb             # khám phá dữ liệu
├── 00_baseline.ipynb        # mốc so sánh: LightGBM mặc định
├── 01_supervised.ipynb      # hướng 1: cost-sensitive
├── 02_reconstruction.ipynb  # hướng 2: autoencoder
├── 03_one_class.ipynb       # hướng 3: phát hiện bất thường
├── 04_smote.ipynb           # hướng 4: resampling
├── results/results.csv      # bảng kết quả chung của cả nhóm
├── requirements.txt
├── ARCHITECTURE.md          # thiết kế hệ thống
├── CONTRIBUTING.md          # vai trò thành viên, quy trình đóng góp
├── .github/workflows/       # CI/CD
├── slide_draft.pdf          # slide thuyết trình
│
├── fraud-detection/         # mô hình final và pipeline MLOps (325 feature, năm mô hình)
├── experiments/             # thực nghiệm làm nguồn cho số liệu trên slide
│   ├── 1-ma-tran-mo-hinh/               # ma trận ba bộ feature × năm mô hình
│   ├── 2-full-pipeline/                 # chạy full pipeline của tác giả TAT-CTGAN
│   ├── 3-dieu-chinh-sau-full-pipeline/  # các điều chỉnh sau full pipeline, hai phép chẩn đoán
│   ├── 4-mo-hinh-final/                 # metadata và log của lần train final, notebook chọn cấu hình LightGBM
│   └── BAO-CAO.md                       # báo cáo thực nghiệm mà slide trích
├── slides/                  # file nguồn LaTeX của slide và hình
│
├── ieee-fraud-detection/    # (không có trong repo) dữ liệu Kaggle giải nén vào đây
├── cache/                   # (không có trong repo) tự sinh khi chạy notebook
└── .venv/                   # (không có trong repo) môi trường Python
```

## Cài đặt

Cần Python 3.10 trở lên và khoảng 4 GB ổ đĩa trống (dữ liệu giải nén 1,3 GB, cache 1,1 GB).

**1. Tạo môi trường và cài thư viện**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Trên macOS, LightGBM cần thêm OpenMP:

```bash
brew install libomp
```

**2. Đăng ký kernel cho Jupyter**

```bash
python -m ipykernel install --user --name ieee-fraud --display-name "Python (ieee-fraud)"
```

Khi mở notebook, chọn kernel **Python (ieee-fraud)**.

**3. Tải dữ liệu**

Tải từ [trang Data của cuộc thi](https://www.kaggle.com/c/ieee-fraud-detection/data) (cần tài khoản Kaggle và chấp nhận luật cuộc thi), rồi giải nén vào thư mục `ieee-fraud-detection/` ở gốc project:

```
ieee-fraud-detection/
├── train_transaction.csv
├── train_identity.csv
├── test_transaction.csv
├── test_identity.csv
└── sample_submission.csv
```

**4. Chạy thử**

Mở và chạy hết `00_baseline.ipynb`. Lần đầu mất vài phút vì phải đọc CSV và tạo `cache/train.pkl`; các lần sau đọc từ cache chỉ vài giây.

## Các notebook

Tên file bắt đầu bằng `00` là phần dùng chung, cả nhóm cùng đọc. `01`–`04` là khung của bốn hướng xử lý mất cân bằng; các notebook này chưa được thực hiện và không có số nào của chúng trên slide. Mô hình final đi theo hướng khác, xem `fraud-detection/`.

| Notebook | Mục đích | Trạng thái |
|---|---|---|
| `00_eda.ipynb` | Hiểu dữ liệu trước khi làm thí nghiệm | Đã chạy, có kết luận |
| `00_baseline.ipynb` | Mốc so sánh cho mọi hướng | Đã chạy |
| `01_supervised.ipynb` | Hướng 1: phạt nặng lỗi bỏ sót fraud | Khung, chưa thực hiện |
| `02_reconstruction.ipynb` | Hướng 2: autoencoder | Khung, chưa thực hiện |
| `03_one_class.ipynb` | Hướng 3: phát hiện bất thường | Khung, chưa thực hiện |
| `04_smote.ipynb` | Hướng 4: resampling | Khung, chưa thực hiện |

### `00_eda.ipynb` — Khám phá dữ liệu

Trả lời các câu hỏi ảnh hưởng tới cách xử lý imbalance. Chạy mất khoảng 3 phút.

| Mục | Câu hỏi | Kết quả chính |
|---|---|---|
| 1. Tổng quan | Bảng gồm những nhóm cột nào? | 10 nhóm cột; nhóm identity thiếu trung bình 84% |
| 2. Nhãn và thời gian | Tỉ lệ fraud có ổn định không? | Không: theo ngày dao động 1,1%–7,0%; tháng đầu chỉ 2,5% |
| 3. Giá trị thiếu | Thiếu bao nhiêu, có mang thông tin không? | 45% số ô thiếu; có identity thì fraud 8,0%, không có thì 2,1% |
| 4. Cột phân loại | Bao nhiêu giá trị, fraud chênh thế nào? | ProductCD C 11,7% so với W 2,0%; credit 6,7% so với debit 2,4% |
| 5. Cột số | Fraud có khác biệt với giao dịch bình thường không? | Không cột nào tách mạnh (AUC đơn biến cao nhất 0,745); fraud phần lớn nằm trong vùng giá trị bình thường |
| 6. Dư thừa nhóm V | 339 cột V có trùng lặp không? | Có: bỏ cột tương quan trên 0,9 còn 179 cột |
| 7. Train so với test | Đầu vào có lệch không? | Test sau train 30 ngày; phân bố đầu vào khá giống |
| 8. Kết luận | Ý nghĩa cho từng hướng | Bảng tổng hợp và khuyến nghị cho 4 hướng |

Mọi thành viên nên đọc mục 8 trước khi bắt đầu notebook của mình.

### `00_baseline.ipynb` — Mốc so sánh

LightGBM với tham số mặc định, **chưa xử lý imbalance**. Mọi phương pháp phải vượt mức này mới được coi là có tác dụng.

Notebook làm các bước: đọc dữ liệu, chia train/validation theo thời gian, tiền xử lý cơ bản, huấn luyện, đánh giá trên validation, đánh giá trên 3 fold thời gian, ghi kết quả vào `results/results.csv`.

Kết quả hiện tại:

| Metric | Giá trị |
|---|---|
| PR-AUC (validation) | 0,516 |
| ROC-AUC | 0,903 |
| Recall tại Precision 0,5 | 0,493 |
| F1 tốt nhất | 0,505 (precision 0,60, recall 0,44) |
| PR-AUC qua 3 fold thời gian | 0,536 ± 0,021 |
| Thời gian train | khoảng 11 giây |

Một phương pháp chỉ được coi là tốt hơn baseline khi PR-AUC tăng rõ hơn độ lệch giữa các fold (khoảng 0,02).

### `01`–`04` — Bốn hướng xử lý imbalance

Bốn notebook có cùng cấu trúc 6 mục, để ghép lại so sánh được:

1. **Tìm hiểu lý thuyết:** trả lời 5 câu hỏi chung (cơ chế, giả định, ưu nhược điểm, có chạy được trên dữ liệu này không, siêu tham số quan trọng).
2. **Dữ liệu:** đọc và chia qua `common/` (đã viết sẵn).
3. **Thí nghiệm:** mỗi biến thể một ô; có sẵn một ví dụ khởi đầu và các chỗ `TODO`.
4. **Độ ổn định:** viết hàm `fit_predict` rồi chạy trên 3 fold thời gian.
5. **Ghi kết quả:** gọi `log_result(...)`.
6. **Nhận xét:** phương pháp có hiệu quả không, vì sao, kết hợp được với hướng nào.

Nội dung riêng của từng hướng:

| Notebook | Ý tưởng | Biến thể gợi ý | Lưu ý từ EDA |
|---|---|---|---|
| `01_supervised` | Giữ nguyên dữ liệu, phạt nặng hơn khi mô hình bỏ sót fraud | `scale_pos_weight`, `is_unbalance`, `class_weight`, Focal Loss, chỉnh ngưỡng, Balanced Random Forest, EasyEnsemble | `scale_pos_weight` khởi điểm khoảng 28. Tín hiệu nằm ở tương tác giữa nhiều cột yếu, hợp với mô hình cây |
| `02_reconstruction` | Chỉ học giao dịch bình thường; tái tạo kém thì nghi là fraud. Điểm số = reconstruction error | Autoencoder, Denoising AE, VAE (PyTorch) | Điền median cho 45% số ô tạo nhiều giá trị giả; nên thêm cột chỉ báo thiếu và giảm chiều nhóm V |
| `03_one_class` | Học vùng bình thường, điểm nằm ngoài là bất thường | Isolation Forest, One-Class SVM / `SGDOneClassSVM`, LOF, Deep SVDD | Rủi ro cao: fraud phần lớn không "lạ" trên từng cột. One-Class SVM cần subsample |
| `04_smote` | Cân bằng lại tập train trước khi huấn luyện | Random Over/Under-sampling, SMOTE, SMOTE-NC, Borderline-SMOTE, ADASYN, SMOTE+Tomek, SMOTE+ENN | Không nội suy trên cột mã phân loại (`card1`, `addr1`); chỉ resample trên train |

Notebook `02`, `03`, `04` dùng thêm `DenseTransformer` (điền median và chuẩn hoá) vì các phương pháp này không chịu được NaN.

## Module dùng chung `common/`

Mọi notebook lấy dữ liệu và đánh giá qua module này. Nhờ vậy kết quả của 4 người so sánh được với nhau.

```python
from common import (load_data, time_split, time_folds, split_xy,
                    BasePreprocessor, DenseTransformer,
                    evaluate, evaluate_time_cv, log_result, load_results, timer)
```

| Hàm / lớp | Tác dụng |
|---|---|
| `load_data("train")` | Đọc transaction + identity đã nối, sắp theo thời gian; tự tạo và dùng cache |
| `time_split(df)` | Chia 80% đầu làm train, 20% sau làm validation theo `TransactionDT` |
| `time_folds(df)` | 3 fold thời gian kiểu expanding window, để đo độ ổn định |
| `split_xy(df)` | Tách nhãn `isFraud` khỏi bảng, trả về `(X, y)` |
| `BasePreprocessor` | Chọn feature, mã hoá cột chuỗi thành số; NaN giữ nguyên |
| `DenseTransformer` | Điền median + chuẩn hoá, cho các phương pháp không chịu được NaN |
| `evaluate(y_true, y_score)` | Tính PR-AUC, ROC-AUC, Recall tại Precision 0,5, F1 tốt nhất |
| `evaluate_time_cv(fit_predict, X, y, folds)` | Chạy một phương pháp trên các fold, trả về trung bình và độ lệch chuẩn PR-AUC |
| `timer()` | Đo thời gian một khối lệnh |
| `log_result(...)` | Ghi thêm một dòng vào `results/results.csv` |
| `load_results()` | Đọc bảng kết quả chung, sắp theo PR-AUC |

Ví dụ ngắn nhất:

```python
df = load_data("train")
train_df, valid_df = time_split(df)
X_train_raw, y_train = split_xy(train_df)
X_valid_raw, y_valid = split_xy(valid_df)

prep = BasePreprocessor().fit(X_train_raw)      # chỉ fit trên train
X_train, X_valid = prep.transform(X_train_raw), prep.transform(X_valid_raw)

with timer() as t:
    model.fit(X_train, y_train)
y_score = model.predict_proba(X_valid)[:, 1]

metrics = evaluate(y_valid, y_score)
log_result("supervised", "lgbm_scale_pos_weight=28", metrics,
           train_seconds=t["seconds"], author="Tên bạn")
```

Các tham số chung (seed, tỉ lệ validation, số fold) nằm trong `common/config.py`.

## Quy trình làm việc

1. Cài đặt theo mục [Cài đặt](#cài-đặt) và chạy `00_baseline.ipynb` một lần để tạo cache.
2. Đọc `00_eda.ipynb`, nhất là mục 8.
3. Mở notebook của hướng mình, điền `AUTHOR` ở ô đầu tiên.
4. Làm lần lượt 6 mục. Mỗi biến thể thử nghiệm ghi một dòng bằng `log_result(...)`.
5. Commit notebook và `results/results.csv` lên nhánh riêng, rồi tạo pull request vào `main`.

Về git:

- Mỗi người làm trên nhánh riêng, ví dụ `feature/supervised`, `feature/smote`.
- Thông điệp commit nói rõ đã làm gì, ví dụ `Thêm thí nghiệm Focal Loss cho LightGBM`.
- `results/results.csv` có thể bị xung đột khi nhiều người cùng thêm dòng. Khi đó giữ lại toàn bộ dòng của cả hai bên.

## Quy ước bắt buộc

- **Chia dữ liệu theo thời gian**, không chia ngẫu nhiên. Tỉ lệ fraud thay đổi theo thời gian và test nằm sau train, nên chia ngẫu nhiên cho kết quả ảo.
- **Mọi bước cần `fit` chỉ fit trên train**: mã hoá, điền giá trị thiếu, chuẩn hoá, resample, mô hình. Khi chạy fold thời gian, các bước này phải nằm trong hàm `fit_predict`.
- **Không bao giờ resample tập validation.**
- **`y_score` càng cao càng nghi là fraud.**
  - Mô hình phân loại: `model.predict_proba(X)[:, 1]`
  - Isolation Forest, One-Class SVM: `-model.score_samples(X)` (phải đổi dấu)
  - Autoencoder: reconstruction error
- **Metric chính là PR-AUC.** Không dùng Accuracy: đoán toàn bộ là "không fraud" cũng đạt 96,5%.
- **`SEED = 42`** cho mọi thí nghiệm.
- **Không sửa `common/` một mình.** Code riêng của một hướng viết trong notebook đó. Nếu cần sửa `common/`, báo cả nhóm vì thay đổi ảnh hưởng tới kết quả của mọi người.

## Bảng kết quả

`results/results.csv` là bảng chung, mỗi dòng là một biến thể đã chạy. Xem nhanh trong notebook bằng `load_results()`.

| Cột | Ý nghĩa |
|---|---|
| `method` | `baseline`, `supervised`, `reconstruction`, `one_class`, `smote` hoặc `combined` |
| `variant` | Tên biến thể cụ thể |
| `pr_auc` | PR-AUC trên validation — **metric chính** |
| `roc_auc` | ROC-AUC trên validation (metric chấm điểm của Kaggle) |
| `recall_at_p0.5` | Recall cao nhất khi precision từ 0,5 trở lên |
| `best_f1`, `precision_at_best_f1`, `recall_at_best_f1`, `best_f1_threshold` | F1 cao nhất và ngưỡng tương ứng |
| `cv_pr_auc_mean`, `cv_pr_auc_std`, `cv_pr_auc_folds` | PR-AUC trên 3 fold thời gian: trung bình, độ lệch chuẩn, từng fold |
| `train_seconds`, `predict_seconds` | Thời gian huấn luyện và dự đoán |
| `author`, `notes`, `timestamp` | Người chạy, ghi chú, thời điểm |

Tiêu chí chọn phương pháp cuối: PR-AUC cao nhất, với điều kiện ổn định qua các fold và chi phí chấp nhận được. Khi hai phương pháp chênh nhau ít hơn độ lệch giữa các fold, chọn phương pháp đơn giản hơn.

## Số liệu trên slide lấy từ đâu

Mỗi số trên slide đọc được trong output đã lưu của notebook hoặc file kết quả dưới đây. Mọi lượt chạy dùng seed 42. File nguồn của slide là `slides/slides-thuc-nghiem.tex`.

"Notebook final" là `fraud-detection/notebooks/fraud_detection_combo4_end_to_end.ipynb`. Các notebook `01`–`03h` nằm trong `experiments/3-dieu-chinh-sau-full-pipeline/notebooks/`.

| Slide | Notebook hoặc script | File kết quả |
|---|---|---|
| Tổng quan dữ liệu, tỉ lệ gian lận | `00_eda.ipynb` | |
| Mô hình final: năm mô hình, feature, cách chia, SHAP | Notebook final, mục 3 đến 6 và 9.2 | Output lưu trong notebook |
| Năm mô hình trên test, sáu metric | Notebook final, mục 7.1 | Output lưu trong notebook |
| Trước và sau feature engineering, cột 431 cột gốc | `experiments/1-ma-tran-mo-hinh/notebooks/13_matrix_cpu.ipynb` (LR, Random Forest, LightGBM), `13_matrix_dl.ipynb` (MLP, GRU) | `experiments/1-ma-tran-mo-hinh/ket-qua/results_13_cpu.csv`, `results_13_dl.csv`, `results_13_dl_rerun.csv`, dòng `raw431` |
| Trước và sau feature engineering, cột 325 feature | Notebook final, mục 7.1; MLP và GRU thêm hai lượt của `13_matrix_dl.ipynb` | Cùng các file trên, dòng `combo4_330` |
| Kiến trúc TAT-CTGAN | Không có notebook | `experiments/2-full-pipeline/code-da-va/configs/default.yaml` |
| Chấm theo thẻ: số chuỗi, 2.047 cấu hình đã thử | `01_data_check.ipynb`, `01b_truy_nguon_89432.ipynb` | `experiments/3-dieu-chinh-sau-full-pipeline/reports/` |
| Full pipeline của tác giả, chín mô hình | Không có notebook; code ở `experiments/2-full-pipeline/code-da-va/` | `experiments/2-full-pipeline/ket-qua/per_seed_results_seed42.json`, log ở `experiments/2-full-pipeline/logs/` |
| Pipeline MLOps, chi phí, drift, công bằng | Notebook final, mục 7.2 đến 10; code trong `fraud-detection/` | p95 5,1 ms: `experiments/4-mo-hinh-final/metadata.json`, khóa `latency_p95_ms` |
| Phụ lục: điều chỉnh sau full pipeline | `03a_stage2_thu.ipynb`, `03c_stage2_chuan_hoa.ipynb`, `03h_stage2_ctgan_thu_vien.ipynb`, `03g_stage2_khong_ctgan.ipynb`, `03b_xgb_chan_doan.ipynb` | `experiments/3-dieu-chinh-sau-full-pipeline/ket-qua/` |
| Phụ lục: chất lượng mẫu giả của CTGAN | `02b_ctgan_can_bang.ipynb`, `02c_ctgan_thu_vien.ipynb` | `experiments/3-dieu-chinh-sau-full-pipeline/ket-qua/ctgan_lib_e300/quality.csv` |
| Phụ lục: hai phép chẩn đoán T1, T2a | Không có notebook; `experiments/3-dieu-chinh-sau-full-pipeline/diagnostics/t1_inject_test.py`, `t2a_sliding_split.py` | `t1_results.csv`, `t2a_results.csv` cùng thư mục |

Ba file trong `experiments/4-mo-hinh-final/` bổ sung cho notebook final, vốn chỉ nạp mô hình đã train chứ không train lại:

| File | Nội dung |
|---|---|
| `metadata.json` | Metadata của lần train final `20261222-170205-ece4f2`: metric của năm mô hình, ngưỡng, cổng kiểm định, thông tin train |
| `buoc6_train.log` | Log của lần train đó, có PR-AUC validation theo từng epoch của MLP và GRU |
| `06_tuning.ipynb` | Notebook chọn cấu hình LightGBM: so ba cấu hình viết tay trên 431 cột gốc với cách chia 80/20, không phải tìm kiếm có hệ thống. Cấu hình thắng được dùng lại cho mô hình final |

Các số "mục … của báo cáo" trên slide trỏ tới `experiments/BAO-CAO.md`.

Ghi chú:

- Số mô hình final đến từ một lần train, phiên bản `20261222-170205-ece4f2`, seed 42. `fraud-detection/artifacts/` và `reports/` không nằm trong repo (theo `.gitignore` của thư mục đó); notebook đã lưu sẵn output, còn metadata và log train được chép sang `experiments/4-mo-hinh-final/`.
- MLP và GRU train trên MPS nên không lặp lại từng bit. Slide so sánh feature ghi khoảng giữa các lần train: hai lần với 431 cột gốc, bốn lần với 325 feature.
- Các notebook trong `experiments/` được chạy ở thư mục làm việc khác (`pilot/` và `CTGAN/replication/`), nên đọc được output đã lưu nhưng không chạy lại được tại chỗ.
- `fraud-detection/notebooks/fraud_detection_end_to_end.ipynb` là notebook của bản 54 feature cũ, giữ để tham khảo, không chạy lại được với code hiện tại.
