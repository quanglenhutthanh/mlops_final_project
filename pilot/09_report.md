# Báo cáo pilot 09: autoencoder, IsolationForest, SMOTE trên feature Kaggle 263 cột

Script: [`09_kaggle_other_methods.py`](09_kaggle_other_methods.py) · Log: [`results/09_kaggle_other_methods.log`](results/09_kaggle_other_methods.log) · Kết quả: [`results/results_kaggle_other.csv`](results/results_kaggle_other.csv) · Chạy ngày 14/12/2026 trên Mac

> **Cảnh báo: có nhìn tương lai.** Feature lấy nguyên từ pilot 08 ([`08_report.md`](08_report.md)): encoding và thống kê theo `uid` tính trên train + test Kaggle gộp lại. Kết quả chỉ là mốc tham chiếu kiểu Kaggle, không đưa vào `src/`.

## Câu hỏi

Pilot 08 cho thấy feature của notebook Kaggle "XGB Fraud with Magic" (263 cột) đưa LightGBM lên PR-AUC 0,69. Ba hướng còn lại (02 autoencoder, 03 IsolationForest, 04 SMOTE) có hưởng lợi từ bảng feature này không?

## Thiết lập

- Bảng feature: 263 cột của pilot 08, ô thiếu = `-1`. Script nạp thẳng `build_features` của [`08_kaggle_pipeline.py`](08_kaggle_pipeline.py).
- Cách chia: 80/20 theo thời gian và 3 fold expanding của `common/`, giống mọi pilot. Mọi bước cần fit (chuẩn hoá, cắt quantile, SMOTE, mô hình) chỉ fit trên train và fit lại trong từng fold.
- Mỗi hướng giữ đúng cấu hình của pilot cũ, chỉ thay 431 cột gốc + `BasePreprocessor` bằng 263 cột Kaggle:
  - **Autoencoder** (như 02): `DenseTransformer` chuẩn hoá, cắt mỗi cột về quantile 0,5%–99,5% của mẫu bình thường, MLP 263-128-32-128-263, 20 epoch trên MPS, chỉ train trên `y == 0`, điểm = MSE tái tạo.
  - **IsolationForest** (như 03): mặc định, fit trên mẫu bình thường đã chuẩn hoá, điểm = `-score_samples`.
  - **SMOTE** (như 04): chuẩn hoá, SMOTE 1:1, LightGBM mặc định; kèm đối chứng cùng mô hình không resample.
  - **SMOTE + mô hình tinh chỉnh** (mới): SMOTE rồi `TUNED` của pilot 07. Số cây chọn bằng dừng sớm trên 20% cuối của train **không resample** (SMOTE chỉ áp lên 80% đầu khi chọn số cây), rồi SMOTE lại toàn bộ train và train lại số cây / 0,8. Đối chứng là `kaggle_263_magic` của pilot 08.

## Kết quả

PR-AUC trên validation và qua 3 fold. Cột "431 cột gốc" là kết quả của pilot cũ cùng phương pháp (`results/results.csv`).

| Hướng | Biến thể | PR-AUC valid | 431 cột gốc | PR-AUC CV (TB ± độ lệch) | CV 431 cột gốc | 3 fold | ROC-AUC | Recall @ P 0,5 | Thời gian (s)* |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| 02 Autoencoder | `kaggle263_ae_mlp` | 0,0791 | 0,1089 | 0,1148 ± 0,0275 | 0,1628 | 0,149 / 0,113 / 0,082 | 0,7085 | 0 | 54 |
| 03 IsolationForest | `kaggle263_iforest` | 0,1056 | 0,1214 | 0,1398 ± 0,0217 | 0,1834 | 0,152 / 0,158 / 0,109 | 0,7459 | 0 | 11 |
| 04 Đối chứng (LGBM mặc định) | `kaggle263_lgbm_default_no_resample` | 0,5561 | 0,5189 | 0,5870 ± 0,0225 | 0,5359 | 0,591 / 0,612 / 0,558 | 0,9243 | 0,571 | 31 |
| 04 SMOTE (LGBM mặc định) | `kaggle263_smote_default` | 0,4986 | 0,4481 | 0,5408 ± 0,0318 | 0,4946 | 0,563 / 0,564 / 0,496 | 0,9032 | 0,489 | 56 |
| 04 Đối chứng (LGBM tinh chỉnh) | `kaggle_263_magic` (pilot 08) | 0,6899 | — | 0,6866 ± 0,0157 | — | 0,666 / 0,704 / 0,691 | 0,9441 | 0,710 | 411 |
| 04 SMOTE (LGBM tinh chỉnh) | `kaggle263_smote_tuned` | 0,6890 | — | 0,6846 ± 0,0146 | — | 0,666 / 0,702 / 0,685 | 0,9452 | 0,716 | 1150 |

\* Gồm cả chuẩn hoá, SMOTE và dự đoán validation. Không so trực tiếp được với cột `train_seconds` của pilot 08, vốn chỉ đo thời gian fit.

## Nhận xét

1. **Autoencoder và IsolationForest không hưởng lợi, thậm chí kém hơn.** PR-AUC validation giảm từ 0,109 xuống 0,079 (AE) và từ 0,121 xuống 0,106 (IF); CV cũng giảm khoảng 0,04–0,05. Recall tại precision 0,5 vẫn bằng 0. Hai hướng này không dùng nhãn. Feature Kaggle mạnh vì giúp mô hình có giám sát nhận ra "cùng một khách hàng" (`uid`), chứ không làm fraud trở nên "lạ" hơn. Thêm nữa, bảng này mã hoá cột phân loại thành số nguyên và ô thiếu thành `-1`. Sau khi chuẩn hoá, các giá trị đó bị coi như số liên tục, làm khoảng cách và sai số tái tạo nhiễu hơn so với `BasePreprocessor` (median + chuẩn hoá) ở pilot cũ.
2. **SMOTE vẫn làm hại khi dùng LightGBM mặc định:** −0,058 trên validation và −0,046 trên CV so với đối chứng cùng mô hình. Kết luận giống pilot 04 (−0,071 / −0,041), nên đổi feature không thay đổi kết luận. Feature Kaggle vẫn giúp cả hai dòng: đối chứng tăng từ 0,519 lên 0,556 (CV 0,536 lên 0,587).
3. **SMOTE với mô hình tinh chỉnh ngang đối chứng, không hơn:** 0,6890 so với 0,6899 trên validation, 0,6846 so với 0,6866 trên CV. Ba fold gần như trùng nhau (0,666 / 0,702 / 0,685 so với 0,666 / 0,704 / 0,691). Chênh lệch dưới 0,003, nhỏ hơn nhiều mức nhiễu ~0,02. Đổi lại, SMOTE làm tập train gấp đôi (911.666 dòng) và tốn gần 3 lần thời gian. Mô hình đủ mạnh (dừng sớm, nhiều cây) có vẻ đã tự xử lý được mất cân bằng, nên SMOTE không còn tác dụng.

**Kết luận:** trong ba hướng, chỉ SMOTE + mô hình tinh chỉnh theo kịp `kaggle_263_magic`, và cũng không vượt qua. Autoencoder và IsolationForest dùng làm mô hình riêng thì không có ích trên dữ liệu này, dù với feature nào. Không nên đưa SMOTE vào pipeline chính: không tăng điểm mà tăng chi phí.

## Ghi chú kỹ thuật

- **Segfault khi dùng chung torch và lightgbm:** nạp `lightgbm` trước `torch` rồi train autoencoder thì tiến trình bị segfault (mã 139) do hai bản OpenMP xung đột (torch 2.4.1, lightgbm 4.7.0). Đã thử và xác nhận trên máy này. Script nạp `torch` trước, kèm ghi chú.
- Autoencoder chạy đủ 20 epoch (khoảng 40 s), không chạm giới hạn 300 s.
- Máy giữ thức bằng `caffeinate` trong suốt lần chạy; tổng thời gian 47 phút (dựng feature 47 s).
- Ổ đĩa chỉ còn khoảng 0,85 GB trống khi chạy. Script không ghi file lớn nào.
- Chạy lại từ `pilot/`:

  ```
  ../.venv/bin/python -u 09_kaggle_other_methods.py > results/09_kaggle_other_methods.log 2>&1
  ../.venv/bin/python 09_kaggle_other_methods.py --quick     # thử nhanh trên mẫu nhỏ, không ghi kết quả
  ```
