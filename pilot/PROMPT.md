# Prompt: chạy pilot 4 hướng xử lý imbalance (IEEE-CIS)

Dán toàn bộ phần dưới đây vào một session mới, mở tại thư mục gốc của project.

---

Bạn đang ở thư mục gốc của một đồ án phát hiện gian lận trên bộ dữ liệu IEEE-CIS (fraud 3,5%). Nhóm so sánh 4 hướng xử lý mất cân bằng lớp với một baseline LightGBM mặc định (PR-AUC validation 0,516; PR-AUC qua 3 fold thời gian 0,536 ± 0,021). Đọc `README.md` và `common/` trước để nắm quy ước.

## Mục tiêu

Điền code và chạy trọn vẹn 4 notebook trong `pilot/`, mỗi notebook một biến thể đại diện, để có bảng so sánh vòng đầu giữa 4 hướng và baseline. Đây là bản chạy thử: cần kết quả đúng và so sánh được, không cần tối ưu siêu tham số.

## Hiện trạng

- `pilot/01_supervised.ipynb`, `02_reconstruction.ipynb`, `03_one_class.ipynb`, `04_smote.ipynb` là bản sao của khung ở thư mục gốc, có thêm một ô "Thiết lập pilot" ngay sau tiêu đề. Ô này thêm thư mục gốc vào `sys.path` và chuyển nơi ghi kết quả sang `pilot/results/results.csv`.
- Dữ liệu đọc từ `cache/train.pkl` ở thư mục gốc qua `common.load_data`. Thư mục CSV gốc chưa giải nén, nên không được xoá cache và không gọi `load_data("test")`.
- `pilot/results/results.csv` đã có sẵn dòng baseline để so sánh.
- Máy: Apple M3, 8 nhân, 16 GB RAM, PyTorch có MPS. Python nằm ở `.venv/bin/python` (không có lệnh `jupyter` trong PATH).

## Ràng buộc

- Chỉ sửa file trong `pilot/`. Không sửa `common/`, notebook ở thư mục gốc, `results/results.csv` ở gốc. Không commit.
- Không sửa ô "Thiết lập pilot" và ô "Dữ liệu" (mục 2) của các notebook. Hai ô này bảo đảm cả 4 hướng dùng cùng dữ liệu, cùng cách chia theo thời gian và cùng tiền xử lý với baseline.
- Mọi bước cần `fit` chỉ fit trên train. Trong hàm `fit_predict` của mục 4, `DenseTransformer`, resample và mô hình đều phải fit bên trong hàm, trên `X_tr`.
- `y_score` càng cao càng nghi là fraud. Dùng `SEED` từ `common` cho mọi nguồn ngẫu nhiên.
- Chạy 4 notebook lần lượt, không song song: `log_result` không an toàn khi ghi đồng thời, và chạy song song làm sai cột thời gian.
- Đặt `AUTHOR = "pilot"`.

## Biến thể cần chạy

| Notebook | `method` | `variant` | Nội dung |
|---|---|---|---|
| 01 | `supervised` | `lgbm_scale_pos_weight` | LightGBM mặc định như baseline, thêm `scale_pos_weight` = số mẫu âm / số mẫu dương của tập train đang fit |
| 02 | `reconstruction` | `ae_mlp` | Autoencoder MLP nhỏ (PyTorch), chỉ train trên mẫu `y == 0`, điểm số là sai số tái tạo trung bình mỗi dòng |
| 03 | `one_class` | `iforest_normal_only` | `IsolationForest` fit trên mẫu `y == 0`, điểm số là `-score_samples` |
| 04 | `smote` | `lgbm_dense_no_resample` | Đối chứng: LightGBM mặc định trên `Z_train` (đã điền median, chuẩn hoá), không resample |
| 04 | `smote` | `smote_default` | `SMOTE` trên `Z_train` rồi LightGBM mặc định |

Ghi chú cho từng hướng:

- **01:** trong `fit_predict` tính lại `scale_pos_weight` từ `y_tr` của từng fold.
- **02:** dữ liệu đã chuẩn hoá vẫn có giá trị ngoại lai rất lớn, có thể làm sai số tái tạo bị vài cột chi phối. Bạn tự quyết cách xử lý (ví dụ cắt giá trị về một khoảng), miễn là tham số chỉ suy ra từ train và ghi rõ trong `notes`. Giới hạn thời gian train mỗi lần fit ở khoảng 5 phút; dùng MPS nếu ổn định, không thì CPU.
- **04:** dòng đối chứng tồn tại để tách tác động của việc điền thiếu khỏi tác động của SMOTE. So sánh `smote_default` với dòng đối chứng, không chỉ với baseline. Cả hai biến thể đều cần chạy 3 fold thời gian và ghi một dòng riêng. Lưu ý SMOTE thường sẽ nội suy trên cả cột mã phân loại; ghi điều này vào `notes`, không cần sửa trong pilot.

Với mỗi biến thể, điền đủ mục 3 (thí nghiệm trên validation), mục 4 (`fit_predict` cùng cấu hình, chạy qua `evaluate_time_cv`) và mục 5 (`log_result` với tên biến thể ở bảng trên). Mục 1 và mục 6 viết ngắn, mỗi ý một hai câu; mục 6 phải dựa trên số liệu thật vừa chạy ra.

## Cách chạy

Chạy từ bên trong `pilot/` (ô thiết lập kiểm tra điều này):

```bash
cd pilot && ../.venv/bin/python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 01_supervised.ipynb
```

Lặp lại cho ba notebook còn lại. Lệnh nào chạy lâu hơn khoảng 2 phút thì chạy nền. Nếu phải chạy lại một notebook, xoá các dòng cũ của biến thể đó trong `pilot/results/results.csv` trước, để mỗi biến thể chỉ còn một dòng; giữ nguyên dòng baseline.

## Kiểm tra trước khi báo xong

- Ô "Dữ liệu" của cả 4 notebook in đúng `Train: (472432, 431), fraud = 3.51%` và `Valid: (118108, 431), fraud = 3.44%`, giống baseline.
- Cả 4 notebook chạy hết, không ô nào lỗi, output được lưu trong file.
- `pilot/results/results.csv` có đúng 6 dòng: baseline và 5 biến thể ở bảng trên, đủ cả metric validation lẫn `cv_pr_auc_*`.
- `results/results.csv` ở gốc vẫn chỉ có 1 dòng; `git status` chỉ báo thay đổi trong `pilot/`.

## Báo cáo cuối

Một bảng gồm baseline và 5 biến thể với các cột: PR-AUC validation, ROC-AUC, Recall tại Precision 0,5, PR-AUC 3 fold (trung bình ± độ lệch chuẩn), thời gian train. Sau bảng, nói rõ hướng nào hơn hoặc kém baseline nhiều hơn 0,02 PR-AUC (mức nhiễu giữa các fold), SMOTE có giúp gì so với dòng đối chứng không, và những gì chưa chạy được hoặc chưa kiểm chứng được. Nếu một hướng thua xa baseline, hãy kiểm tra lại chiều của `y_score` trước khi kết luận; nếu chiều đúng thì báo kết quả như nó là.
