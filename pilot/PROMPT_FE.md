# Prompt: pilot feature engineering (IEEE-CIS)

Dán toàn bộ phần dưới đây vào một session mới, mở tại thư mục gốc của project.

---

Thư mục gốc của project là `/Users/quang/Documents/1. Work/4. MLOps` (đường dẫn có dấu cách). Đây là đồ án phát hiện gian lận trên bộ dữ liệu IEEE-CIS (fraud 3,5%). Đọc `README.md`, `common/` và mục 8 của `00_eda.ipynb` trước để nắm quy ước và đặc điểm dữ liệu.

## Bối cảnh

Nhóm đã có baseline LightGBM mặc định: PR-AUC validation 0,516; PR-AUC qua 3 fold thời gian 0,536 ± 0,021; ROC-AUC 0,903. Một vòng chạy thử trong `pilot/` cho thấy không cách xử lý mất cân bằng nào (cost-sensitive, SMOTE, autoencoder, Isolation Forest) vượt baseline quá mức nhiễu giữa các fold (khoảng 0,02). Giả thuyết hiện tại là dư địa cải thiện nằm ở feature, không nằm ở xử lý imbalance. Việc của bạn là kiểm chứng giả thuyết đó.

## Mục tiêu

Tạo và chạy `pilot/05_feature_engineering.ipynb`: thêm lần lượt từng nhóm feature vào baseline, đo mỗi bước bằng đúng quy trình đánh giá của nhóm, để biết nhóm feature nào thật sự làm tăng PR-AUC và tăng bao nhiêu.

## Ràng buộc

- Chỉ tạo file mới trong `pilot/`: notebook `05_feature_engineering.ipynb`, file kết quả `pilot/results/results_fe.csv`, và nếu cần thì một module `pilot/features.py`. Không sửa `common/`, không sửa các notebook và `results.csv` đã có trong `pilot/` (một session khác đang ghi vào `pilot/results/results.csv`), không sửa gì ở thư mục gốc. Không commit.
- Dùng lại nguyên `common/`: `load_data("train")`, `time_split`, `time_folds`, `split_xy`, `BasePreprocessor`, `evaluate`, `evaluate_time_cv`, `log_result`. Dữ liệu đọc từ `cache/train.pkl` ở gốc; thư mục CSV gốc chưa giải nén nên không xoá cache và không gọi `load_data("test")`.
- Ô đầu của notebook dựa trên ô "Thiết lập pilot" trong `pilot/01_supervised.ipynb` (thêm gốc vào `sys.path`, lấy module qua `sys.modules["common.evaluate"]` vì tên `common.evaluate` bị hàm `evaluate()` che), nhưng đặt `RESULTS_FILE` thành `pilot/results/results_fe.csv`.
- Mô hình cố định là `lgb.LGBMClassifier(random_state=SEED, verbose=-1)` như baseline, để chỉ đo tác động của feature. `AUTHOR = "pilot"`.
- Chạy bằng `../.venv/bin/python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 05_feature_engineering.ipynb` từ bên trong `pilot/` (máy không có lệnh `jupyter` trong PATH). Lệnh lâu hơn khoảng 2 phút thì chạy nền. Máy: Apple M3, 8 nhân, 16 GB RAM; bảng dữ liệu 590 nghìn dòng × 434 cột nên tránh tạo nhiều bản sao.

## Quy tắc chống rò rỉ

Đây là phần quan trọng nhất; một mức tăng PR-AUC do rò rỉ còn tệ hơn không tăng.

- **Không dùng nhãn `isFraud` để tạo feature** ở vòng này: không target encoding, không tỉ lệ fraud theo nhóm.
- **Feature tổng hợp chỉ nhìn về quá khứ.** Với mỗi giao dịch, chỉ dùng các giao dịch có `TransactionDT` nhỏ hơn nó (của cùng thẻ, cùng định danh...). Loại này không cần `fit`, có thể tính một lần trên toàn bảng đã sắp theo thời gian, vì nó mô phỏng đúng những gì hệ thống biết tại thời điểm giao dịch. Không dùng tổng hợp tính trên toàn bộ dữ liệu (kiểu gộp train và test của các lời giải Kaggle).
- **Bước nào cần `fit` thì chỉ fit trên train** và phải nằm trong `fit_predict` khi chạy fold: bảng tần suất, danh sách cột V giữ lại, mọi thống kê toàn cục.
- Chia dữ liệu theo thời gian bằng `time_split` và `time_folds`, không chia ngẫu nhiên.

## Các nhóm feature

Thêm theo kiểu cộng dồn, theo thứ tự này, mỗi bước ghi một dòng kết quả:

| Bước | `variant` | Nội dung |
|---|---|---|
| 0 | `fe_0_reproduce_baseline` | Không thêm gì. Phải ra lại PR-AUC validation 0,5162 và 3 fold `[0.551, 0.5519, 0.5062]`; nếu lệch thì dừng lại tìm nguyên nhân trước khi làm tiếp |
| 1 | `fe_1_time` | Giờ trong ngày, thứ trong tuần từ `TransactionDT` (số giây từ một mốc ẩn) |
| 2 | `fe_2_amount` | `log1p(TransactionAmt)`, phần lẻ của số tiền |
| 3 | `fe_3_missing` | Số ô thiếu mỗi dòng (toàn bảng và theo nhóm cột), cờ có identity |
| 4 | `fe_4_freq` | Mã hoá tần suất cho các cột nhiều giá trị (`card1`, `card2`, `addr1`, `P_emaildomain`, `R_emaildomain`...), fit trên train |
| 5 | `fe_5_uid_past` | Định danh khách hàng xấp xỉ: ghép `card1`, `addr1` và (ngày giao dịch − `D1`), với ngày = `TransactionDT // 86400`. Rồi các tổng hợp chỉ-quá-khứ theo định danh đó và theo `card1`: số giao dịch trước đó, thời gian từ giao dịch trước, số tiền so với trung bình các giao dịch trước, số giá trị khác nhau đã thấy của thiết bị / email / địa chỉ |
| 6 | `fe_6_v_reduce` | Bỏ các cột V tương quan trên 0,9 với một cột V đã giữ (EDA: 339 còn khoảng 179), chọn trên train |

Bảng trên là điểm xuất phát, không phải giới hạn: bạn có thể điều chỉnh chi tiết từng nhóm hoặc thêm một nhóm nếu có căn cứ từ dữ liệu, miễn tuân thủ quy tắc chống rò rỉ và ghi rõ trong `notes`. Bản thân chuỗi định danh không nên đưa vào làm feature (quá nhiều giá trị, dễ học thuộc); chỉ đưa các tổng hợp tính từ nó. Nếu một bước làm PR-AUC giảm rõ, ghi nhận kết quả rồi bỏ nhóm đó khỏi các bước sau, và nói rõ điều này.

Với mỗi bước: đo trên validation bằng `evaluate`, đo 3 fold bằng `evaluate_time_cv`, ghi bằng `log_result("feature_eng", <variant>, ...)` kèm `notes` mô tả ngắn feature đã thêm và số cột.

Sau bước cuối, chạy thêm một dòng `fe_best_spw3`: bộ feature tốt nhất với `scale_pos_weight=3`, để xem kết luận về imbalance có đổi khi feature tốt hơn không.

Notebook kết thúc bằng một bảng tổng hợp và biểu đồ feature importance (gain) của mô hình tốt nhất, top 30.

## Kiểm tra trước khi báo xong

- Bước 0 tái lập đúng baseline.
- Notebook chạy hết từ đầu, không ô nào lỗi, output lưu trong file.
- `pilot/results/results_fe.csv` có đủ các dòng ở bảng trên và dòng `fe_best_spw3`, mỗi biến thể một dòng, đủ metric validation và `cv_pr_auc_*`.
- Tự rà lại code tổng hợp ở bước 5 để chắc không giao dịch nào nhìn thấy chính nó hoặc giao dịch sau nó. Kiểm tra cụ thể trên vài định danh: giao dịch đầu tiên của một định danh phải có số giao dịch trước đó bằng 0.
- Nếu một bước làm PR-AUC tăng bất thường (ví dụ hơn 0,1 trong một bước), coi đó là dấu hiệu rò rỉ cho tới khi chứng minh được điều ngược lại.
- `git status` chỉ báo thay đổi trong `pilot/`; `results/results.csv` ở gốc vẫn chỉ 1 dòng dữ liệu.

## Báo cáo cuối

Viết bằng tiếng Việt. Một bảng: mỗi bước một dòng với số cột, PR-AUC validation, mức thay đổi so với bước trước, PR-AUC 3 fold (trung bình ± độ lệch chuẩn), ROC-AUC, Recall tại Precision 0,5. Sau bảng nói rõ: nhóm nào giúp nhiều hơn mức nhiễu 0,02 và nhóm nào không; mức tăng tổng so với baseline; `scale_pos_weight=3` có khác gì trên bộ feature mới; feature nào khó tính trong một API thời gian thực; và những gì chưa chạy được hoặc chưa kiểm chứng được.
