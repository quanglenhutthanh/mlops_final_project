# Báo cáo pilot 08: pipeline notebook Kaggle "XGB Fraud with Magic" + LightGBM

Script: [`08_kaggle_pipeline.py`](08_kaggle_pipeline.py) · Notebook (cùng nội dung, có output): [`08_kaggle_pipeline.ipynb`](08_kaggle_pipeline.ipynb) · Log: [`results/08_kaggle_pipeline.log`](results/08_kaggle_pipeline.log) · Kết quả: [`results/results_kaggle.csv`](results/results_kaggle.csv) · Chạy ngày 13/12/2026 trên Mac

> **Cảnh báo: có nhìn tương lai.** Giống notebook gốc, label encoding, frequency encoding và mọi thống kê nhóm (theo `card1`, `card1_addr1`, `uid`, ...) được tính trên **train + test Kaggle gộp lại**. Feature của một giao dịch vì vậy dùng cả các giao dịch xảy ra sau nó, kể cả trong tập validation và test Kaggle. Cách này trái quy tắc "chỉ fit trên train, chỉ nhìn quá khứ" của `common/`. Kết quả dưới đây chỉ là **mốc tham chiếu kiểu Kaggle**, không so ngang hàng được với `combo_*` và không đưa vào `src/`.

## Câu hỏi

Lời giải hạng 1 (Chris Deotte) dùng XGBoost. Nếu giữ nguyên cách xử lý dữ liệu và feature engineering của notebook đó, chỉ đổi sang LightGBM với cấu hình đã tinh chỉnh của pilot 07, kết quả có tốt hơn các pilot hiện có không?

## Thiết lập

- **Feature: dựng lại notebook theo đúng thứ tự cell.** Chỉ giữ 213 cột notebook load (53 cột đầu trừ `TransactionID`, 121 cột V đã chọn, 40 cột identity). Chuẩn hóa `D` (cell 7). `factorize(sort=True)` cho cột chuỗi trên train + test; cột số trừ min chung rồi điền `-1` (cell 9). 28 feature cơ bản (cell 13). `DT_M`, `day`, `uid` và 47 feature magic (cell 22–31). Loại cột như cell 15 / 32. Script dùng `assert` để kiểm tra số cột là 216 / 263 **và danh sách tên cột trùng cả thứ tự** với output cell 16 / 33 của notebook.
- **Dữ liệu:** train lấy qua `common.load_data("train")`; cách chia `time_split` 80/20 và `time_folds` 3 fold trùng khít các pilot khác. Test Kaggle chỉ dùng để tính encoding và thống kê, không dự đoán trên đó.
- **Mô hình:** nguyên `fit_tuned` + `TUNED` của pilot 07 (`learning_rate=0.03, num_leaves=255, min_child_samples=100, colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=1.0`). Số cây chọn bằng dừng sớm (patience 100, tối đa 3000) trên 20% cuối của train, rồi train lại với số cây / 0,8. Tập validation chỉ dùng để đo.
- **CV:** feature tính sẵn một lần trên toàn bộ dữ liệu, mỗi fold chỉ fit lại mô hình.

## Kết quả

| Biến thể | Số cột | PR-AUC valid | ROC-AUC | Recall @ P 0,5 | Best F1 | PR-AUC CV (TB ± độ lệch) | 3 fold | Số cây (dừng sớm → train lại) | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `combo_0_tuned` | 431 | 0,5934 | 0,9235 | 0,598 | 0,571 | 0,5885 ± 0,0066 | 0,588 / 0,597 / 0,581 | 513 → 641 | 169 |
| `combo_3_uid_past` | 468 | 0,6233 | 0,9276 | 0,633 | 0,604 | 0,6134 ± 0,0052 | 0,606 / 0,616 / 0,618 | 2998 → 3748 | 928 |
| `kaggle_216_no_magic` ⚠ | 216 | 0,6451 | 0,9340 | 0,660 | 0,626 | 0,6255 ± 0,0082 | 0,616 / 0,636 / 0,624 | 1515 → 1894 | 269 |
| **`kaggle_263_magic`** ⚠ | 263 | **0,6899** | **0,9441** | **0,710** | **0,660** | **0,6866 ± 0,0157** | 0,666 / 0,704 / 0,691 | 2010 → 2512 | 606 |

⚠ = có nhìn tương lai. Số liệu `combo_*` lấy từ [`results/results_combo_mac.csv`](results/results_combo_mac.csv), chạy trên cùng máy.

Chênh lệch so với `combo_3_uid_past`, đặt cạnh mức nhiễu giữa các fold (~0,02):

| Biến thể | Δ PR-AUC valid | Δ PR-AUC CV |
|---|---:|---:|
| `kaggle_216_no_magic` | +0,022 | +0,012 |
| `kaggle_263_magic` | +0,067 | +0,073 |

## Nhận xét

1. **`kaggle_263_magic` cao hơn rõ rệt** mọi pilot: +0,067 PR-AUC trên validation và +0,073 trên CV so với `combo_3`, gấp khoảng 3 lần mức nhiễu. Fold thấp nhất của nó (0,666) còn cao hơn fold cao nhất của `combo_3` (0,618). Recall tại precision 0,5 tăng từ 0,633 lên 0,710.
2. **Riêng 47 feature magic** (263 so với 216 cột, cùng cách tính) đóng góp +0,045 trên validation và +0,061 trên CV. Đây là phần tăng lớn nhất.
3. **`kaggle_216_no_magic`** chỉ hơn `combo_3` +0,022 trên validation và +0,012 trên CV, ngang mức nhiễu. Đáng chú ý là nó đạt mức này với 216 cột và train nhanh gấp khoảng 3,5 lần (269 s so với 928 s). Nó cũng hơn hẳn `combo_0` (+0,052), mô hình cùng loại dùng 431 cột gốc.
4. **Không tách được phần tăng thật với phần tăng do nhìn tương lai.** Các thống kê như `TransactionAmt_uid_mean`, `uid_DT_M_ct` hay `uid_FE` được tính trên toàn bộ vòng đời của một uid, gồm cả các giao dịch sau thời điểm dự đoán. Khi chạy thật, hệ thống không có những thông tin này. Feature không dùng nhãn nên đây không phải rò rỉ nhãn trực tiếp, nhưng chắc chắn làm số liệu đẹp hơn khả năng thực tế. Chênh lệch giữa `combo_3` (uid chỉ nhìn quá khứ) và `kaggle_263_magic` là **giới hạn trên** của lợi ích có thể lấy lại.
5. **Độ lệch giữa các fold** của `kaggle_263_magic` (0,016) lớn hơn của `combo_3` (0,005). Fold 0 chỉ train trên 25% dữ liệu đầu mà vẫn được 0,666.

**Đề xuất:** đừng lấy 0,69 làm mục tiêu cho `src/`. Bước tiếp theo nên là viết lại các feature của notebook (FE, LE, `card1_addr1`, nhóm magic theo `uid`) ở dạng chỉ-quá-khứ hoặc chỉ-fit-trên-train trong `features.py`, rồi đo lại. Phần còn giữ được sau khi bỏ nhìn tương lai mới là lợi ích dùng được.

## Những chỗ làm khác notebook gốc

- **Thuật toán:** LightGBM với `TUNED` thay cho XGBoost `max_depth=12, learning_rate=0.02, subsample=0.8, colsample_bytree=0.4`.
- **Giá trị thiếu:** notebook điền `-1` và cho XGBoost `missing=-1`, tức XGBoost coi `-1` là ô thiếu. LightGBM không có tham số tương đương, nên ở đây `-1` được coi là một giá trị số bình thường (theo đúng yêu cầu là không đổi `-1` thành NaN). Với cây quyết định, khác biệt này thường nhỏ vì `-1` vẫn nằm tách riêng dưới mọi giá trị thật (các cột số đã được dời về ≥ 0).
- **Cách chia và dừng sớm:** notebook dùng 75/25 theo thứ tự `TransactionID` và dừng sớm theo ROC-AUC **trên chính tập holdout**, rồi `GroupKFold` 6 fold theo tháng (có fold train trên tương lai). Ở đây dùng 80/20 + 3 fold expanding của `common/`, dừng sớm theo PR-AUC trên 20% cuối của train. Validation chỉ dùng để đo.
- **Không làm:** dự đoán test Kaggle, cột `oof`, hậu xử lý (cell 45, dùng file uid ngoài và dự đoán test để gán lại xác suất theo uid).
- **Nguồn train:** đọc từ `cache/train.pkl` (CSV → float64 → float32) thay vì đọc CSV thẳng bằng float32; các cột số sau đó được ép về float32 như notebook (kể cả `TransactionDT`, nên `day` và `uid` làm tròn giống notebook). Thứ tự dòng theo `TransactionDT` thay vì `TransactionID`. Các phép encode và thống kê không phụ thuộc thứ tự dòng.
- **Cột chuỗi:** test đọc bằng `category`, train là `object`. Script đưa test về `object` trước khi `factorize(sort=True)`, cho cùng mã như khi notebook nối hai cột category.
- **`DT_M`:** tính vector hóa (`START_DATE + to_timedelta`) thay cho `.apply(timedelta)`, kết quả như nhau.

## Môi trường và lưu ý

- macOS, `.venv` ở gốc repo (lightgbm 4.7.0, pandas 2.2.3), 16 GB RAM, 8 nhân. Dựng feature mất khoảng 2 phút; bảng 263 cột chiếm 0,59 GB.
- **Tổng thời gian theo đồng hồ là 193 phút, nhưng con số này bị kéo dài vì máy ngủ** khi đang train biến thể 216 cột: log cho thấy bước đó mất 2 giờ 23 phút, trong khi `train_seconds` chỉ ghi 269 s. `time.perf_counter` trên macOS không đếm thời gian ngủ, nên cột `train_seconds` vẫn so được với các pilot khác. Phần CV chạy liền mạch: 17 phút cho 216 cột, 20 phút cho 263 cột.
- Notebook [`08_kaggle_pipeline.ipynb`](08_kaggle_pipeline.ipynb) chạy lại cùng ngày (có `caffeinate`, máy không ngủ) cho **đúng các metric và từng fold CV như bảng trên**; chỉ thời gian train khác: 241 s (216 cột) và 411 s (263 cột). `results/results_kaggle.csv` hiện chứa số của lần chạy notebook.
- Chạy lại từ `pilot/` (script xoá `results_kaggle.csv` cũ ở đầu pha validation):

  ```
  ../.venv/bin/python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 08_kaggle_pipeline.ipynb
  ../.venv/bin/python -u 08_kaggle_pipeline.py > results/08_kaggle_pipeline.log 2>&1
  ../.venv/bin/python 08_kaggle_pipeline.py --check     # chỉ dựng feature và so cột với notebook
  ```

  Cần file test Kaggle và notebook gốc ở `…/3. Data Mining/FinalProject/` (đường dẫn ghi trong script).
