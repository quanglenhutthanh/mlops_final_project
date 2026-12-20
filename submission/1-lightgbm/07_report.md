# Báo cáo notebook 07: mô hình đã tinh chỉnh + feature

Notebook: [`07_tuned_plus_features.ipynb`](07_tuned_plus_features.ipynb) · Kết quả: [`results/results_combo.csv`](results/results_combo.csv) · Chạy ngày 11/12/2026

## Câu hỏi

Notebook 05 thử các nhóm feature trên LightGBM mặc định (100 cây) và không thấy cải thiện rõ (tốt nhất 0,528). Notebook 06 tinh chỉnh LightGBM lên PR-AUC validation 0,593 (`tune_big_reg`). Câu hỏi của notebook 07: **trên mô hình đã tinh chỉnh, feature engineering và `scale_pos_weight=3` có cải thiện rõ hơn mức nhiễu giữa các fold (~0,02) hay không?**

## Thiết lập

- Dữ liệu, cách chia theo thời gian và tiền xử lý giống mọi notebook khác (`common/`); feature lấy từ [`features.py`](features.py), không dùng nhãn, tổng hợp chỉ nhìn về quá khứ, bước cần fit chỉ fit trên train và fit lại trong mỗi fold.
- Mô hình cố định là cấu hình `tune_big_reg`: `learning_rate=0.03, num_leaves=255, min_child_samples=100, colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=1.0`.
- Số cây chọn bằng dừng sớm (patience 100, tối đa 3000 cây) trên 20% cuối của train, rồi train lại trên toàn bộ train với số cây / 0,8. Tập validation chỉ dùng để đo.
- Mỗi biến thể so với `combo_0_tuned`, không cộng dồn.

## Kết quả

PR-AUC trên validation (20% cuối theo thời gian) và qua 3 fold thời gian (expanding window).

| Biến thể | Số cột | PR-AUC valid | d_valid | PR-AUC CV (TB ± độ lệch) | d_cv | 3 fold |
|---|---:|---:|---:|---:|---:|---|
| `combo_0_tuned` | 431 | 0,5917 | — | 0,5862 ± 0,0073 | — | 0,582 / 0,597 / 0,580 |
| `combo_1_v_reduce` | 293 | 0,5979 | +0,0062 | 0,5887 ± 0,0108 | +0,0026 | 0,580 / 0,604 / 0,583 |
| `combo_2_fe_light` | 449 | 0,5970 | +0,0053 | 0,6033 ± 0,0096 | +0,0171 | 0,605 / 0,614 / 0,591 |
| **`combo_3_uid_past`** | 468 | **0,6229** | **+0,0312** | **0,6138 ± 0,0040** | **+0,0276** | 0,608 / 0,616 / 0,618 |
| `combo_4_all_v_reduce` | 330 | 0,6216 | +0,0299 | 0,6118 ± 0,0046 | +0,0256 | 0,605 / 0,616 / 0,614 |
| `combo_5_tuned_spw3` | 431 | 0,5910 | −0,0007 | 0,5887 ± 0,0119 | +0,0025 | 0,588 / 0,604 / 0,575 |

Các chỉ số khác trên validation:

| Biến thể | ROC-AUC | Recall @ precision 0,5 | Best F1 | Precision / Recall tại best F1 | Số cây (dừng sớm → train lại) | Train (s) |
|---|---:|---:|---:|---|---|---:|
| `combo_0_tuned` | 0,9241 | 0,598 | 0,569 | 0,656 / 0,503 | 444 → 555 | 194 |
| `combo_1_v_reduce` | 0,9235 | 0,603 | 0,581 | 0,639 / 0,533 | 532 → 665 | 171 |
| `combo_2_fe_light` | 0,9267 | 0,600 | 0,578 | 0,676 / 0,504 | 563 → 704 | 218 |
| `combo_3_uid_past` | 0,9273 | 0,633 | 0,603 | 0,659 / 0,556 | 2442 → 3052 | 804 |
| `combo_4_all_v_reduce` | 0,9269 | 0,627 | 0,613 | 0,702 / 0,544 | 2753 → 3441 | 752 |
| `combo_5_tuned_spw3` | 0,9223 | 0,595 | 0,573 | 0,656 / 0,510 | 517 → 646 | 175 |

Các biến thể:

- `combo_1_v_reduce`: bỏ cột V trùng lặp (|r| > 0,9, chọn trên train).
- `combo_2_fe_light`: + giờ, thứ, log số tiền, phần lẻ và số chữ số thập phân của số tiền, tần suất giá trị (học trên train) của 13 cột nhiều giá trị.
- `combo_3_uid_past`: như `combo_2` + tổng hợp chỉ-quá-khứ theo uid xấp xỉ (card1 + addr1 + ngày − D1) và theo card1: số giao dịch trước, thời gian từ giao dịch trước, số tiền trung bình trước và tỉ lệ so với nó, số ngày từ giao dịch đầu tiên, số giá trị mới của email, thiết bị, địa chỉ, khoảng cách.
- `combo_4_all_v_reduce`: như `combo_3` + bỏ cột V trùng lặp.
- `combo_5_tuned_spw3`: 431 cột gốc + `scale_pos_weight=3`.

## Kết luận

1. **Feature engineering có giúp, nhưng gần như toàn bộ nhờ nhóm tổng hợp chỉ-quá-khứ theo uid và card1.** `combo_3` tăng +0,031 trên validation và +0,028 trên CV, vượt mức nhiễu ~0,02; tăng ở cả 3 fold, và fold thấp nhất của `combo_3` (0,608) còn cao hơn fold cao nhất của `combo_0` (0,597). Độ lệch giữa các fold cũng giảm (0,004 so với 0,007).
2. **Thời gian, số tiền, tần suất** (`combo_2`) chỉ tăng +0,005 trên validation và +0,017 trên CV, vẫn trong vùng nhiễu.
3. **Bỏ cột V trùng lặp không làm mất gì.** `combo_4` gần bằng `combo_3` (chênh 0,001–0,002) mà ít hơn 138 cột; `combo_1` gần bằng `combo_0` với 293 thay vì 431 cột. Đây là lựa chọn tốt khi cần mô hình gọn.
4. **`scale_pos_weight=3` không giúp** trên mô hình đã tinh chỉnh (−0,001 trên validation, +0,003 trên CV), cùng kết luận với các vòng xử lý mất cân bằng trước.
5. **Vì sao notebook 05 không thấy khác biệt:** với feature theo uid, dừng sớm chọn khoảng 2.400–2.750 cây so với khoảng 450 ở cột gốc. LightGBM mặc định 100 cây không đủ sức khai thác các feature này. Đổi lại, thời gian train tăng khoảng 4 lần (804 s so với 194 s) và dự đoán chậm hơn khoảng 5 lần.

**Đề xuất:** lấy `combo_3_uid_past` (hoặc `combo_4_all_v_reduce` nếu cần ít cột) làm cấu hình tham chiếu mới, PR-AUC validation khoảng 0,62 và CV khoảng 0,61, so với baseline 0,516 / 0,536.

## Tái lập `tune_big_reg`

`combo_0_tuned` đạt PR-AUC validation 0,5917 so với 0,5934 của notebook 06 (lệch 0,0017, trong ngưỡng `assert` 0,003 của notebook). Dừng sớm chọn 444 cây so với 513; khác biệt có lẽ do phiên bản thư viện (xem bên dưới). Mức lệch này nhỏ hơn nhiều so với các chênh lệch trong bảng nên không ảnh hưởng kết luận.

## Môi trường và lưu ý khi chạy lại

- Windows 11, Python 3.12.3, `.venv` ở gốc repo: lightgbm 4.7.0, **pandas 2.3.3**, numpy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2. Tổng thời gian chạy: khoảng 2 giờ 23 phút.
- **Không dùng pandas 3.x.** Ở pandas 3, cột chuỗi có dtype `str` thay vì `object`, nên `BasePreprocessor` trong `common/` không nhận ra cột phân loại nào và lỗi khi ép `'W'` sang float. `requirements.txt` hiện ghi `pandas>=2.0`, nên ghim thêm `<3`. Nếu `cache/train.pkl` đã tạo bằng pandas 3 thì phải xoá và tạo lại.
- LightGBM ≥ 4.6 mới nhận `eval_X` / `eval_y` trong `LGBMClassifier.fit` (notebook 06 và 07 dùng cách này).
- Trên Windows, `python -m jupyter nbconvert` có thể gọi nhầm nbconvert của Python hệ thống. Chạy từ `pilot/` bằng:

  ```
  ..\.venv\Scripts\python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 07_tuned_plus_features.ipynb
  ```
