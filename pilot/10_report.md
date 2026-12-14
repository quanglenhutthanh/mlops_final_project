# Báo cáo pilot 10: LR, LightGBM, MLP có embedding trên feature causal của notebook Kaggle (1 seed)

Notebook: [`10_ml_vs_dl_tabular.ipynb`](10_ml_vs_dl_tabular.ipynb) (nguồn: [`10_ml_vs_dl_tabular.py`](10_ml_vs_dl_tabular.py)) · Dựng feature: [`10a_build_causal.py`](10a_build_causal.py) · Chẩn đoán: [`10b_lgbm_gap.py`](10b_lgbm_gap.py) · Log: [`results/10_ml_vs_dl_tabular.log`](results/10_ml_vs_dl_tabular.log), [`results/10b_lgbm_gap.log`](results/10b_lgbm_gap.log) · Kết quả: [`results/results_10.csv`](results/results_10.csv) · Dự đoán val + test: [`results/preds_10.parquet`](results/preds_10.parquet) · Chạy ngày 14/12/2026 trên Mac (8 nhân, 16 GB, MPS)

## Câu hỏi

Bảng A của đề xuất [`refs/03-assignment-ml-vs-dl-ieeecis.pdf`](../refs/03-assignment-ml-vs-dl-ieeecis.pdf), trừ GRU (để notebook 11 trên GPU Kaggle): với cùng 263 feature của notebook "XGB Fraud with Magic" (Chris Deotte, lời giải hạng nhất IEEE-CIS) tính causal, LR, LightGBM và MLP có embedding xếp hạng thế nào, và class weight giúp được bao nhiêu? Lần này chỉ chạy 1 seed để đo thời gian.

## Thiết lập

- **Dữ liệu:** `train_transaction` left join `train_identity` (590.540 dòng, sắp theo `TransactionDT`). Không dùng test Kaggle.
- **Chia theo thời gian:** 70% train (413.378 dòng, fraud 3,52%) / 10% val (59.053, 3,49%) / 20% test (118.109, 3,44%).
- **Feature (FE-full):** đúng 263 cột theo `feature_names()` của `src/features/kaggle.py` (đã kiểm tên và thứ tự). Khác notebook gốc ở hai điểm:
  - `KaggleEncoder` (bảng mã cột chuỗi, min cột số, bảng mã cột ghép) fit **chỉ trên 70% train**. Giá trị chưa thấy ở val/test thành `-1`, giống ô thiếu. Ví dụ: 4,9% dòng test có `card1_addr1` chưa thấy, `id_31` thiếu hoặc mới tăng từ 74% lên 88%.
  - Feature nhóm (tần suất, mean/std, nunique theo `card1`, `card1_addr1`, `uid`, ...) tính **causal** bằng `kaggle_state.replay`: mỗi giao dịch chỉ dùng các giao dịch từ đầu tới chính nó. Train, val và test dùng cùng một công thức. Không dùng nhãn.
- **Parquet** `pilot/cache/kaggle263_causal.parquet` (163 MB, dựng mất 55 giây): 263 cột feature, `TransactionID`, `TransactionDT` gốc, `isFraud`, `uid` (= `card1_addr1_D1n`, chỉ là khóa để dựng chuỗi, không phải feature, 217.735 giá trị) và `split`. Notebook GRU chỉ cần đọc file này, không cần `src/`. Có thêm `kaggle263_causal.meta.json`.
- **Biểu diễn theo mô hình** (chỉ fit trên train):
  - **LightGBM:** bảng như notebook (mã số nguyên, `-1` giữ nguyên). 263 đầu vào.
  - **LR:** one-hot cho 21 cột categorical có ≤ 30 giá trị (`-1` là một giá trị riêng). 16 cột nhiều giá trị (card1/2/3/5, addr1/2, hai email, id_13/17/19/20/31, DeviceInfo, hai cột ghép) đổi thành số lần xuất hiện ở train, không đưa mã số nguyên vào LR. Cột số: `-1` thành thiếu, cắt quantile 0,1–99,9%, log1p cho cột không âm lệch (skew > 3, gồm các cột số tiền), impute median, standardize. Có 68 cờ missing (gộp các cột cùng mẫu thiếu). Tổng 395 đầu vào. `lbfgs`, C = 1.
  - **MLP:** cùng khối số như LR (226 cột + 60 cờ). 37 cột categorical đưa qua embedding: giá trị xuất hiện ≥ 5 lần ở train có mã riêng, còn lại dùng chung mã "hiếm/chưa thấy", kích thước embedding min(16, 1,6·K^0,56). Kiến trúc 512 → 256 → 1 (BatchNorm, ReLU, dropout 0,3), AdamW lr 1e-3, batch 2048. Giảm lr khi chững lại, dừng sớm theo AUC-PR val (kiên nhẫn 5 epoch), giữ epoch tốt nhất. Chạy trên MPS.
- **LightGBM:** `TUNED` của pilot 07, tối đa 5000 cây, dừng sớm theo AUC-PR val (100 vòng). Không train lại trên train + val.
- **Imbalance:** none so với class weight. LR dùng `class_weight='balanced'`; LightGBM dùng `scale_pos_weight` = 27,43 (hợp lệ / fraud của train); MLP dùng `pos_weight` = 27,43 trong BCE.
- **Metric:** AUC-PR (`average_precision_score`, metric chính) và AUC-ROC. Precision / Recall / F1 tính tại ngưỡng tối đa F1 trên **val**, áp nguyên cho test. Recall tại FPR 1% tính trên đường ROC của chính tập đó. Có thêm thời gian train và dự đoán test.

## Kết quả (seed 42; LR tất định)

| Cấu hình | PR-AUC val | **PR-AUC test** | ROC-AUC test | Ngưỡng (từ val) | P test | R test | F1 test | Recall @ FPR 1% test | Train (s) | Dự đoán test (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LR none | 0,5053 | 0,4393 | 0,8622 | 0,263 | 0,513 | 0,381 | 0,437 | 0,360 | 19 (+9 chuẩn bị) | 0,25 |
| LR weight | 0,4874 | 0,4277 | 0,8628 | 0,899 | 0,446 | 0,399 | 0,421 | 0,347 | 43 (+9) | 0,15 |
| LightGBM none | 0,7275 | 0,5752 | 0,9165 | 0,042 | 0,627 | 0,493 | 0,552 | 0,488 | 667 (2399 cây) | 27 |
| LightGBM weight | 0,7303 | **0,5835** | 0,9121 | 0,081 | 0,645 | 0,512 | **0,571** | **0,511** | 423 (2892 cây) | 52 |
| MLP none | 0,6327 | 0,4991 | 0,8695 | 0,522 | 0,565 | 0,459 | 0,507 | 0,434 | 117 (14 epoch, tốt nhất 9) (+10) | 0,43 |
| MLP weight | 0,6054 | 0,4792 | 0,8594 | 0,962 | 0,563 | 0,436 | 0,491 | 0,419 | 127 (18 epoch, tốt nhất 13) (+10) | 0,28 |

Đủ các cột cho cả val và test có trong `results_10.csv`. Đã kiểm: F1 = 2PR/(P+R) ở mọi dòng của cả hai tập (sai số ≤ 1e-16), và AUC-ROC ≥ TPR·(1 − FPR) tại ngưỡng báo cáo.

**Thời gian thật của 1 seed:** cả notebook mất 25,6 phút (LR 1,3 phút, LightGBM 20 phút, MLP 4,3 phút), dựng parquet mất 1 phút. Chạy thêm 2 seed (LR tất định nên không chạy lại) tốn thêm khoảng 2 × (19 + 4,3) ≈ **47 phút**, tức Bảng A (không tính GRU) đủ 3 seed mất khoảng 1,2 giờ máy.

### Đối chiếu mốc LightGBM của pilot 08b (`10b_lgbm_gap.py`)

PR-AUC test 0,575 thấp hơn mốc causal 0,633 của 08b, còn PR-AUC val 0,73 lại cao hơn. Đã tìm nguyên nhân:

- **Pipeline khớp mốc.** Train LightGBM none trên 80% đầu (train + val) với 2512 cây cố định như 08b cho PR-AUC test (= đúng 20% cuối 08b dùng làm validation) **0,6330**, trùng 0,6329 của 08b. Fit bảng mã chỉ trên 70% đầu (thay vì trên toàn bộ dữ liệu như 08b) không làm thay đổi kết quả.
- **Chênh lệch đến từ khoảng cách thời gian và việc uid đã quen.** 33% giao dịch fraud ở val có `uid` đã xuất hiện ở train, ở test chỉ còn 19%. Mọi mô hình đều chấm uid đã quen tốt hơn nhiều: LightGBM none có PR-AUC test 0,79 với uid đã quen, so với 0,54 với uid mới. Val nằm sát train nên dễ hơn. Test cách train một khoảng 10% val mà mô hình không học, nên mất những uid chỉ xuất hiện trong khoảng đó. Ngoài ra val vừa dùng để dừng sớm vừa dùng để chọn ngưỡng, nên số trên val lạc quan hơn một chút. Không thấy dấu hiệu nhìn tương lai: PR-AUC trên hai nửa test gần như nhau (0,582 / 0,570).

## Nhận xét

1. **LightGBM dẫn đầu rõ ràng:** PR-AUC test 0,575–0,584, so với MLP 0,479–0,499 và LR 0,428–0,439. Recall tại FPR 1% cũng xếp cùng thứ tự (0,49–0,51 / 0,42–0,43 / 0,35–0,36). MLP hơn LR khoảng 0,06 PR-AUC nhưng kém LightGBM khoảng 0,08. Bộ feature này được thiết kế cho mô hình cây, đúng như dự đoán ở §4.3 của đề xuất.
2. **Class weight hầu như không giúp.** LightGBM +0,008 PR-AUC (F1 +0,019), mức này cần 3 seed mới biết có thật không. MLP −0,020, LR −0,012. Ngưỡng được chọn trên val nên class weight không được lợi gì từ ngưỡng: nó chỉ đẩy điểm số lên (ngưỡng LR 0,26 → 0,90, MLP 0,52 → 0,96) mà không xếp hạng tốt hơn. ROC-AUC gần như không đổi.
3. **Mọi mô hình tụt mạnh từ val sang test** (LR −0,07, MLP −0,13, LightGBM −0,15). Mô hình càng mạnh tụt càng nhiều, khớp với giải thích về uid đã quen ở trên: LightGBM và MLP khai thác các feature theo uid tốt hơn LR, nên mất nhiều hơn khi uid mới. Vì vậy chỉ so các mô hình trên test, không lấy số val để kết luận.
4. **AUC-PR val của MLP dao động nhiều giữa các epoch** (0,60–0,63). Epoch tốt nhất được chọn trên chính val nên PR-AUC val của MLP lạc quan. Kết luận "LightGBM > MLP" vẫn đứng vững vì khoảng cách trên test (0,08) lớn hơn nhiều mức dao động này.
5. **ROC-AUC 0,86–0,92 thấp hơn mức ~0,96 của notebook trên leaderboard.** Lý do: feature ở đây tính causal và bảng mã chỉ fit trên train, còn notebook tính trên train + test gộp lại; test cũng cách train xa hơn. Như đề xuất đã nói, hai con số không so 1:1 được.

## Giới hạn

- Mới chạy 1 seed. Chênh lệch giữa none và weight (≤ 0,02) cần 3 seed mới kết luận được.
- Val dùng cho cả dừng sớm (LightGBM, MLP) lẫn chọn ngưỡng. Hyperparameter của LR (C = 1) và MLP (kiến trúc, lr, dropout) chưa tinh chỉnh. LightGBM dùng cấu hình đã tinh chỉnh từ pilot 07, nên so sánh đang nghiêng về LightGBM.
- `-1` gộp cả "thiếu" và "chưa thấy ở train" (quy ước của notebook). LR và MLP coi cả hai là thiếu. Một giá trị số thật bằng đúng −1 sau khi dời min cũng bị coi là thiếu (hiếm).
- Thời gian chỉ đo một lần, trên máy có cả CPU lẫn MPS. LightGBM none train lâu hơn weight (667 s so với 423 s) dù ít cây hơn, chưa rõ vì sao, có thể do nhiễu của máy. Thời gian MLP trên MPS không so được với GRU trên GPU Kaggle.
- Chưa làm post-processing theo uid (tùy chọn ở §4.2 của đề xuất) và chưa làm Bảng B (FE-base).
- `.gitignore` bỏ qua `pilot/cache/` (luật `cache/`) và `results_10.csv` (luật `*.csv`; các CSV pilot cũ được thêm bằng `git add -f`). `preds_10.parquet` và các log không bị bỏ qua. Chưa commit gì.

## Chạy lại (từ `pilot/`)

```
../.venv/bin/python -u 10a_build_causal.py > results/10a_build_causal.log 2>&1          # parquet, ~1 phút
P10_SEEDS=42 ../.venv/bin/python -u 10_ml_vs_dl_tabular.py                              # ~26 phút, ghi CSV + preds
P10_SEEDS=42,7,2026 P10_MODELS=lgbm,mlp ../.venv/bin/python -u 10_ml_vs_dl_tabular.py   # 3 seed (ghi đè CSV)
P10_QUICK=1 ../.venv/bin/python -u 10_ml_vs_dl_tabular.py                               # thử nhanh 1/10 dữ liệu, không ghi
../.venv/bin/python -u 10b_lgbm_gap.py > results/10b_lgbm_gap.log 2>&1                  # chẩn đoán, ~7 phút
```

Notebook được sinh từ file `.py` (mỗi `# %%` là một ô) bằng `nbformat`, rồi chạy bằng `nbclient`. Nhớ chạy kèm `caffeinate -i` để máy không ngủ. Script đã nạp `torch` trước `lightgbm` để tránh segfault (xem `09_report.md`).
