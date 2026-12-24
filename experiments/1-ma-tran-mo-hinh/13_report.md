# Báo cáo pilot 13: ma trận 3 bộ feature × 5 mô hình, chấm từng giao dịch (1 seed)

Notebook: [`13a_build_matrix_cache.ipynb`](notebooks/13a_build_matrix_cache.ipynb), [`13_matrix_cpu.ipynb`](notebooks/13_matrix_cpu.ipynb), [`13_matrix_dl.ipynb`](notebooks/13_matrix_dl.ipynb) · Code: [`code/`](code/) · Kết quả: [`results_13_cpu.csv`](ket-qua/results_13_cpu.csv), [`results_13_dl.csv`](ket-qua/results_13_dl.csv) · Log: [`13a_build_matrix_cache.log`](ket-qua/13a_build_matrix_cache.log), [`13_matrix_cpu.log`](ket-qua/13_matrix_cpu.log), [`13_matrix_dl.log`](ket-qua/13_matrix_dl.log) · Chạy ngày 21/12/2026 trên Mac (8 nhân, 16 GB, MPS)

Thực nghiệm có hai lượt chạy cùng seed: lượt gốc bằng script và lượt chạy lại trong notebook (file `_rerun`). LR, Random Forest, LightGBM cho số trùng nhau ở hai lượt. MLP, GRU lệch giữa hai lượt; các bảng dưới đây dùng số của lượt chạy lại, tức đúng output trong `13_matrix_dl.ipynb` và cũng là số mà slide dùng (từ 22/12/2026). Số MLP, GRU của lượt gốc và so sánh hai lượt ở mục "Chạy lại".

## Câu hỏi

Các pilot trước so mô hình trên từng bộ feature riêng lẻ. Pilot này đặt năm mô hình (LR, Random Forest, LightGBM, MLP, GRU) lên cùng ba bộ feature, cùng cách chia và cùng tập test, để xem thứ hạng mô hình có đổi theo bộ feature không, và bộ feature nào giúp mô hình nào.

## Thiết lập

- **Dữ liệu và cách chia:** `train_transaction` ghép `train_identity`, 590.540 giao dịch sắp theo `TransactionDT`. 70% đầu train (413.378), 10% kế val (59.053), 20% cuối test (118.109). Tỉ lệ gian lận 3,52% / 3,49% / 3,44%. Ba bộ feature cùng thứ tự dòng và cùng cột `split` (script 13a kiểm `TransactionID` và `split` trùng từng dòng). Mọi bước cần fit chỉ fit trên train.
- **Đơn vị chấm:** từng giao dịch. Không SMOTE, không trọng số lớp. Seed 42.
- **Metric:** PR-AUC (chính), ROC-AUC, recall tại FPR 1%; precision / recall / F1 tại ngưỡng tối đa F1 chọn trên val rồi áp nguyên cho test.

### Ba bộ feature

| Bộ | Số cột thực tế | Cách dựng | Ô thiếu |
|---|---:|---|---|
| `raw431` | 431 | Cột gốc qua `common.BasePreprocessor`: cột chuỗi thành mã số nguyên (bảng mã fit trên train), 31 cột phân loại | NaN |
| `combo4_330` | **325** | Bộ tự làm, cấu hình `combo_4_all_v_reduce` của pilot 07: 431 cột gốc, bỏ 143 cột V tương quan cao (giữ 196/339), thêm 37 cột `fe_*` (5 cột giờ / số tiền, 19 cột lịch sử theo `uid` và `card1` chỉ nhìn quá khứ, 13 cột tần suất) | NaN |
| `kaggle263` | 263 | Feature của lời giải hạng 1 Kaggle, bản causal của pilot 10 (`kaggle263_causal.parquet`); 37 cột phân loại | −1 |

Tên `combo4_330` giữ theo số cột dự kiến; số thực tế là 325 (log 13a ghi rõ, script không ép số cột). GRU có thêm một cột (log1p số giờ từ giao dịch trước của `uid`), nên cột `n_features` của GRU là 432 / 326 / 264.

### Cấu hình từng mô hình (theo cột `notes` của CSV)

| Mô hình | Cấu hình | Tinh chỉnh |
|---|---|---|
| LR | lbfgs, C = 1, tối đa 2000 vòng (hội tụ sau 194 / 164 / 127 vòng). Đầu vào như pilot 10: cắt quantile 0,1–99,9%, log1p cột lệch, impute median, cờ thiếu, standardize; one-hot cột phân loại ≤ 30 giá trị, cột nhiều giá trị thành số lần xuất hiện ở train. Số cột đầu vào 564 / 460 / 395 | Không |
| Random Forest | 300 cây, `min_samples_leaf` 5, `max_features` sqrt, không `class_weight`. Ô thiếu impute median (fit trên train), không cờ thiếu. Trung bình 12.923 / 12.978 / 11.405 nút mỗi cây | Không |
| LightGBM | Cấu hình TUNED của pilot 07/10 (lr 0,03, 255 lá, `min_child_samples` 100, `colsample_bytree` 0,4, `subsample` 0,8, `reg_lambda` 1), tối đa 5000 cây, dừng sớm 100 vòng theo PR-AUC val. Dừng ở 724 / 3331 / 2399 cây | **Có** (từ pilot 07) |
| MLP | 512 → 256 → 1, BatchNorm, ReLU, dropout 0,3; cột số xử lý như LR, cột phân loại qua embedding. Đầu vào 449 số + 31 embedding / 351 + 31 / 286 + 37. Epoch tốt nhất 16/26, 16/26, 10/20 | Không |
| GRU | Chuỗi K = 10 (giao dịch đang xét + tối đa 9 giao dịch trước của cùng `uid`, đệm trái + mask); mỗi bước Linear 128 + ReLU → GRUCell hidden 128 → Linear → 1. Không đưa nhãn giao dịch trước vào. Epoch tốt nhất 3/13, 7/17, 2/12. Tỉ lệ chuỗi dài 1 ở train / val / test: 39,8% / 30,1% / 29,9% | Không |

Thứ tự ba số trong mỗi ô là `raw431` / `combo4_330` / `kaggle263`. MLP và GRU huấn luyện chung: AdamW lr 1e-3, weight decay 1e-5, batch 2048, giảm lr ×0,5 khi PR-AUC val không tăng 2 epoch, tối đa 100 epoch, dừng sớm sau 10 epoch, giữ trọng số epoch tốt nhất.

## Kết quả (test, seed 42)

### `raw431` (431 cột gốc)

| Mô hình | val PR-AUC | **PR-AUC** | ROC-AUC | Precision | Recall | F1 | Recall @ FPR 1% | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR | 0,509 | 0,442 | 0,860 | 0,531 | 0,374 | 0,439 | 0,360 | 55 |
| Random Forest | 0,573 | 0,440 | 0,884 | 0,372 | 0,417 | 0,393 | 0,317 | 420 |
| LightGBM | 0,682 | **0,544** | **0,906** | 0,575 | 0,486 | **0,527** | **0,462** | 257 |
| MLP | 0,576 | 0,461 | 0,844 | 0,574 | 0,403 | 0,473 | 0,395 | 242 |
| GRU | 0,551 | 0,435 | 0,849 | **0,583** | 0,374 | 0,455 | 0,379 | 464 |

### `combo4_330` (bộ tự làm, 325 cột)

| Mô hình | val PR-AUC | **PR-AUC** | ROC-AUC | Precision | Recall | F1 | Recall @ FPR 1% | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR | 0,515 | 0,445 | 0,861 | 0,506 | 0,390 | 0,440 | 0,364 | 19 |
| Random Forest | 0,597 | 0,464 | 0,888 | 0,365 | 0,455 | 0,405 | 0,370 | 226 |
| LightGBM | 0,719 | **0,571** | **0,910** | 0,630 | 0,489 | **0,551** | **0,484** | 976 |
| MLP | 0,590 | 0,462 | 0,850 | 0,535 | 0,425 | 0,474 | 0,394 | 204 |
| GRU | 0,571 | 0,378 | 0,818 | 0,501 | 0,417 | 0,455 | 0,369 | 608 |

### `kaggle263` (263 cột)

| Mô hình | val PR-AUC | **PR-AUC** | ROC-AUC | Precision | Recall | F1 | Recall @ FPR 1% | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR | 0,506 | 0,440 | 0,862 | 0,524 | 0,374 | 0,436 | 0,360 | 36 |
| Random Forest | 0,634 | 0,487 | 0,903 | 0,355 | 0,493 | 0,413 | 0,411 | 590 |
| LightGBM | 0,728 | **0,575** | **0,917** | 0,627 | 0,493 | **0,552** | **0,488** | 771 |
| MLP | 0,628 | 0,486 | 0,844 | 0,549 | 0,453 | 0,496 | 0,424 | 169 |
| GRU | 0,604 | 0,461 | 0,854 | 0,583 | 0,413 | 0,483 | 0,407 | 383 |

### PR-AUC test, gộp một bảng

| Mô hình | `raw431` | `combo4_330` | `kaggle263` |
|---|---:|---:|---:|
| LR | 0,442 | 0,445 | 0,440 |
| Random Forest | 0,440 | 0,464 | 0,487 |
| LightGBM | **0,544** | **0,571** | **0,575** |
| MLP | 0,461 | 0,462 | 0,486 |
| GRU | 0,435 | 0,378 | 0,461 |

**Đối chiếu với pilot 10:** trên `kaggle263`, LightGBM được PR-AUC test 0,5752, trùng số của pilot 10 (0,5752); LR được 0,4395 so với 0,4393 (lệch +0,0002). Script dừng nếu LightGBM lệch pilot 10 quá 0,01.

**Thời gian thật của lượt gốc:** dựng cache 50 giây, luồng CPU 3.609 giây (60,2 phút), luồng DL 2.591 giây (43,2 phút). Hai luồng chạy cùng lúc trên một máy nên thời gian train từng mô hình chậm hơn máy rảnh.

## Nhận xét

1. **LightGBM đứng đầu trên cả ba bộ feature, ở PR-AUC, ROC-AUC, recall @ FPR 1% và F1.** Riêng precision trên `raw431`, GRU nhỉnh hơn (0,583 so với 0,575). PR-AUC 0,544 / 0,571 / 0,575; mô hình đứng nhì cách 0,08–0,11 (MLP 0,461, Random Forest 0,464, Random Forest 0,487). Đây cũng là mô hình duy nhất đã tinh chỉnh, nên khoảng cách này gồm cả phần của việc tinh chỉnh (xem Giới hạn).
2. **Bốn mô hình còn lại nằm sát nhau, thứ tự đổi theo bộ feature.** Trên `raw431`: MLP 0,461 > LR 0,442 > Random Forest 0,440 > GRU 0,435 (cách nhau tối đa 0,026). Trên `kaggle263`: Random Forest 0,487 ≈ MLP 0,486 > GRU 0,461 > LR 0,440. Với 1 seed, chênh lệch cỡ 0,01 giữa các mô hình này chưa đủ để xếp hạng.
3. **Feature thêm vào giúp mô hình cây và MLP, gần như không giúp LR.** Từ `raw431` sang `kaggle263`: Random Forest +0,047, LightGBM +0,031, GRU +0,026, MLP +0,025; LR −0,002 (0,442 → 0,440). LR dao động trong 0,440–0,445 trên cả ba bộ.
4. **Bộ tự làm `combo4_330` nằm giữa `raw431` và `kaggle263` với LightGBM và Random Forest; với MLP nó gần như ngang `raw431`.** LightGBM 0,571 so với 0,575 của `kaggle263` (kém 0,005) dù không dùng feature của lời giải Kaggle; so với `raw431` tăng 0,027. Random Forest tăng 0,024 so với `raw431`, MLP gần như không đổi (+0,001); cả hai còn kém `kaggle263` 0,023–0,024.
5. **GRU không hơn MLP ở PR-AUC trên bộ nào** (0,435 so với 0,461; 0,378 so với 0,462; 0,461 so với 0,486), dù được đọc thêm tối đa 9 giao dịch trước của cùng `uid`. GRU có ROC-AUC cao hơn MLP trên `raw431` (0,849 so với 0,844) và `kaggle263` (0,854 so với 0,844). Trên `raw431` và `kaggle263`, GRU đạt PR-AUC val cao nhất ngay ở epoch 3 và epoch 2 rồi giảm.
6. **Random Forest có precision thấp nhất ở ngưỡng chọn trên val** (0,372 / 0,365 / 0,355, các mô hình khác 0,50–0,63). Ngưỡng cho FPR khoảng 1% trên val (0,87–1,14%) nhưng lên 2,5–3,2% trên test; LR và LightGBM chỉ lên 1,0–1,4%. Điểm của Random Forest dịch giữa val và test nhiều hơn các mô hình khác.
7. **Val cao hơn test ở mọi ô.** PR-AUC val trừ test: LR 0,066–0,070; MLP 0,115–0,142; Random Forest 0,133–0,147; LightGBM 0,138–0,152; GRU 0,116–0,192. Val nằm sát train về thời gian hơn test, và ngưỡng, số cây, epoch đều chọn trên val.

## Giới hạn

- **1 seed (42).** Chưa có khoảng dao động giữa các seed; chênh lệch nhỏ giữa các ô chưa kết luận được.
- **Chỉ LightGBM đã tinh chỉnh.** Cấu hình TUNED lấy từ pilot 07/10. LR, Random Forest, MLP, GRU dùng một cấu hình cố định, chưa tinh chỉnh. So sánh giữa LightGBM và bốn mô hình kia vì vậy không cùng mức đầu tư.
- **GRU trên `combo4_330` có ROC-AUC test 0,818, thấp nhất bảng, chưa rõ nguyên nhân.** Cùng mô hình đó có ROC-AUC val 0,883 và PR-AUC val 0,571; hai ô GRU khác có ROC-AUC test 0,849 và 0,854. Đây cũng là ô có khoảng val − test lớn nhất bảng về PR-AUC (0,192). Lượt gốc cùng seed cho 0,793 (xem mục cuối), tức con số này không ổn định giữa các lượt chạy. Chưa chạy thêm seed hay chẩn đoán, nên chưa biết đây là do seed, do feature lịch sử của bộ tự làm khi lặp lại ở từng bước chuỗi, hay do lỗi.
- **Thời gian train đo khi hai luồng chạy song song** trên cùng máy; chỉ nên đọc theo bậc độ lớn.
- **GRU của pilot này nhỏ và đơn giản** (một lớp GRUCell, K = 10). Kết quả không nói gì về các kiến trúc chuỗi khác.

## Chạy lại để dựng notebook

Ngày 21–22/12/2026, cả ba script được dựng thành notebook và chạy lại thật trên cùng máy, cùng seed 42. Notebook khác script đúng một chỗ: nơi ghi file (`_rerun` cho CSV, log, file dự đoán; `pilot/cache/rerun13/` cho cache), để không ghi đè kết quả gốc. Kết quả lượt chạy lại: [`results_13_cpu_rerun.csv`](ket-qua/results_13_cpu_rerun.csv), [`results_13_dl_rerun.csv`](ket-qua/results_13_dl_rerun.csv), log [`13_matrix_cpu_rerun.log`](ket-qua/13_matrix_cpu_rerun.log), [`13_matrix_dl_rerun.log`](ket-qua/13_matrix_dl_rerun.log). Cell cuối của mỗi notebook in bảng so sánh với lượt gốc.

| Notebook | Thời gian chạy lại | So với lượt gốc |
|---|---:|---|
| `13a_build_matrix_cache` | 59 giây | Cache `raw431` và `combo4_330` dựng lại giống hệt cache đang dùng (cùng cột, cùng meta, cùng giá trị từng ô) |
| `13_matrix_cpu` | 2.830 giây (47,2 phút) | 9 ô LR / Random Forest / LightGBM **trùng lượt gốc** ở mọi metric val và test (lệch lớn nhất 2 × 10⁻¹⁶); số cây dừng sớm và số vòng lặp LR cũng trùng |
| `13_matrix_dl` | 2.156 giây (35,9 phút) | 6 ô MLP / GRU **đều lệch quá 0,001**: huấn luyện trên MPS không lặp lại từng bit dù cùng seed |

Hai notebook CPU và DL chạy song song, như lượt gốc.

**Chênh lệch của MLP và GRU trên test (lượt gốc → lượt chạy lại):**

| Bộ feature | Mô hình | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ FPR 1% |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw431` | MLP | 0,453 → 0,461 | 0,846 → 0,844 | 0,530 → 0,574 | 0,419 → 0,403 | 0,468 → 0,473 | 0,388 → 0,395 |
| `raw431` | GRU | 0,432 → 0,435 | 0,861 → 0,849 | 0,531 → 0,583 | 0,382 → 0,374 | 0,445 → 0,455 | 0,363 → 0,379 |
| `combo4_330` | MLP | 0,461 → 0,462 | 0,860 → 0,850 | 0,532 → 0,535 | 0,417 → 0,425 | 0,467 → 0,474 | 0,385 → 0,394 |
| `combo4_330` | GRU | 0,389 → 0,378 | 0,793 → 0,818 | 0,516 → 0,501 | 0,415 → 0,417 | 0,460 → 0,455 | 0,371 → 0,369 |
| `kaggle263` | MLP | 0,486 → 0,486 | 0,844 → 0,844 | 0,571 → 0,549 | 0,445 → 0,453 | 0,500 → 0,496 | 0,430 → 0,424 |
| `kaggle263` | GRU | 0,462 → 0,461 | 0,853 → 0,854 | 0,599 → 0,583 | 0,402 → 0,413 | 0,481 → 0,483 | 0,408 → 0,407 |

- Lệch lớn nhất trên test theo từng metric: PR-AUC 0,010; ROC-AUC 0,025; precision 0,052; recall 0,016; F1 0,011; recall @ FPR 1% 0,016. Ngưỡng chọn trên val lệch tới 0,127 (GRU `combo4_330`: 0,432 → 0,305), kéo precision và recall lệch theo.
- Epoch tốt nhất cũng đổi ở ba ô: GRU `raw431` 2/12 → 3/13, MLP `combo4_330` 12/22 → 16/26, GRU `combo4_330` 15/25 → 7/17.
- **Thứ hạng PR-AUC của năm mô hình trong từng bộ feature không đổi** giữa hai lượt. Các bảng và nhận xét ở trên đã dùng số của lượt chạy lại; bảng này giữ số của lượt gốc để đối chiếu.
- **ROC-AUC test của GRU trên `combo4_330` là 0,818 ở lượt chạy lại, so với 0,793 ở lượt gốc.** Vẫn là ô GRU thấp nhất (hai ô kia 0,849 và 0,854) và PR-AUC test vẫn thấp nhất bảng (0,378), nhưng con số 0,793 dao động 0,025 chỉ do chạy lại. Hai lượt chạy cùng seed chưa thay được việc chạy nhiều seed.
