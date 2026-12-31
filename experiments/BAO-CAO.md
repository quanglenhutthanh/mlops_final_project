# Báo cáo thực nghiệm phát hiện gian lận trên IEEE-CIS

> Đường dẫn trong báo cáo tính từ thư mục `experiments/`. Các thư mục `archive/` (thực nghiệm ở phụ lục A, B, C) không nằm trong repo này.

Ngày lập: 20/12/2026, cập nhật 22/12/2026. Dữ liệu: bộ IEEE-CIS Fraud Detection (Kaggle 2019), phần train có nhãn: 590.540 giao dịch, 20.663 gian lận (3,50%), trải trên 182 ngày.

Báo cáo gồm ba phần chính và ba phụ lục. Phần 1 là kết quả chính của bài toán chấm từng giao dịch; phần 2 và 3 là việc chạy lại bài báo TAT-CTGAN; phụ lục A–C là các thực nghiệm giai đoạn đầu. Mỗi phần trình bày theo cùng năm mục: thuật toán, xử lý dữ liệu, số lượng dữ liệu, setup mô hình, kết quả.

## Tóm tắt

| # | Thực nghiệm | Đơn vị chấm | Tập chấm | Kết quả chính |
|---|---|---|---|---|
| 1 | Ma trận ba bộ feature × năm mô hình | Giao dịch | Test 20% cuối (chia 70/10/20) | LightGBM cao nhất ở cả ba bộ: PR-AUC 0,544; 0,571; 0,575 |
| 2 | Chạy full pipeline của tác giả | Chuỗi và giao dịch | Test 20% cuối | TAT-CTGAN ROC-AUC 0,658, thấp nhất trong 9 mô hình |
| 3 | Chạy lại từng stage của bài báo, điều chỉnh sau full pipeline | Chuỗi | Test 20% cuối | ROC-AUC 0,846–0,850 (bài ghi 0,982) |
| A | Tự làm với LightGBM (giai đoạn đầu) | Giao dịch | Validation 20% cuối | PR-AUC 0,516 → 0,624; ROC-AUC 0,903 → 0,926 |
| B | Feature của bài Kaggle hạng nhất (giai đoạn đầu) | Giao dịch | Validation 20% cuối; test 20% cuối | PR-AUC 0,690 (có nhìn tương lai); 0,633 (không nhìn tương lai) |
| C | Feature của bài báo, theo chuỗi (giai đoạn đầu) | Chuỗi và giao dịch | Test 20% cuối | PR-AUC 0,788 theo chuỗi; 0,461 theo giao dịch |

Số của các phần không so trực tiếp với nhau được, vì khác đơn vị chấm (giao dịch hay chuỗi), khác tỉ lệ gian lận trong tập chấm và khác cách chia. Phần 1 và phụ lục A–C lấy PR-AUC làm metric chính; phần 2–3 theo ROC-AUC là metric chính của bài báo.

Cấu trúc thư mục:

| Thư mục | Nội dung |
|---|---|
| `1-ma-tran-mo-hinh/` | Phần 1: notebook, script, kết quả, báo cáo `13_report.md`; code dựng ba bộ feature ở `code/dung-feature/` |
| `2-full-pipeline/` | Phần 2: code tác giả bản gốc, bản đã vá để chạy, log và kết quả |
| `3-dieu-chinh-sau-full-pipeline/` | Phần 3: notebook từng stage, script chẩn đoán, báo cáo chi tiết, code tác giả bản làm việc |
| `common/` | Code dùng chung: đọc dữ liệu, chia theo thời gian, tiền xử lý, metric |
| `archive/` | Notebook, báo cáo con và kết quả của phụ lục A, B, C, cùng một số lượt của phần 3; xem `archive/README.md` |
| `slides/` | Slide thuyết trình |

Dữ liệu gốc, checkpoint mô hình và file dự đoán không nằm trong thư mục này (dung lượng lớn, và luật cuộc thi không cho phát tán lại dữ liệu).

---

# 1. Ma trận ba bộ feature × năm mô hình, chấm từng giao dịch

Notebook: `1-ma-tran-mo-hinh/notebooks/13a_build_matrix_cache.ipynb` (dựng dữ liệu), `13_matrix_cpu.ipynb` (LR, Random Forest, LightGBM), `13_matrix_dl.ipynb` (MLP, GRU). Script: `1-ma-tran-mo-hinh/code/`; code dựng feature mà các script này dùng lại ở `code/dung-feature/` (`features.py` cho bộ tự làm; `kaggle.py`, `kaggle_state.py`, `10a_build_causal.py` cho bộ Kaggle). Kết quả: `1-ma-tran-mo-hinh/ket-qua/results_13_cpu.csv`, `results_13_dl_rerun.csv` (lượt gốc của MLP, GRU: `results_13_dl.csv`). Báo cáo chi tiết: `1-ma-tran-mo-hinh/13_report.md`.

Câu hỏi: đặt năm mô hình lên cùng ba bộ feature, cùng cách chia và cùng tập test, thì thứ hạng mô hình có đổi theo bộ feature không, và bộ feature nào giúp mô hình nào.

## 1.1 Thuật toán

| Mô hình | Loại | Đầu vào của một mẫu |
|---|---|---|
| LR (hồi quy logistic) | Tuyến tính | Feature của một giao dịch |
| Random Forest | Nhiều cây độc lập, lấy trung bình | Feature của một giao dịch |
| LightGBM | Gradient boosting trên cây: mỗi cây mới sửa phần sai của các cây trước | Feature của một giao dịch |
| MLP | Mạng nơ-ron nhiều lớp, cột phân loại qua embedding | Feature của một giao dịch |
| GRU | Mạng hồi quy | Giao dịch đang xét và tối đa 9 giao dịch trước của cùng thẻ (`uid`) |

Cả năm mô hình đều train và chấm theo từng giao dịch: mỗi giao dịch là một mẫu với nhãn của chính nó. GRU đọc thêm lịch sử gần của thẻ nhưng vẫn cho một điểm cho từng giao dịch, và đầu vào không chứa nhãn của các giao dịch trước. Cách chấm theo chuỗi của bài báo (mỗi thẻ một mẫu) nằm ở mục 2 và 3.

LightGBM hợp với dữ liệu dạng bảng như IEEE-CIS vì tự xử lý ô thiếu (dữ liệu này thiếu trung bình 45% số ô), không cần chuẩn hóa thang đo và train nhanh trên CPU.

## 1.2 Xử lý dữ liệu

- **Nguồn:** `train_transaction.csv` nối trái với `train_identity.csv` theo `TransactionID`; chỉ 24,4% giao dịch có thông tin identity.
- **Chọn cột:** bỏ `TransactionID`, `isFraud`, `TransactionDT`; còn 431 cột (400 cột số, 31 cột phân loại).
- **Mọi bước cần fit chỉ fit trên train** (bảng mã cột phân loại, chọn cột V, chuẩn hóa, điền ô thiếu).

Ba bộ feature, cùng thứ tự dòng và cùng cách chia:

| Bộ | Số cột | Cách dựng |
|---|---:|---|
| 431 cột gốc (`raw431`) | 431 | Cột gốc; cột chuỗi mã hóa thành số nguyên |
| Tự làm (`combo4_330`) | 325 | 431 cột gốc, bỏ 143 cột V tương quan cao (giữ 196 trên 339), thêm 37 feature tự làm: 2 thời gian, 3 số tiền, 13 tần suất giá trị, 19 lịch sử của thẻ theo `uid` và `card1`. Chi tiết từng nhóm ở phụ lục A.2 |
| Kaggle hạng nhất (`kaggle263`) | 263 | 216 cột của lời giải hạng nhất, thêm 47 feature "magic" theo `uid`. Chi tiết ở phụ lục B.2 |

- **Không nhìn tương lai:** feature lịch sử của bộ tự làm và thống kê theo `uid` của bộ Kaggle đều tính "đến hiện tại", tức mỗi giao dịch chỉ dùng các giao dịch từ đầu tới chính nó. Bộ Kaggle do `1-ma-tran-mo-hinh/code/dung-feature/10a_build_causal.py` dựng. Bản "cả vòng đời" như notebook gốc của Kaggle (nhìn cả giao dịch tương lai) chỉ dùng ở phụ lục B.
- **Số cột của bộ tự làm:** tên `combo4_330` giữ theo số cột dự kiến; số thực tế là 325, vì bước chọn cột V fit trên 70% train giữ 196 cột (log `13a_build_matrix_cache.log`). Ở phụ lục A, cùng cấu hình fit trên 80% train cho 330 cột.

## 1.3 Số lượng dữ liệu

Sắp theo `TransactionDT`, chia theo thời gian, không chia ngẫu nhiên:

| Tập | Số giao dịch | Tỉ lệ gian lận | Dùng để |
|---|---:|---:|---|
| Train (70% đầu) | 413.378 | 3,52% | Train mô hình |
| Validation (10% kế) | 59.053 | 3,49% | Dừng sớm, chọn ngưỡng |
| Test (20% cuối) | 118.109 | 3,44% | Báo cáo kết quả |

Khác với phụ lục A và B (chia 80/20), ở đây có tập validation riêng, nên số báo cáo trên test không tham gia vào bất kỳ lựa chọn nào.

## 1.4 Setup mô hình

| Mô hình | Cấu hình | Tinh chỉnh |
|---|---|---|
| LR | lbfgs, C = 1, tối đa 2.000 vòng (hội tụ). Cột số: cắt quantile, log1p cột lệch, điền median, cờ thiếu, chuẩn hóa; cột phân loại: one-hot hoặc số lần xuất hiện | Không |
| Random Forest | 300 cây, `min_samples_leaf` 5, `max_features` sqrt, không trọng số lớp; ô thiếu điền median | Không |
| LightGBM | Cấu hình đã tinh chỉnh (bảng dưới), tối đa 5.000 cây, dừng sớm 100 vòng theo PR-AUC trên validation | Có |
| MLP | 512 → 256 → 1, BatchNorm, ReLU, dropout 0,3; cột số xử lý như LR, cột phân loại qua embedding | Không |
| GRU | Chuỗi 10 bước, đệm trái; mỗi bước Linear 128 + ReLU → GRUCell hidden 128 → Linear → 1 | Không |

LightGBM đã tinh chỉnh (bộ tham số tìm được ở phụ lục A.4):

| Tham số | Giá trị |
|---|---|
| `learning_rate` | 0,03 |
| Số lá | 255 |
| `min_child_samples` | 100 |
| `colsample_bytree` | 0,4 |
| `subsample` | 0,8 |
| `reg_lambda` | 1,0 |

- **MLP và GRU:** AdamW, lr 1e-3, weight decay 1e-5, batch 2.048, giảm lr một nửa khi PR-AUC validation không tăng 2 epoch, tối đa 100 epoch, dừng sớm sau 10 epoch, giữ trọng số của epoch tốt nhất.
- **Mất cân bằng:** không SMOTE, không trọng số lớp.
- **Metric:** PR-AUC (chính), ROC-AUC, recall tại FPR 1%; precision, recall, F1 tại ngưỡng tối đa F1 chọn trên validation rồi áp nguyên cho test.
- Seed 42, một lượt chạy cho mỗi ô.

## 1.5 Kết quả

Đo trên test (118.109 giao dịch, 3,44% gian lận), seed 42.

**431 cột gốc**

| Mô hình | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall tại FPR 1% |
|---|---:|---:|---:|---:|---:|---:|
| LR | 0,442 | 0,860 | 0,531 | 0,374 | 0,439 | 0,360 |
| Random Forest | 0,440 | 0,884 | 0,372 | 0,417 | 0,393 | 0,317 |
| LightGBM | **0,544** | **0,906** | 0,575 | **0,486** | **0,527** | **0,462** |
| MLP | 0,461 | 0,844 | 0,574 | 0,403 | 0,473 | 0,395 |
| GRU | 0,435 | 0,849 | **0,583** | 0,374 | 0,455 | 0,379 |

**Bộ tự làm (325 cột)**

| Mô hình | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall tại FPR 1% |
|---|---:|---:|---:|---:|---:|---:|
| LR | 0,445 | 0,861 | 0,506 | 0,390 | 0,440 | 0,364 |
| Random Forest | 0,464 | 0,888 | 0,365 | 0,455 | 0,405 | 0,370 |
| LightGBM | **0,571** | **0,910** | **0,630** | **0,489** | **0,551** | **0,484** |
| MLP | 0,462 | 0,850 | 0,535 | 0,425 | 0,474 | 0,394 |
| GRU | 0,378 | 0,818 | 0,501 | 0,417 | 0,455 | 0,369 |

**Bộ Kaggle (263 cột)**

| Mô hình | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall tại FPR 1% |
|---|---:|---:|---:|---:|---:|---:|
| LR | 0,440 | 0,862 | 0,524 | 0,374 | 0,436 | 0,360 |
| Random Forest | 0,487 | 0,903 | 0,355 | **0,493** | 0,413 | 0,411 |
| LightGBM | **0,575** | **0,917** | **0,627** | **0,493** | **0,552** | **0,488** |
| MLP | 0,486 | 0,844 | 0,549 | 0,453 | 0,496 | 0,424 |
| GRU | 0,461 | 0,854 | 0,583 | 0,413 | 0,483 | 0,407 |

Nhận xét:

- **LightGBM đứng đầu trên cả ba bộ feature** về PR-AUC (0,544; 0,571; 0,575), ROC-AUC, F1 và recall tại FPR 1%. Mô hình đứng nhì cách 0,08–0,11 PR-AUC. Riêng precision trên 431 cột gốc, GRU nhỉnh hơn LightGBM (0,583 so với 0,575). LightGBM cũng là mô hình duy nhất đã tinh chỉnh, nên khoảng cách này gồm cả phần của việc tinh chỉnh.
- **Bốn mô hình còn lại nằm sát nhau, thứ tự đổi theo bộ feature.** Với 1 seed, chênh lệch cỡ 0,01 giữa các mô hình này chưa đủ để xếp hạng.
- **Feature thêm vào giúp mô hình cây và MLP, gần như không giúp LR.** Từ 431 cột gốc sang bộ Kaggle: Random Forest +0,047, LightGBM +0,031, GRU +0,026, MLP +0,025; LR dao động trong 0,440–0,445 trên cả ba bộ.
- **Với LightGBM, bộ tự làm và bộ Kaggle gần ngang nhau** (0,571 và 0,575) và đều hơn 431 cột gốc (0,544). Với 1 seed chưa xếp hạng được hai bộ này.
- **GRU không hơn MLP về PR-AUC trên bộ nào** (0,435 so với 0,461; 0,378 so với 0,462; 0,461 so với 0,486), dù được đọc thêm tối đa 9 giao dịch trước của cùng thẻ.

Hai lượt chạy (cùng máy, cùng seed 42): lượt gốc chạy bằng script, lượt thứ hai chạy trong notebook (file kết quả có hậu tố `_rerun`).

- LR, Random Forest, LightGBM: cả 9 ô của hai lượt trùng nhau ở mọi metric.
- MLP, GRU: cả 6 ô lệch hơn 0,001 giữa hai lượt, vì huấn luyện trên MPS không lặp lại từng bit. Lệch lớn nhất trên test là 0,010 PR-AUC, 0,025 ROC-AUC và 0,052 precision. Thứ hạng PR-AUC của năm mô hình trong từng bộ feature không đổi.
- Các bảng trên dùng số của lượt chạy trong notebook, tức đúng output của `13_matrix_cpu.ipynb` và `13_matrix_dl.ipynb`. Số MLP, GRU của lượt gốc nằm ở `results_13_dl.csv` và mục cuối của `13_report.md`.

Giới hạn:

- Mới chạy 1 seed; chưa có khoảng dao động giữa các seed.
- Chỉ LightGBM đã tinh chỉnh; LR, Random Forest, MLP, GRU dùng một cấu hình cố định.
- GRU trên bộ tự làm có ROC-AUC test thấp nhất bảng: 0,818 ở lượt trong notebook và 0,793 ở lượt gốc, so với 0,849–0,854 của hai ô GRU còn lại. Chưa rõ nguyên nhân, và con số này không ổn định giữa các lượt chạy.
- GRU ở đây nhỏ và đơn giản (một lớp, chuỗi 10 bước); kết quả không nói gì về các kiến trúc chuỗi khác.

---

# 2. Chạy lại full pipeline của tác giả

Code: `2-full-pipeline/code-tac-gia-goc/` (nguyên văn phụ lục) và `2-full-pipeline/code-da-va/` (bản đã vá để chạy được). Script: `scripts/run_full_pipeline.sh`. Log: `2-full-pipeline/logs/`. Kết quả: `2-full-pipeline/ket-qua/per_seed_results_seed42.json`.

## 2.1 Thuật toán

Script `run_full_pipeline.sh` chạy nối tiếp năm bước: tiền xử lý, train CTGAN (Stage 1), train Time-Aware Transformer (Stage 2), chấm mọi mô hình cho Bảng 1 (`evaluate.py`), và ablation cho Bảng 2.

Bước chấm so TAT-CTGAN với các baseline:

| Nhóm | Mô hình | Đơn vị chấm trong code |
|---|---|---|
| Mô hình điểm | LR + SMOTE, Random Forest + SMOTE, XGBoost + SMOTE, MLP + SMOTE, CTGAN + MLP | Giao dịch |
| Mô hình chuỗi | LSTM, GRU, Transformer thường, TAT-CTGAN | Chuỗi |

Baseline TCN có trong Bảng 1 của bài nhưng không có trong code phụ lục.

## 2.2 Xử lý dữ liệu

Dùng nguyên code tác giả, giống mục 3.2: 426 feature, khóa thẻ `card1`–`card6`, chia 70/10/20 theo thời gian, mỗi thẻ một chuỗi trong từng phần, giữ 50 giao dịch cuối. Khác phần 3 ở chỗ không sửa đầu vào: khóa thẻ vẫn nằm trong feature và không chuẩn hóa.

Mô hình điểm dùng SMOTE trên giao dịch train. Mô hình chuỗi dùng train đã trộn mẫu CTGAN.

## 2.3 Số lượng dữ liệu

| | Train | Validation | Test |
|---|---:|---:|---:|
| Giao dịch (mô hình điểm) | 413.378 | 59.053 | 118.109 (3,44% gian lận) |
| Chuỗi (mô hình chuỗi) | 7.850 sau khi trộn 251.355 dòng giả | 2.336 | 3.635 (14,7% gian lận) |

## 2.4 Setup mô hình

Theo `configs/default.yaml`, không tinh chỉnh:

| Mô hình | Setup |
|---|---|
| LR | `max_iter` 500, C = 1 |
| Random Forest | 200 cây, không giới hạn độ sâu |
| XGBoost | 500 cây, độ sâu 6, lr 0,05, `subsample` 0,8, `colsample_bytree` 0,8 |
| LSTM, GRU | Hidden 256, 2 lớp, dropout 0,1 |
| Transformer, TAT-CTGAN | Như mục 3.4 |
| CTGAN | Như mục 3.4 |

Số seed theo config là 5 (42–46). Code phụ lục không chạy được nguyên trạng; các chỗ đã vá:

| Lỗi | Ở bước | Cách vá |
|---|---|---|
| CLI của tiền xử lý không nhận `--config` | 1 | Thêm tham số |
| Thiếu `pyarrow` trong `requirements.txt` | 1 | Thêm gói |
| Không có thiết bị `mps` | Mọi bước | Thêm lựa chọn thiết bị |
| `ReduceLROnPlateau` không còn tham số `verbose` | 3 | Bỏ tham số |
| `LogisticRegression` không còn tham số `n_jobs` | 4 | Bỏ tham số |
| Baseline Transformer gọi thiếu đối số `deltas` | 4 | Sửa lời gọi |

Pipeline dừng ba lần vì ba lỗi sau cùng; lần chạy thứ tư mới xong seed 42.

## 2.5 Kết quả

Seed 42, đo trên test:

| Mô hình | Đơn vị chấm | ROC-AUC đo | ROC-AUC bài | PR-AUC đo | PR-AUC bài | F1 đo | F1 bài |
|---|---|---:|---:|---:|---:|---:|---:|
| LR + SMOTE | Giao dịch | 0,785 | 0,857 | 0,126 | 0,612 | 0,227 | 0,660 |
| RF + SMOTE | Giao dịch | 0,873 | 0,891 | 0,462 | 0,697 | 0,462 | 0,740 |
| XGBoost + SMOTE | Giao dịch | 0,880 | 0,912 | 0,482 | 0,741 | 0,481 | 0,775 |
| MLP + SMOTE | Giao dịch | 0,828 | 0,874 | 0,349 | 0,671 | 0,393 | 0,714 |
| CTGAN + MLP | Giao dịch | 0,839 | 0,903 | 0,341 | 0,728 | 0,348 | 0,763 |
| LSTM | Chuỗi | 0,870 | 0,931 | 0,604 | 0,789 | 0,600 | 0,812 |
| GRU | Chuỗi | 0,875 | 0,928 | 0,619 | 0,783 | 0,579 | 0,807 |
| TCN | – | không có trong code | 0,924 | – | 0,774 | – | 0,799 |
| Transformer | Chuỗi | 0,752 | 0,956 | 0,338 | 0,834 | 0,419 | 0,853 |
| TAT-CTGAN | Chuỗi | 0,658 | 0,982 | 0,346 | 0,911 | 0,448 | 0,883 |

Nhận xét:

- Thứ hạng ngược với bài: TAT-CTGAN thấp nhất, GRU và LSTM cao nhất trong nhóm chuỗi.
- Mọi mô hình đều thấp hơn số bài ghi.
- Hai nhóm chấm trên hai tập khác nhau (118.109 giao dịch, 3,44% gian lận; 3.635 chuỗi, 14,7%), nên không so trực tiếp được với nhau. Bài báo mô tả cả hai nhóm chấm theo chuỗi.

Giới hạn:

- Mới xong 1 trên 5 seed. Lượt chạy dừng giữa seed 43, log không ghi lỗi nào, chưa rõ nguyên nhân.
- Bước 5 (ablation) và các script tỉ lệ mẫu giả, độ dài chuỗi chưa chạy.
- LR chạm trần 500 vòng mà chưa hội tụ, nên số của LR không đáng tin.
- Bản vá "thiếu `deltas`" chạm vào cách gọi mô hình, nên số của baseline Transformer phụ thuộc cách vá.
- TAT-CTGAN ra 0,658 ở đây và 0,679 ở notebook `03a` của phần 3 với cùng cấu hình; chênh lệch này chưa được giải thích.
- Thư viện mới hơn nhiều so với thời điểm bài viết (torch 2.16, scikit-learn 1.10).

---

# 3. Chạy lại thực nghiệm theo từng stage của bài báo

Notebook: `3-dieu-chinh-sau-full-pipeline/notebooks/` (`01*` dữ liệu, `02*` Stage 1, `03*` Stage 2, `04` rà nhãn chuỗi; các notebook `02a`, `03d`, `03f`, `04` ở `archive/4-tai-lap-tung-stage/notebooks/`). Báo cáo chi tiết: `3-dieu-chinh-sau-full-pipeline/reports/00-tong-hop-thuc-nghiem.md`. Giả định: `ASSUMPTIONS.md`. Chỗ đã sửa trong code: `CHANGES.md`.

Code: phụ lục của bài báo (`mathematics-14-01183-s001.zip`, thư mục `tat-ctgan/`).

## 3.1 Thuật toán

TAT-CTGAN gồm hai stage:

- **Stage 1, CTGAN:** một mạng sinh đối kháng (GAN) cho dữ liệu dạng bảng, học phân phối của các giao dịch gian lận rồi sinh thêm giao dịch gian lận giả, nâng tỉ lệ gian lận trong train lên 40%.
- **Stage 2, Time-Aware Transformer:** một Transformer encoder đọc chuỗi giao dịch của một thẻ. Điểm khác Transformer thường là có thêm embedding cho khoảng thời gian giữa hai giao dịch liên tiếp, chia thành các ngưỡng từ 1 giờ đến 1 năm. Đầu ra là xác suất chuỗi có gian lận.

## 3.2 Xử lý dữ liệu

Theo code tác giả (`data/preprocessing.py`, `data/dataset.py`):

- Nối bảng transaction và identity; mã hóa cột phân loại; được 426 feature (28 cột phân loại).
- Khóa thẻ: ghép `card1` đến `card6`.
- Chia giao dịch 70/10/20 theo thời gian, rồi dựng chuỗi riêng trong từng phần: mỗi thẻ một chuỗi, bỏ thẻ dưới 3 giao dịch, giữ 50 giao dịch cuối.
- Nhãn chuỗi: chuỗi có chứa ít nhất một giao dịch gian lận.
- Mẫu giả của CTGAN chỉ trộn vào train.

Các biến thể xử lý đã chạy ở Stage 2:

| Lượt | Thay đổi so với code tác giả |
|---|---|
| `03a` | Không đổi gì (chỉ vá lỗi chặn chạy) |
| `03c` | Bỏ khóa thẻ khỏi đầu vào (theo mô tả của bài) và thêm chuẩn hóa z-score |
| `03h` | Như `03c`, dùng CTGAN của thư viện `ctgan` thay cho bản tự viết của tác giả |
| `03f` | Như `03c`, cắt chuỗi theo Algorithm 1 của bài (k = 20) |
| `03g` | Như `03c`, không trộn mẫu CTGAN |
| `03b` | XGBoost trên cùng chuỗi, không CTGAN (đối chứng) |

## 3.3 Số lượng dữ liệu

| | Train | Validation | Test |
|---|---:|---:|---:|
| Giao dịch | 413.378 | 59.053 | 118.109 |
| Chuỗi | 7.647 | 2.336 | 3.635 |
| Chuỗi sau khi trộn mẫu CTGAN | 7.850 (18,7% dương) | 2.336 (14,9%) | 3.635 (14,7%) |

- Stage 1 sinh 251.355 giao dịch gian lận giả để đạt tỉ lệ 40% theo giao dịch.
- Tập test có 534 chuỗi gian lận.
- Bài báo ghi 89.432 chuỗi, 10% có gian lận. Code sinh 13.618 chuỗi, và không cách dựng nào trong 2.047 cấu hình đã thử khớp đủ bộ số của bài.

## 3.4 Setup mô hình

Theo `configs/default.yaml` của tác giả:

| Thành phần | Setup |
|---|---|
| CTGAN | Generator và discriminator 256–256; nhiễu 128 chiều; 300 epoch; batch 500; lr 0,0002; WGAN-GP với hệ số 10; tỉ lệ gian lận đích 40% |
| Transformer | `d_model` 256; 8 head; 4 lớp; feed-forward 1.024; dropout 0,1; 3,32 triệu tham số (bài ghi 5,1 triệu) |
| Train Stage 2 | lr 0,0001; batch 32; weight decay 0,00001; dừng sớm sau 10 epoch theo ROC-AUC validation; trần 90 epoch (config tác giả: 200, mọi lượt đều dừng sớm trước trần) |
| Chấm | Ngưỡng F1 chọn trên validation |

Máy: Apple M3, 16 GB RAM, thiết bị `mps`; bài báo dùng NVIDIA A100. Mọi lượt chạy 1 seed (42); bài báo ghi trung bình 5 seed.

## 3.5 Kết quả

**Stage 1: chất lượng mẫu giả**

| Chỉ số | Bài ghi | CTGAN của tác giả | CTGAN của thư viện |
|---|---:|---:|---:|
| Độ chính xác khi phân biệt giả với thật (càng gần 0,5 càng tốt) | 0,547 | 1,000 | 0,977–1,000 |
| Độ phủ tổ hợp phân loại | 0,892 | 0,000 | 0,090 |
| Dòng giả có giá trị âm ở cột không bao giờ âm | – | 100% | 100% |

**Stage 2: chấm trên 3.635 chuỗi test**

| Lượt | Cấu hình | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR @ recall 90% |
|---|---|---:|---:|---:|---:|---:|---:|
| Bài báo | TAT-CTGAN, Bảng 1 | 0,982 | 0,911 | 0,891 | 0,876 | 0,883 | 0,038 |
| `03a` | Code tác giả nguyên trạng | 0,679 | 0,347 | 0,465 | 0,391 | 0,425 | 0,909 |
| `03c` | Bỏ khóa thẻ + z-score | 0,846 | 0,579 | 0,512 | 0,609 | 0,556 | 0,469 |
| `03h` | Như `03c`, CTGAN thư viện | 0,850 | 0,641 | 0,638 | 0,601 | 0,619 | 0,508 |
| `03f` | Như `03c`, Algorithm 1 | 0,833 | 0,543 | 0,406 | 0,642 | 0,497 | 0,474 |
| `03g` | Như `03c`, không CTGAN | 0,899 | 0,751 | 0,644 | 0,691 | 0,667 | 0,360 |
| `03b` | XGBoost trên chuỗi | 0,912 | 0,731 | 0,613 | 0,713 | 0,659 | 0,267 |

**Hai phép chẩn đoán với cách đánh giá sai có chủ đích**

Hai phép này không phải kết quả tái lập. Chúng cố tình để test chia sẻ thông tin với train, nhằm tìm xem quy trình nào sinh ra được mức điểm của bài.

| Phép thử | Cách làm | ROC-AUC |
|---|---|---:|
| T1 | Chèn mẫu CTGAN vào cả validation và test, tỉ lệ 40% | 0,989–0,999 |
| T2a, cách 1 | Chuỗi cửa sổ trượt chồng lấn, chia ngẫu nhiên theo chuỗi | 0,954 |
| T2a, cách 4 | Cùng chuỗi, chia theo thời gian trước rồi mới dựng chuỗi (sạch) | 0,890 |
| T2a, cách 3 | Cùng chuỗi, chia theo thẻ, không chung thẻ (sạch) | 0,811 |

Nhận xét:

- Không tái lập được số của bài. Đúng phương pháp của bài đạt ROC-AUC 0,846–0,850, cách bài 0,13.
- Trộn mẫu CTGAN làm kết quả kém hơn không trộn (0,850 so với 0,899), ngược kết luận của bài.
- XGBoost trên cùng chuỗi ngang hoặc hơn Transformer.
- Mọi cách đánh giá sạch đã thử không vượt 0,91. Mức 0,95–0,99 chỉ xuất hiện khi test chia sẻ thông tin với train. Đây là cơ chế đủ sức sinh ra mức điểm của bài, chưa phải bằng chứng về quy trình tác giả đã dùng.

Giới hạn: mọi lượt 1 seed. Lượt `03c` đổi hai thứ cùng lúc nên chưa tách được đóng góp riêng. Notebook `03d` chưa có kết quả. Chưa chạy ablation và T2b (Transformer trên cửa sổ trượt).


---

# Phụ lục A. Tự làm với LightGBM

> Thực nghiệm giai đoạn đầu, chia 80/20 (hoặc cách dựng chuỗi của nhóm ở phụ lục C). Kết quả chính của phần chấm từng giao dịch nay là ma trận ở mục 1. Notebook và kết quả của phụ lục này nằm trong `archive/`.

Notebook chính: `archive/1-lightgbm/notebooks/07_tuned_plus_features.ipynb`. Mốc ban đầu: `0-kham-pha/00_baseline.ipynb`. Code feature: `1-ma-tran-mo-hinh/code/dung-feature/features.py`.

## A.1 Thuật toán

LightGBM là thuật toán gradient boosting trên cây quyết định: mô hình gồm nhiều cây nhỏ, mỗi cây mới học để sửa phần sai của các cây trước. Nó hợp với dữ liệu dạng bảng như IEEE-CIS vì ba lý do:

- Tự xử lý ô thiếu, không cần điền giá trị (dữ liệu này thiếu trung bình 45% số ô).
- Không cần chuẩn hóa thang đo của cột.
- Train nhanh trên CPU với vài trăm nghìn dòng.

## A.2 Xử lý dữ liệu

- **Nguồn:** `train_transaction.csv` nối trái với `train_identity.csv` theo `TransactionID`; chỉ 24,4% giao dịch có thông tin identity.
- **Chia:** sắp theo `TransactionDT`, chia theo thời gian, không chia ngẫu nhiên.
- **Chọn cột:** bỏ `TransactionID`, `isFraud`, `TransactionDT`; còn 431 cột (400 cột số, 31 cột phân loại).
- **Cột phân loại:** mã hóa thành số nguyên, bảng mã học trên train; giá trị chưa thấy thành ô thiếu.
- **Ô thiếu:** giữ nguyên.

Bản cuối (`combo_4`) thêm 37 feature, không dùng nhãn và chỉ nhìn về quá khứ, rồi bỏ 138 cột V trùng lặp, còn 330 cột:

| Nhóm | Số cột | Nội dung |
|---|---:|---|
| Thời gian | 2 | Giờ trong ngày, thứ trong tuần |
| Số tiền | 3 | log(1 + số tiền), phần lẻ, số chữ số thập phân |
| Tần suất giá trị | 13 | Tỉ lệ xuất hiện trong train của `card1`, `card2`, `card3`, `card5`, `addr1`, `addr2`, hai cột email, `DeviceInfo`, `id_30`, `id_31`, `id_33`, `dist1` |
| Lịch sử của thẻ | 19 | Theo `uid` (= `card1` + `addr1` + ngày − `D1`) và theo `card1`: số giao dịch trước, số giờ từ giao dịch trước, số tiền trung bình trước, tỉ lệ số tiền so với trung bình, số ngày từ giao dịch đầu, số giá trị email / thiết bị / địa chỉ / khoảng cách đã thấy |
| Giảm cột V | −138 | Bỏ cột V có tương quan tuyệt đối trên 0,9 với một cột đã giữ, tính trên 100.000 dòng của train |

Nguồn ý tưởng: `uid`, mã hóa tần suất và phần lẻ của số tiền trùng với lời giải hạng nhất của cuộc thi (Chris Deotte). Các feature còn lại do nhóm tự xây. Toàn bộ được viết ở dạng chỉ nhìn quá khứ.

## A.3 Số lượng dữ liệu

| Tập | Số giao dịch | Số gian lận | Tỉ lệ gian lận | Khoảng thời gian |
|---|---:|---:|---:|---|
| Train (80% đầu) | 472.432 | 16.599 | 3,51% | ngày 1–141 |
| Validation (20% cuối) | 118.108 | 4.064 | 3,44% | ngày 141–183 |

Để đo độ ổn định có thêm CV 3 fold theo thời gian kiểu mở rộng dần: train 147.635 / 295.270 / 442.905 giao dịch, mỗi fold chấm trên 147.635 giao dịch kế tiếp.

## A.4 Setup mô hình

| Cấu hình | Tham số | Số cây |
|---|---|---|
| Mặc định | `learning_rate` 0,1; 31 lá | 100 |
| Đã tinh chỉnh | `learning_rate` 0,03; 255 lá; `min_child_samples` 100; `colsample_bytree` 0,4; `subsample` 0,8; `reg_lambda` 1,0 | Chọn bằng dừng sớm, tối đa 3.000 |

- **Dừng sớm:** theo PR-AUC trên 20% cuối của chính tập train, kiên nhẫn 100 vòng; sau đó train lại trên toàn bộ train với số cây chia 0,8.
- **Validation chỉ dùng để đo**, không tham gia dừng sớm.
- **Mất cân bằng:** bản cuối không dùng trọng số lớp hay lấy mẫu lại.
- Seed 42.

## A.5 Kết quả

Đo trên validation (118.108 giao dịch), lần chạy trên Mac:

| Cấu hình | Số cột | PR-AUC | ROC-AUC | Recall @ precision 0,5 | F1 tốt nhất | PR-AUC CV (3 fold) |
|---|---:|---:|---:|---:|---:|---:|
| Mặc định | 431 | 0,516 | 0,903 | 0,493 | 0,505 | 0,536 ± 0,021 |
| Đã tinh chỉnh | 431 | 0,593 | 0,924 | 0,598 | 0,571 | 0,589 ± 0,007 |
| Tinh chỉnh + feature (`combo_4`) | 330 | 0,624 | 0,926 | 0,631 | 0,613 | 0,612 ± 0,006 |

Các cách xử lý mất cân bằng, thử trên cấu hình mặc định:

| Cách | PR-AUC | ROC-AUC |
|---|---:|---:|
| Không xử lý | 0,516 | 0,903 |
| `scale_pos_weight` = 3 | 0,520 | 0,907 |
| Focal loss | 0,514 | 0,888 |
| SMOTE | 0,448 | 0,875 |

Nhận xét:

- Tinh chỉnh đóng góp nhiều nhất (+0,077 PR-AUC); feature thêm khoảng +0,03.
- Không cách xử lý mất cân bằng nào hơn mức nhiễu giữa các fold (khoảng 0,02); SMOTE làm kết quả kém đi.
- Số trên validation lạc quan, vì validation đã dùng để chọn cấu hình. Khi train lại `combo_4` với cách chia 70/15/15, PR-AUC trên tập test riêng là 0,554 và ROC-AUC là 0,913.


---

# Phụ lục B. Thực nghiệm theo feature của bài Kaggle hạng nhất

> Thực nghiệm giai đoạn đầu, chia 80/20 (hoặc cách dựng chuỗi của nhóm ở phụ lục C). Kết quả chính của phần chấm từng giao dịch nay là ma trận ở mục 1. Notebook và kết quả của phụ lục này nằm trong `archive/`.

Notebook chính: `archive/2-kaggle-top1/notebooks/08_kaggle_pipeline.ipynb` và `10_ml_vs_dl_tabular.ipynb`. Notebook gốc của Kaggle: `notebook-goc-kaggle_xgb-fraud-with-magic.ipynb`. Script: `1-ma-tran-mo-hinh/code/dung-feature/` (`kaggle.py`, `kaggle_state.py`, `08_kaggle_pipeline.py`, `10_ml_vs_dl_tabular.py`, `10a_build_causal.py`); script của pilot 08b, 09, 10b ở `archive/2-kaggle-top1/code/`.

## B.1 Thuật toán

Lời giải hạng nhất ("XGB Fraud with Magic", Chris Deotte) dùng XGBoost trên một bộ feature dựng tay. Ý chính của bộ feature là nhận ra từng thẻ qua khóa `uid` (= `card1` + `addr1` + ngày − `D1`), rồi tính thống kê theo `uid` (trung bình, độ lệch chuẩn, số giá trị khác nhau) và gắn vào từng giao dịch. Mô hình cây chỉ nhìn từng dòng, nên thông tin "thẻ này thường tiêu bao nhiêu" phải được tính sẵn.

Thực nghiệm này giữ nguyên bộ feature của notebook và thay XGBoost bằng LightGBM đã tinh chỉnh ở phụ lục A. Sau đó so thêm hồi quy logistic (LR) và mạng MLP có embedding trên cùng bộ feature.

## B.2 Xử lý dữ liệu

Dựng lại notebook theo đúng thứ tự cell, có kiểm tra tên và thứ tự 263 cột khớp output của notebook:

- Giữ 213 cột notebook dùng (53 cột đầu, 121 cột V đã chọn, 40 cột identity).
- Chuẩn hóa các cột D; mã hóa cột chuỗi thành số; cột số trừ giá trị nhỏ nhất rồi điền −1 cho ô thiếu.
- 28 feature cơ bản (tần suất, cột ghép như `card1_addr1`), được bộ 216 cột.
- 47 feature "magic" theo `uid`, được bộ 263 cột.

Bộ feature được tính theo hai cách:

| Cách tính | Mô tả | Dùng ở |
|---|---|---|
| Cả vòng đời (như notebook gốc) | Bảng mã và thống kê nhóm tính trên train + test Kaggle gộp lại; feature của một giao dịch dùng cả các giao dịch xảy ra sau nó | Pilot 08 |
| Đến hiện tại | Mỗi giao dịch chỉ dùng các giao dịch từ đầu tới chính nó; bảng mã chỉ học trên train | Pilot 08b, 10 |

Cách "cả vòng đời" không dùng nhãn nhưng nhìn tương lai, nên kết quả của nó chỉ là mốc tham chiếu kiểu Kaggle.

## B.3 Số lượng dữ liệu

| Thực nghiệm | Train | Validation | Test | Ghi chú |
|---|---:|---:|---:|---|
| Pilot 08, 08b | 472.432 (3,51%) | 118.108 (3,44%) | – | 506.691 dòng test Kaggle không nhãn chỉ dùng để tính bảng mã và thống kê |
| Pilot 10 | 413.378 (3,52%) | 59.053 (3,49%) | 118.109 (3,44%) | Không dùng test Kaggle |

Số trong ngoặc là tỉ lệ gian lận. Tất cả chia theo thời gian.

## B.4 Setup mô hình

| Mô hình | Setup |
|---|---|
| LightGBM | Cấu hình đã tinh chỉnh của phụ lục A. Pilot 08: dừng sớm trên 20% cuối của train, tối đa 3.000 cây. Pilot 10: dừng sớm theo PR-AUC validation, tối đa 5.000 cây |
| LR | One-hot cho 21 cột phân loại ít giá trị; 16 cột nhiều giá trị đổi thành số lần xuất hiện; cắt giá trị ngoại lai, log, điền median, chuẩn hóa; 395 đầu vào; `lbfgs`, C = 1 |
| MLP | Cùng khối số như LR; 37 cột phân loại qua embedding; kiến trúc 512 → 256 → 1, BatchNorm, ReLU, dropout 0,3; AdamW, lr 0,001, batch 2.048; dừng sớm theo PR-AUC validation |

Mỗi mô hình ở pilot 10 chạy hai bản: không xử lý mất cân bằng, và có trọng số lớp. Seed 42.

## B.5 Kết quả

**Pilot 08: bộ feature của notebook, tính cả vòng đời (validation, có nhìn tương lai)**

| Cấu hình | Số cột | PR-AUC | ROC-AUC | Recall @ precision 0,5 | PR-AUC CV (3 fold) |
|---|---:|---:|---:|---:|---:|
| Phụ lục A, `combo_3` (để so) | 468 | 0,623 | 0,928 | 0,633 | 0,613 ± 0,005 |
| 216 cột, chưa có magic | 216 | 0,645 | 0,934 | 0,660 | 0,626 ± 0,008 |
| 263 cột, có magic | 263 | 0,690 | 0,944 | 0,710 | 0,687 ± 0,016 |

**Pilot 08b: cùng 263 cột, cùng mô hình, đổi cách tính feature lúc train và lúc phục vụ (validation)**

| Train bằng | Phục vụ bằng | PR-AUC |
|---|---|---:|
| Cả vòng đời | Cả vòng đời | 0,690 |
| Cả vòng đời | Đến hiện tại | 0,575 |
| Cả vòng đời | Bảng tra tĩnh, đóng băng lúc train | 0,501 |
| Đến hiện tại | Đến hiện tại | 0,633 |

**Pilot 10: so ba mô hình trên 263 feature tính đến hiện tại (test)**

| Mô hình | PR-AUC val | PR-AUC test | ROC-AUC test | F1 test | Recall @ FPR 1% |
|---|---:|---:|---:|---:|---:|
| LR | 0,505 | 0,439 | 0,862 | 0,437 | 0,360 |
| LR có trọng số | 0,487 | 0,428 | 0,863 | 0,421 | 0,347 |
| LightGBM | 0,728 | 0,575 | 0,917 | 0,552 | 0,488 |
| LightGBM có trọng số | 0,730 | 0,584 | 0,912 | 0,571 | 0,511 |
| MLP | 0,633 | 0,499 | 0,870 | 0,507 | 0,434 |
| MLP có trọng số | 0,605 | 0,479 | 0,859 | 0,491 | 0,419 |

**Pilot 09:** trên bộ 263 cột, Autoencoder (PR-AUC 0,079) và Isolation Forest (0,106) kém xa mô hình có giám sát; SMOTE trên mô hình đã tinh chỉnh ngang đối chứng (0,689).

Nhận xét:

- 47 feature magic là phần tăng lớn nhất (+0,045 trên validation, +0,061 trên CV).
- Con số 0,690 có được nhờ biết trước tương lai. Bản không nhìn tương lai đạt 0,633, và đây là mốc so được với phụ lục A (0,624).
- Train kiểu notebook rồi phục vụ thật làm kết quả tụt xuống 0,50–0,58, nên train và phục vụ phải dùng cùng một cách tính.
- LightGBM hơn MLP khoảng 0,08 và hơn LR khoảng 0,14 PR-AUC trên test. Trọng số lớp không giúp rõ.
- Mọi mô hình tụt từ validation sang test (LightGBM −0,15), do test cách train xa hơn và có nhiều thẻ mới hơn.

Giới hạn: không chạy XGBoost của bài gốc và không nộp Kaggle, nên chưa xác nhận được điểm 0,96 của bài. Pilot 08b chỉ một lần chia. Pilot 10 mới 1 seed; LR và MLP chưa tinh chỉnh.


---

# Phụ lục C. Thực nghiệm với feature của bài báo, theo chuỗi giao dịch

> Thực nghiệm giai đoạn đầu, chia 80/20 (hoặc cách dựng chuỗi của nhóm ở phụ lục C). Kết quả chính của phần chấm từng giao dịch nay là ma trận ở mục 1. Notebook và kết quả của phụ lục này nằm trong `archive/`.

Notebook: `archive/3-feature-bai-bao-theo-chuoi/notebooks/12_paper_protocol.ipynb` (LR, LightGBM) và `12b_dl_protocol.ipynb` (MLP, GRU).

Bài báo: Chen et al., "Temporal Transformer with Conditional Tabular GAN for Credit Card Fraud Detection", *Mathematics* 2026, 14, 1183.

## C.1 Thuật toán

Bài báo không chấm từng giao dịch mà chấm theo chuỗi giao dịch của một thẻ. Thực nghiệm này giữ một bộ feature kiểu bài báo và bốn mô hình quen thuộc (LR, LightGBM, MLP, GRU), chỉ đổi cách dựng mẫu và cách chấm, để đo riêng tác động của cách chấm.

Hai cách chấm:

| | Chấm theo chuỗi (bài báo), ký hiệu A | Chấm từng giao dịch (đề tài), ký hiệu B |
|---|---|---|
| Một mẫu là gì | Một chuỗi giao dịch của một thẻ | Một giao dịch |
| Mẫu dương | Chuỗi kết thúc đúng tại một giao dịch gian lận | Giao dịch gian lận |
| Mẫu âm | Chỉ lấy từ thẻ sạch (thẻ không có gian lận nào) | Mọi giao dịch hợp lệ, kể cả của thẻ từng bị gian lận |
| Tỉ lệ dương | Khoảng 10% | 3,4% |

GRU là mạng hồi quy đọc lần lượt từng giao dịch trong chuỗi; ba mô hình còn lại nhận một vector feature đã tổng hợp.

## C.2 Xử lý dữ liệu

- **Khóa thẻ:** ghép `card1` đến `card6` (bài chỉ ghi "derived from card1–card6"). Được 14.893 thẻ; giữ 8.879 thẻ có từ 3 giao dịch trở lên.
- **28 feature**, tính trên 10 giao dịch gần nhất của thẻ, tới và gồm giao dịch đang xét:
  - Trung bình, độ lệch chuẩn, nhỏ nhất, lớn nhất của số tiền.
  - Khoảng thời gian trung bình giữa các giao dịch, số giao dịch trong cửa sổ, tần suất theo ngày.
  - Cột của giao dịch cuối: số tiền, `ProductCD`, `card4`, `card6`, `P_emaildomain`, C1–C14, D1, `dist1`.
- **Cùng một hàm tính feature cho cả A và B**, nên khác biệt kết quả chỉ đến từ cách dựng mẫu.
- **Tập A10:** mỗi giao dịch gian lận tạo một chuỗi dương; mẫu âm rút từ thẻ sạch sao cho tỉ lệ dương khoảng 10%. Validation và test dựng giống train, như bài báo.
- **Tập B:** mọi giao dịch, nhãn của chính nó.
- **Đầu vào của GRU:** chuỗi 10 giao dịch thô gần nhất của thẻ (số tiền, thời gian từ giao dịch trước, C1–C14, D1, `dist1`, bốn cột phân loại), không đưa nhãn của giao dịch trước.

Các giá trị bài báo không ghi và nhóm tự chọn: khóa thẻ, độ dài cửa sổ 10, danh sách 28 feature, cách rút mẫu âm.

## C.3 Số lượng dữ liệu

Chia 70/10/20 theo thời gian trên giao dịch, rồi dựng mẫu trong từng phần.

| Tập | Train | Validation | Test |
|---|---:|---:|---:|
| A10 (chuỗi), tỉ lệ dương | 118.011 (12,2%) | 20.280 (10,0%) | 40.080 (10,0%) |
| Trong đó chuỗi dương | 14.344 | 2.028 | 4.008 |
| B (giao dịch), tỉ lệ dương | 413.378 (3,52%) | 59.054 (3,49%) | 118.108 (3,44%) |

Bài báo ghi 89.432 chuỗi với 10% dương; cách dựng ở đây cho 178.371 chuỗi A10, không khớp.

## C.4 Setup mô hình

| Mô hình | Setup |
|---|---|
| LR | Cắt ngoại lai, log, điền median, cờ thiếu, chuẩn hóa; one-hot 4 cột phân loại; `lbfgs`, C = 1 |
| LightGBM | Cấu hình đã tinh chỉnh của phụ lục A; tối đa 5.000 cây, dừng sớm theo PR-AUC validation |
| MLP | 24 cột số xử lý như LR, 4 cột phân loại qua embedding; 512 → 256 → 1, dropout 0,3 |
| GRU | Mỗi bước qua lớp tuyến tính 64 + ReLU, rồi GRU 1 lớp, hidden 128 |

- MLP và GRU: AdamW, lr 0,001, batch 2.048, tối đa 40 epoch, dừng sớm sau 5 epoch không cải thiện.
- Không dùng SMOTE hay CTGAN.
- LR và LightGBM chạy 3 seed (42, 7, 2026); MLP và GRU 1 seed.

## C.5 Kết quả

Đo trên test. "A10 → B" nghĩa là train trên A10 rồi chấm trên B.

| Mô hình | PR-AUC, A10 → A10 | ROC-AUC, A10 → A10 | PR-AUC, B → B | ROC-AUC, B → B | PR-AUC, A10 → B |
|---|---:|---:|---:|---:|---:|
| LR | 0,747 | 0,920 | 0,402 | 0,842 | 0,198 |
| LightGBM | 0,788 | 0,939 | 0,461 | 0,875 | 0,230 |
| MLP | 0,786 | 0,936 | 0,445 | 0,869 | 0,214 |
| GRU | 0,785 | 0,934 | 0,384 | 0,849 | 0,190 |

Độ lệch giữa 3 seed của LR và LightGBM không quá 0,005 PR-AUC.

Đối chiếu với Bảng 1 của bài báo (PR-AUC, chấm theo chuỗi):

| Mô hình | Bài báo | Thực nghiệm này (A10) |
|---|---:|---:|
| LR | 0,612 (có SMOTE) | 0,747 |
| Cây tăng cường | 0,741 (XGBoost + SMOTE) | 0,788 (LightGBM) |
| MLP | 0,671 (có SMOTE) | 0,786 |
| GRU | 0,783 | 0,785 |
| TAT-CTGAN | 0,911 | chưa cài |

Nhận xét:

- Chỉ đổi cách chấm, PR-AUC của cùng một mô hình tăng khoảng 0,33 (LightGBM: 0,461 → 0,788). Khoảng một nửa đến từ tỉ lệ dương cao hơn (3,4% → 10%), nửa còn lại từ việc mẫu âm chỉ lấy ở thẻ sạch.
- Dưới cách chấm theo chuỗi, bốn mô hình gần bằng nhau (0,75–0,79) và đều ngang hoặc cao hơn baseline của bài báo, dù không dùng SMOTE.
- Mô hình train theo chuỗi rồi đem chấm từng giao dịch chỉ đạt 0,19–0,23, bằng một nửa mô hình train thẳng trên giao dịch.
- Ở cách chấm từng giao dịch, GRU không hơn MLP hay LightGBM.

Giới hạn: MLP và GRU 1 seed, GRU chưa tinh chỉnh và chỉ nhìn 10 giao dịch. Cách dựng mẫu âm phụ thuộc nhãn, nên không áp dụng được khi chấm thật.

