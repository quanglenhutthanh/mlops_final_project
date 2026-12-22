# Đối chiếu slide với các file thực nghiệm trong `submission/`

> Cập nhật 22/12/2026: bảng này lập trước khi tổ chức lại `submission/`. Từ đó đến nay: (1) thư mục đổi tên: `6-ma-tran-mo-hinh/` → `1-ma-tran-mo-hinh/`, `5-full-pipeline/` → `2-full-pipeline/`, `4-tai-lap-tung-stage/` → `3-dieu-chinh-sau-full-pipeline/`; (2) các phần ở mục 3.4 (điểm 18–21) đã chuyển vào `archive/`, phần code và log còn dùng của `1-lightgbm/`, `2-kaggle-top1/` gom về `1-ma-tran-mo-hinh/code/dung-feature/` và `1-ma-tran-mo-hinh/ket-qua/`; (3) slide hai cách chấm (frame 12 trong bảng) nay là frame 7; (4) `BAO-CAO.md` đánh số lại: mục 1 là ma trận, mục 2 là full pipeline, mục 3 là từng stage, ba mục đầu cũ thành phụ lục A, B, C. Đường dẫn, số frame và số mục bên dưới là của thời điểm lập bảng; xem `README.md` cho bản hiện tại.

Ngày lập: 22/12/2026. Slide đã đối chiếu: `slides/slides-thuc-nghiem.tex`, bản 18 frame, 598 dòng, sửa lần cuối 22/12/2026 00:11:48. `BAO-CAO.md` sửa lần cuối 21/12/2026 23:16:51.

Bản slide này đã bỏ frame "Mức điểm do cách chấm quyết định…" (bảng PR-AUC của pilot 12) và câu kết luận dựa trên nó. Các frame sau đó lùi một số: full pipeline là frame 13, các lượt điều chỉnh là frame 14, kết luận là frame 15, phụ lục là frame 17 và 18. Frame 12 ("Bài báo chấm theo chuỗi, đồ án chấm từng giao dịch…") đã được viết lại: cột "chấm theo chuỗi" giờ mô tả code phụ lục của tác giả, không còn mô tả cách dựng chuỗi của pilot 12.

Cách làm: mở từng file kết quả gốc (CSV, JSON, log, output của notebook, code, config) rồi so từng số. Số trung bình nhiều seed và số làm tròn được tính lại từ file gốc. Không chạy lại thực nghiệm nào. Mọi đường dẫn tính từ `submission/`; đường dẫn bắt đầu bằng `../` nằm ngoài thư mục nộp.

Tổng kết Bảng 1: 35 dòng. **Khớp: 31. Lệch: 3. Chỉ có trong `BAO-CAO.md`: 1. Không tìm thấy nguồn: 0.** Trong 31 dòng khớp có 2 dòng phải dùng nguồn ngoài `submission/` (PDF bài báo), đã ghi rõ ở cột kết luận.

## Bảng 1. Slide → thực nghiệm

Frame 2 (Nội dung) và frame 16 (Tài liệu tham khảo) không có số liệu thực nghiệm. Frame 4 chỉ lặp lại số của frame 3.

| # | Frame | Tiêu đề (rút gọn) | Số chính trên frame | Thực nghiệm | File gốc đã đối chiếu | Kết luận |
|---|---|---|---|---|---|---|
| 1 | 1 | Trang đầu, phần tóm tắt | 590.540; 3,50%; PR-AUC 0,544; 0,571; 0,575; ROC-AUC 0,658; 0,846–0,899; 0,982 | Lặp lại số của frame 3, 9–11, 13, 14 | Xem các dòng 2, 14–16, 19, 24–26, 28 | Khớp. Câu "Mọi kết quả mới chạy một seed" đúng với những gì còn trên slide |
| 2 | 3 | IEEE-CIS: tổng quan dữ liệu | 590.540 giao dịch; 20.663 gian lận; 3,50%; 24,4% có identity | Kiểm dữ liệu `01` | `4-tai-lap-tung-stage/reports/01_data_check.json` (590540; 20663; 0,03499; 144233/590540 = 24,42%) | Khớp |
| 3 | 3 | (như trên) | 431 cột feature = 400 số + 31 phân loại | Pilot 13a | `6-ma-tran-mo-hinh/ket-qua/13a_build_matrix_cache.log` ("raw431: 431 cột", "cat_cols 31"); output notebook `13_matrix_dl.ipynb` ("431 feature (400 số, 31 phân loại)") | Khớp |
| 4 | 3 | (như trên) | 183 ngày | Kiểm dữ liệu `01` | `01_data_check.json`: `TransactionDT` từ ngày 1,0 đến ngày 182,999 | **Lệch**: slide 183 ngày; file cho khoảng dài 182 ngày (mốc cuối là ngày 183,0) |
| 5 | 3 | (như trên) | Tỉ lệ ô thiếu trung bình 45% | Không có file kết quả nào trong `submission/` ghi số này | `BAO-CAO.md` mục 1.1 | **Chỉ có trong `BAO-CAO.md`**. Em tự tính từ `../cache/train.pkl`: 45,4% trên 431 cột feature, tức số đúng |
| 6 | 4 | Chỉ 3,50% là gian lận | 20.663 / 590.540 = 3,50%; 96,50% | Như dòng 2 | `01_data_check.json` | Khớp (3,499%) |
| 7 | 5 | Năm mô hình chấm từng giao dịch | LR `lbfgs`, C = 1; RF 300 cây, lá 5, `sqrt`; MLP 512 → 256 → 1, dropout 0,3, AdamW, lr 0,001, batch 2.048; GRU chuỗi 10, hidden 128 | Pilot 13 | `6-ma-tran-mo-hinh/code/13_matrix_cpu.py` (dòng 253–267, 299, 327); `code/13_matrix_dl.py` (dòng 65, 236, 250, 288); cột `notes` của `ket-qua/results_13_cpu.csv` | Khớp |
| 8 | 6 | TAT-CTGAN: hai stage | CTGAN 256–256, WGAN-GP, 300 epoch; Transformer 4 lớp, 8 head, `d_model` 256; ngưỡng thời gian 1 giờ đến 1 năm; train trộn 40% | Config của tác giả | `5-full-pipeline/code-tac-gia-goc/configs/default.yaml` | Khớp. 40% là tỉ lệ theo dòng giao dịch; theo chuỗi train chỉ còn 18,7% (output `03a`, `03c`) |
| 9 | 7 | Ba bộ feature | Tự làm 325 cột; 431 gốc + 37 feature (2 + 3 + 13 + 19); ngưỡng tương quan 0,9 | Pilot 13a, code feature | `13a_build_matrix_cache.log` ("325 cột", "TIME_AMT 5 cột, UID_PAST 19 cột", "giữ 196/339 cột V"); `1-lightgbm/code/features.py` (`fe_hour`, `fe_dow`; 3 cột `fe_amt_*`; `FREQ_COLS` 13 cột; `VReducer` ngưỡng 0,9) | Khớp (431 − 143 + 37 = 325) |
| 10 | 7 | (như trên) | Kaggle 263 cột = 216 cơ bản + 47 magic; `uid` = `card1` + `addr1` + (ngày − `D1`) | Pilot 08, 10a | `2-kaggle-top1/ket-qua/08_kaggle_pipeline.log` ("Không magic: 216 cột", "Có magic: 263 cột", "47 feature magic theo uid"); `2-kaggle-top1/code/kaggle.py` dòng 217 | Khớp |
| 11 | 7 | (như trên) | Bài báo 28 feature, 10 giao dịch gần nhất | Pilot 12 | `3-feature-bai-bao-theo-chuoi/ket-qua/12_paper_protocol.log` ("K = 10", "28 feature (24 số + 4 categorical)") | Khớp |
| 12 | 8 | Setup: chia 70/10/20 | 413.378 / 59.053 / 118.109; 3,52% / 3,49% / 3,44%; seed 42 | Pilot 13a | `13a_build_matrix_cache.log` (0,03517; 0,03490; 0,03441) | Khớp |
| 13 | 8 | LightGBM đã tinh chỉnh | lr 0,03; 255 lá; `min_child_samples` 100; `colsample_bytree` 0,4; `subsample` 0,8; `reg_lambda` 1,0; tối đa 5.000 cây; dừng sớm 100 vòng trên validation | Pilot 13 | `6-ma-tran-mo-hinh/code/13_matrix_cpu.py` dòng 253–267 | Khớp với code. Chú thích bảng ghi "mục 1.4", nhưng mục 1.4 của `BAO-CAO.md` ghi tối đa 3.000 cây và dừng sớm trên 20% cuối của train |
| 14 | 9 | 431 cột gốc: bảng sáu metric | 30 số của 5 mô hình; PR-AUC LightGBM 0,544 | Pilot 13, lượt gốc | `6-ma-tran-mo-hinh/ket-qua/results_13_cpu.csv`, `results_13_dl.csv` (dòng `raw431`) | Khớp cả 30 số; ba gạch đầu dòng cũng khớp |
| 15 | 10 | Bộ tự làm: bảng sáu metric | 30 số; LightGBM 0,571; GRU ROC-AUC 0,793, PR-AUC 0,389 | Pilot 13, lượt gốc | Như trên (dòng `combo4_330`) | Khớp cả 30 số. Số GRU phụ thuộc lượt chạy (xem mục 3) |
| 16 | 11 | Bộ Kaggle: bảng sáu metric | 30 số; LightGBM 0,575; RF recall 0,493 | Pilot 13, lượt gốc | Như trên (dòng `kaggle263`) | Khớp cả 30 số. Recall của RF là 0,4926, của LightGBM 0,4929 |
| 17 | 11 | (gạch đầu dòng) | Bộ tự làm và bộ Kaggle chênh 0,004 | Pilot 13 | `results_13_cpu.csv`: 0,57520 − 0,57055 | **Lệch**: slide 0,004 (trừ hai số đã làm tròn); file cho 0,0046, tức 0,005. `13_report.md` cũng ghi 0,005 |
| 18 | 12 | Hai cách dựng mẫu và chấm | Chuỗi tối đa 50 giao dịch cuối của thẻ; loại thẻ dưới 3 giao dịch; dương nếu thẻ có ít nhất một giao dịch gian lận; test 118.109 giao dịch, 3,44%; 3.635 chuỗi, 534 dương, 14,7% | Code dựng chuỗi của tác giả; pilot 13a; full pipeline | `5-full-pipeline/code-da-va/data/dataset.py` hàm `build_sequence_dataset` (dòng 57–81; trùng từng byte với bản ở `code-tac-gia-goc/`); `code-tac-gia-goc/configs/default.yaml` (`min_seq_len: 3`, `max_seq_len: 50`); `5-full-pipeline/logs/pipeline_run4_evaluate.log` ("Built 3635 sequences … 0.1469"); `4-tai-lap-tung-stage/diagnostics/t1_results.csv` (3635; 534); `6-ma-tran-mo-hinh/ket-qua/13a_build_matrix_cache.log` | Khớp |
| 19 | 13 | Full pipeline: cột "đo" | 18 số ROC-AUC và PR-AUC của 9 mô hình; TAT-CTGAN 0,658 / 0,346 | Full pipeline seed 42 | `5-full-pipeline/ket-qua/per_seed_results_seed42.json` | Khớp cả 18 số |
| 20 | 13 | Full pipeline: cột "bài" | 18 số của Bảng 1 bài báo; TAT-CTGAN 0,982 / 0,911 | Bài báo | `../refs/mathematics-14-01183.pdf` (Bảng 1). Trong `submission/`: đủ 18 số chỉ có ở `BAO-CAO.md` mục 5.5; dòng TAT-CTGAN có ở `4-tai-lap-tung-stage/ket-qua/stage2_ctgan_lib/comparison.csv`; dòng XGBoost có ở output `03b` | Khớp cả 18 số **với PDF nằm ngoài `submission/`** |
| 21 | 13 | (tiêu đề nhóm, gạch đầu dòng) | 118.109 giao dịch, 3,44%; 3.635 chuỗi, 14,7%; 1 trên 5 seed; LR chưa hội tụ | Full pipeline | `5-full-pipeline/logs/pipeline.log` dòng 15–16; `logs/pipeline_run4_evaluate.log` ("Seed 1/5", "lbfgs failed to converge after 500", "Built 3635 sequences … 0.1469") | Khớp |
| 22 | 13 | (gạch đầu dòng) | Phải vá 6 lỗi | Full pipeline | So `5-full-pipeline/code-tac-gia-goc/` với `code-da-va/`: `--config`, `pyarrow`, thiết bị `mps`, `verbose`, `n_jobs`, `deltas`; `logs/pipeline_run2.log`, `pipeline_run3_evaluate.log` ghi hai lỗi sau cùng | Khớp (đếm được 6 chỗ sửa, thêm 1 chỗ chỉ ghi kết quả từng seed ra JSON). Bảng liệt kê chỉ có ở `BAO-CAO.md` mục 5.4 |
| 23 | 14 | Điều chỉnh: lượt `03a` | 0,679 / 0,347 / 0,425 / 0,909 | `03a` | Output cell cuối của `4-tai-lap-tung-stage/notebooks/03a_stage2_thu.ipynb` | Khớp. Không có file CSV hay JSON riêng cho `03a` |
| 24 | 14 | Lượt `03c` | 0,846 / 0,579 / 0,556 / 0,469 | `03c` | Output của `notebooks/03c_stage2_chuan_hoa.ipynb`; `ket-qua/stage2_ctgan_lib/comparison.csv`; `diagnostics/t1_results.csv` (dòng tỉ lệ 0,0) | Khớp |
| 25 | 14 | Lượt `03h` | 0,850 / 0,641 / 0,619 / 0,508 | `03h` | `ket-qua/stage2_ctgan_lib/results.json` (0,8500; 0,6412; 0,6191; 0,5079) | Khớp |
| 26 | 14 | Lượt `03g` | 0,899 / 0,751 / 0,667 / 0,360 | `03g` | `ket-qua/stage2_no_ctgan/results.json` (0,8994; 0,7509; 0,6667; 0,3602) | Khớp |
| 27 | 14 | Đối chứng `03b` | 0,912 / 0,731 / 0,659 / 0,267 | `03b` | Output của `notebooks/03b_xgb_chan_doan.ipynb`; `comparison.csv` | Khớp |
| 28 | 14 | Dòng "Bài báo" | 0,982 / 0,911 / 0,883 / 0,038 | Bài báo, Bảng 1 | `comparison.csv`; `../refs/mathematics-14-01183.pdf` | Khớp |
| 29 | 14 | (ghi chú dưới bảng) | 426 feature, còn 425; 7.647 / 2.336 / 3.635 chuỗi; 534 chuỗi gian lận; 0,658 và 0,679 | `03a`–`03h`, full pipeline | Output `03c` ("426 → 425"); `reports/01_data_check.json`; output `03a`, `03c`, `03g`; `stage2_ctgan_lib/results.json` | **Lệch một phần**: 7.647 là số chuỗi train thật, chỉ đúng cho `03g` và `03b`. Các lượt `03a`, `03c`, `03h` train trên 7.850 chuỗi (đã trộn mẫu CTGAN). Các số còn lại khớp |
| 30 | 14 | (gạch đầu dòng) | 0,679 → 0,846; 1,000 so với 0,547; cách bài 0,083; XGBoost 0,912 | `03a`, `03c`, `03g`, `03b`, `02c` | Như dòng 25–29; `ket-qua/ctgan_lib_e300/quality.csv` | Khớp (0,982 − 0,899 = 0,083) |
| 31 | 15 | Kết luận và giới hạn | Lặp lại: 0,544; 0,571; 0,575; 0,658; 0,846–0,899; 0,982; 0,912; 0,95–0,99 | Pilot 13, full pipeline, `03*`, T1, T2a | Như các dòng 14–16, 19, 24–27, 35 | Khớp về số. Câu "Mọi cách đánh giá sạch … không vượt 0,912" chỉ đúng trong phần chấm theo chuỗi (xem mục 3) |
| 32 | 17 | Phụ lục: chất lượng mẫu giả Stage 1 | 0,547 / 1,000 / 0,977–1,000; 0,892 / 0,000 / 0,090; 100% / 100% | `02b` (CTGAN tác giả), `02c` (thư viện `ctgan`) | `4-tai-lap-tung-stage/ket-qua/ctgan_lib_e300/quality.csv`; output `02c` | Khớp |
| 33 | 17 | Phụ lục: setup tái lập | `default.yaml`; 426 feature; khóa `card1`–`card6`; Apple M3 (`mps`), 1 seed; bài báo A100, 5 seed | Phần tái lập | `logs/pipeline.log` ("Feature dimensions: 426"); output các notebook `03*` ("thiết bị: mps"); `4-tai-lap-tung-stage/ASSUMPTIONS.md` dòng 10 (Apple M3); `default.yaml` (`n_seeds: 5`); A100: `../refs/mathematics-14-01183.pdf` | Khớp. A100 chỉ kiểm được **với PDF nằm ngoài `submission/`** |
| 34 | 17 | Phụ lục: số lượng dữ liệu | 7.647 / 2.336 / 3.635 chuỗi; 251.355 dòng giả; 89.432; 13.618; 2.047 cấu hình | `01`, `01b`, `02b` | `reports/01_data_check.json`; output `02b` ("Số gian lận giả cần sinh: 251355"); `reports/01b_truy_nguon_89432.csv` (2.047 dòng) | Khớp (7.647 + 2.336 + 3.635 = 13.618) |
| 35 | 18 | Phụ lục: T1, T2a | T1 0,989–0,999; T2a cách 1: 0,954; cách 4: 0,890; cách 3: 0,811 | T1, T2a | `4-tai-lap-tung-stage/diagnostics/t1_results.csv` (dòng tỉ lệ 0,4: 0,9894; 0,9962; 0,9994); `diagnostics/t2a_results.csv` | Khớp |

## Bảng 2. Thực nghiệm → file

Cột "Notebook" ghi rõ có output thật hay không. Em đã đếm: mọi notebook trong `submission/` đều có output, trừ `4-tai-lap-tung-stage/notebooks/03d_stage2_uid_w20.ipynb` (0 output).

| Thực nghiệm | Notebook | Script hoặc code | File kết quả | Log | Báo cáo con | Frame dùng |
|---|---|---|---|---|---|---|
| Pilot 13a: dựng cache `raw431`, `combo4_330` | `6-ma-tran-mo-hinh/notebooks/13a_build_matrix_cache.ipynb` (có output, của lượt chạy lại) | `6-ma-tran-mo-hinh/code/13a_build_matrix_cache.py` | Cache parquet không nằm trong `submission/` (ở `../pilot/cache/`) | `ket-qua/13a_build_matrix_cache.log` | `6-ma-tran-mo-hinh/13_report.md` | 3, 7, 8 |
| Pilot 13, luồng CPU: LR, Random Forest, LightGBM | `notebooks/13_matrix_cpu.ipynb` (có output, của lượt chạy lại, trùng lượt gốc) | `code/13_matrix_cpu.py` | `ket-qua/results_13_cpu.csv` (slide dùng), `results_13_cpu_rerun.csv` | `ket-qua/13_matrix_cpu.log`, `13_matrix_cpu_rerun.log` | `13_report.md` | 1, 5, 8, 9, 10, 11, 15 |
| Pilot 13, luồng DL: MLP, GRU | `notebooks/13_matrix_dl.ipynb` (có output, của lượt chạy lại; **số trong notebook khác số trên slide**) | `code/13_matrix_dl.py` | `ket-qua/results_13_dl.csv` (slide dùng), `results_13_dl_rerun.csv` | `ket-qua/13_matrix_dl.log`, `13_matrix_dl_rerun.log` | `13_report.md` | 5, 9, 10, 11 |
| Bộ feature tự làm (`combo_4`) | Không có notebook riêng cho cách chia 70/10/20; `1-lightgbm/notebooks/05_feature_engineering.ipynb`, `07_tuned_plus_features.ipynb` là giai đoạn 80/20 | `1-lightgbm/code/features.py` | Không có file riêng | Không | `1-lightgbm/07_report.md` (giai đoạn 80/20) | 7 |
| Bộ feature Kaggle tính "đến hiện tại" (pilot 10a) | **Chỉ có script, không có notebook** | `2-kaggle-top1/code/10a_build_causal.py`, `kaggle.py`, `kaggle_state.py` | Cache parquet không nằm trong `submission/` | `2-kaggle-top1/ket-qua/10a_build_causal.log`; số cột 216 / 263 ở `08_kaggle_pipeline.log` | `2-kaggle-top1/10_report.md` | 7, và là đầu vào của frame 11 |
| Pilot 12: LR, LightGBM trên 28 feature, 3 seed | `3-feature-bai-bao-theo-chuoi/notebooks/12_paper_protocol.ipynb` (có output, seed 42) | `code/12_paper_protocol.py` | `ket-qua/results_12.csv`, `results_12_s7.csv`, `results_12_s2026.csv` | `ket-qua/12_paper_protocol.log`, `_s7.log`, `_s2026.log` | `12_report.md` | 7 (chỉ số 28 feature và K = 10); **không còn frame nào dùng số kết quả** |
| Pilot 12b: MLP, GRU, 1 seed | `notebooks/12b_dl_protocol.ipynb` (có output) | `code/12b_dl_protocol.py` | `ket-qua/results_12b.csv` | `ket-qua/12b_dl_protocol.log` | `12b_report.md` | **Không còn frame nào dùng** |
| `01`: kiểm dữ liệu và số chuỗi | `4-tai-lap-tung-stage/notebooks/01_data_check.ipynb` (có output) | Trong notebook | `reports/01_data_check.json` | Không | `reports/01-du-lieu.md` | 3, 4, 14, 17 |
| `01b`: truy nguồn 89.432 chuỗi | `notebooks/01b_truy_nguon_89432.ipynb` (có output) | Trong notebook | `reports/01b_truy_nguon_89432.csv` | Không | `reports/01b-truy-nguon-89432.md` | 17 |
| `02b`: CTGAN của tác giả, 300 epoch | `notebooks/02b_ctgan_can_bang.ipynb` (có output) | Code tác giả ở `tat-ctgan-ban-lam-viec/` | Không có file riêng; số chất lượng nằm ở cột "CTGANFraud (02b)" của `quality.csv` | Không | `reports/00-tong-hop-thuc-nghiem.md` | 6, 17 |
| `02c`: CTGAN bằng thư viện `ctgan` | `notebooks/02c_ctgan_thu_vien.ipynb` (có output) | Trong notebook | `ket-qua/ctgan_lib_e300/quality.csv`, `loss.csv` | Không | `reports/00-tong-hop-thuc-nghiem.md` | 14, 17 |
| `03a`: Stage 2, code tác giả | `notebooks/03a_stage2_thu.ipynb` (có output) | Code tác giả, vá trong notebook | **Không có file kết quả**; số chỉ nằm trong output notebook | Không | `reports/00-tong-hop-thuc-nghiem.md` | 14 |
| `03b`: XGBoost trên cùng chuỗi | `notebooks/03b_xgb_chan_doan.ipynb` (có output) | Trong notebook | Dòng `03b` của `ket-qua/stage2_ctgan_lib/comparison.csv` | Không | Như trên | 14, 15 |
| `03c`: bỏ khóa thẻ, z-score | `notebooks/03c_stage2_chuan_hoa.ipynb` (có output) | Code tác giả, sửa đầu vào trong notebook | Dòng `03c` của `comparison.csv`; `diagnostics/t1_results.csv` | Không | Như trên | 1, 14, 15 |
| `03h`: CTGAN thư viện | `notebooks/03h_stage2_ctgan_thu_vien.ipynb` (có output) | Như trên | `ket-qua/stage2_ctgan_lib/results.json`, `comparison.csv` | Không | Như trên | 14 |
| `03g`: không trộn CTGAN | `notebooks/03g_stage2_khong_ctgan.ipynb` (có output) | Như trên | `ket-qua/stage2_no_ctgan/results.json` | Không | Như trên | 1, 14, 15 |
| T1: chèn mẫu CTGAN vào validation và test | **Chỉ có script, không có notebook** | `diagnostics/t1_inject_test.py`, `t1_check.py` | `diagnostics/t1_results.csv` | `diagnostics/t1_inject_test.log`, `t1_check.log` | `reports/00-tong-hop-thuc-nghiem.md` | 15, 18 |
| T2a: cửa sổ trượt, bốn cách chia | **Chỉ có script, không có notebook** | `diagnostics/t2a_sliding_split.py`, `t2a_subset.py` | `diagnostics/t2a_results.csv` | `diagnostics/t2a_sliding_split.log`, `t2a_subset.log` | Như trên | 15, 18 |
| Full pipeline của tác giả, seed 42 | **Chỉ có script, không có notebook** | `5-full-pipeline/code-da-va/` (bản đã vá; cách dựng chuỗi ở `data/dataset.py`), `scripts/run_full_pipeline.sh`, `run_pipeline_no_ablation.sh`, `resume_step3_4.sh`; bản gốc ở `code-tac-gia-goc/` | `5-full-pipeline/ket-qua/per_seed_results_seed42.json` | `logs/pipeline.log` (lượt 1), `pipeline_run2.log`, `pipeline_run3_evaluate.log`, `pipeline_run4_evaluate.log` | Không có báo cáo con; chỉ có `BAO-CAO.md` mục 5 | 1, 12, 13, 14, 15 |

## 3. Điểm cần boss xem

Xếp theo mức quan trọng trong từng nhóm.

### 3.1 Lệch và thiếu nguồn

1. **Frame 14, ghi chú dưới bảng: "7.647 / 2.336 / 3.635 chuỗi train / validation / test".** Ba lượt `03a`, `03c`, `03h` train trên 7.850 chuỗi, vì đã trộn mẫu CTGAN (output notebook: "Train sequences: 7850"; `stage2_ctgan_lib/results.json`: `"n": 7850`). 7.647 là số chuỗi thật, chỉ đúng cho `03g` và `03b`. Frame 17 ghi 7.647 trong ngữ cảnh "chia rồi dựng chuỗi" thì đúng.
2. **Frame 11: "chênh 0,004".** Số chưa làm tròn là 0,5752 và 0,5706, chênh 0,0046, tức 0,005. `13_report.md` ghi 0,005.
3. **Frame 3: "183 ngày".** `TransactionDT` chạy từ ngày 1,0 đến ngày 182,999, tức dài 182 ngày. `BAO-CAO.md` cũng ghi 183.
4. **Frame 3: "thiếu trung bình 45% số ô"** (cũng nằm trên tiêu đề frame). Không file kết quả nào trong `submission/` ghi số này. Em tính lại từ `../cache/train.pkl` được 45,4%, nên số đúng nhưng thiếu file chứng minh trong thư mục nộp.
5. **Frame 13, cột "bài", và "A100" ở frame 17.** Nguồn gốc là PDF bài báo ở `../refs/`, không nằm trong `submission/`. Nếu thầy hỏi nguồn thì boss cần mở PDF.
6. **Chú thích trích sai mục của `BAO-CAO.md`.** `BAO-CAO.md` chưa có mục nào cho pilot 13 (chỉ có một dòng ở bảng thư mục). Frame 8 ghi "LightGBM đã tinh chỉnh (mục 1.4)", nhưng mục 1.4 ghi tối đa 3.000 cây và dừng sớm trên 20% cuối của train; slide ghi 5.000 cây và dừng sớm trên validation, đúng với code pilot 13. Frame 5 ghi "cấu hình của ma trận ở mục 4": đó là mục 4 của slide, còn mục 4 của `BAO-CAO.md` là phần tái lập. Frame 7 ghi 325 cột, `BAO-CAO.md` mục 1.2 ghi 330 cột và bỏ 138 cột V (cách chia 80/20); slide đã có ghi chú giải thích ở frame 10.
7. **Frame 12 sau khi viết lại đã khớp code tác giả; còn hai chi tiết nhỏ.** (a) Tiêu đề vẫn ghi "Bài báo chấm theo chuỗi", trong khi cột phải mô tả code phụ lục. Lời văn của bài (Algorithm 1) dựng chuỗi khác: chuỗi dương kết thúc tại giao dịch gian lận; đó là cách của pilot 12 và lượt `03f`, cả hai không còn trên slide. (b) Nhãn tính trên toàn bộ giao dịch của thẻ trong phần test, rồi mới cắt còn 50 giao dịch cuối (`dataset.py` dòng 76–81). Theo `4-tai-lap-tung-stage/reports/01_data_check.json`, 58 trong 534 chuỗi dương của test không còn giao dịch gian lận nào trong đoạn mô hình được đọc. "Thẻ" ở đây cũng là thẻ trong từng phần train, validation, test, dựng riêng sau khi chia. Frame 7 vẫn ghi "bài báo (28 feature)"; số 28 và "10 giao dịch gần nhất" khớp `12_paper_protocol.log`, và đây là chỗ duy nhất pilot 12 còn xuất hiện trên slide.

### 3.2 Số phụ thuộc lượt chạy

8. **MLP và GRU của ma trận (frame 9, 10, 11).** Slide dùng lượt gốc (`results_13_dl.csv`). Lượt chạy lại cùng seed 42 (`results_13_dl_rerun.csv`) lệch ở cả 6 ô. LR, Random Forest, LightGBM trùng tuyệt đối giữa hai lượt.

   | Bộ feature | Mô hình | PR-AUC gốc → chạy lại | ROC-AUC gốc → chạy lại | Precision gốc → chạy lại |
   |---|---|---|---|---|
   | 431 cột gốc | MLP | 0,453 → 0,461 | 0,846 → 0,844 | 0,530 → 0,574 |
   | 431 cột gốc | GRU | 0,432 → 0,435 | 0,861 → 0,849 | 0,531 → 0,583 |
   | Tự làm | MLP | 0,461 → 0,462 | 0,860 → 0,850 | 0,532 → 0,535 |
   | Tự làm | GRU | 0,389 → 0,378 | **0,793 → 0,818** | 0,516 → 0,501 |
   | Kaggle | MLP | 0,486 → 0,486 | 0,844 → 0,844 | 0,571 → 0,549 |
   | Kaggle | GRU | 0,462 → 0,461 | 0,853 → 0,854 | 0,599 → 0,583 |

   - Lệch lớn nhất: PR-AUC 0,010; ROC-AUC 0,025; precision 0,052.
   - Frame 10 nêu riêng "GRU có ROC-AUC test thấp bất thường (0,793)". Lượt chạy lại cho 0,818. Con số này dao động 0,025 chỉ do chạy lại.
   - Frame 9 ghi "bốn mô hình còn lại có PR-AUC trong khoảng 0,43–0,45". Theo lượt chạy lại là 0,43–0,46.
   - Các nhận xét về thứ hạng vẫn đúng ở cả hai lượt: LightGBM cao nhất; GRU không hơn MLP về PR-AUC và F1; GRU hơn MLP về ROC-AUC ở bộ 431 cột và bộ Kaggle.
   - Output trong `notebooks/13_matrix_dl.ipynb` là của lượt chạy lại. Ai mở notebook sẽ thấy số MLP, GRU khác slide.
9. **TAT-CTGAN nguyên trạng: 0,658 (full pipeline) và 0,679 (`03a`).** Slide ghi "cùng cấu hình nguyên trạng … chưa giải thích được". Theo file, hai lượt không giống hệt nhau:
   - Full pipeline tự train CTGAN ở bước 2; `03a` dùng CTGAN đã train ở notebook `02b`.
   - Trần epoch: 200 ở full pipeline (`default.yaml`), 90 ở `03a`.
   - Full pipeline dừng sớm ở epoch 11, AUC validation tốt nhất 0,640 ngay epoch 1 (`pipeline_run4_evaluate.log`). `03a` dừng ở epoch 21, tốt nhất 0,699 ở epoch 11.
   - Cả hai chạy trên `mps`, vốn không lặp lại từng bit (đã thấy ở pilot 13).

   Em chưa chứng minh được nguyên nhân nào trong số này. Boss nên biết các khác biệt trên nếu bị hỏi.

### 3.3 Diễn đạt mạnh hơn số liệu

10. **Frame 15: "Mọi cách đánh giá sạch đã thử không vượt ROC-AUC 0,912".** Đúng trong phần chấm theo chuỗi (0,899; 0,912; 0,890; 0,811). Nhưng frame 11 có LightGBM ROC-AUC 0,917 khi chấm từng giao dịch, cũng là cách đánh giá sạch. Nên thêm "khi chấm theo chuỗi".
11. **Frame 18, tiêu đề: "mức điểm của bài chỉ xuất hiện khi test chia sẻ thông tin với train".**
    - Chỉ T1 chạm mức của bài (0,989–0,999 so với 0,982). T2a cách 1 đạt 0,954, còn thấp hơn bài 0,028.
    - T2a dùng XGBoost trên cửa sổ trượt theo `uid`, không phải Transformer và không phải cách dựng chuỗi của bản tái lập (`diagnostics/t2a_sliding_split.py`). Slide không nói điều này.
    - Cách 4 ghi "(sạch)", nhưng 30,1% chuỗi test có `uid` xuất hiện trong train (`t2a_results.csv`). Sạch về thời gian, không sạch về thẻ.
    - Cách 2 (chia theo thời điểm giao dịch cuối, ROC-AUC 0,919) có trong file nhưng không lên slide.
12. **Frame 1, 14, 15: "sau các điều chỉnh đạt 0,846–0,899".** Khoảng này bỏ qua lượt `03f` (cắt chuỗi theo Algorithm 1, ROC-AUC 0,833), có trong `BAO-CAO.md` mục 4.5 và `ket-qua/stage2_alg1/results.json`. Đây là một điều chỉnh làm kết quả giảm.
13. **Frame 14: "Bỏ hẳn mẫu CTGAN cho kết quả tốt nhất (0,899), ngược kết luận của bài".** Chỉ 1 seed. Notebook `03g` tự ghi: trạng thái khởi tạo khác `03c` dù cùng seed, và khác biệt "có thể chỉ là nhiễu do khởi tạo".
14. **Frame 14: `03a` là "Code tác giả nguyên trạng".** Notebook `03a` đặt trần 90 epoch thay cho 200 và vá hai lỗi ngay trong notebook (`verbose`, `plt`). Logic mô hình không đổi.
15. **Frame 13, tiêu đề: "thấp nhất trong 9 mô hình".** Đúng theo ROC-AUC. Theo PR-AUC thì LR + SMOTE (0,126), Transformer (0,338) và CTGAN + MLP (0,341) thấp hơn TAT-CTGAN (0,346).
16. **Frame 13: "phải vá 6 lỗi".** Ba lỗi làm pipeline dừng giữa chừng (`verbose`, `n_jobs`, `deltas`, thấy trong log lượt 1–3). `--config` và `pyarrow` là lỗi chặn ở bước 1. Thêm `mps` là để chạy trên máy Mac, không phải lỗi của code trên máy có CUDA. "Chạy nguyên script của tác giả" cũng cần hiểu là qua 4 lượt, có dùng script thêm `run_pipeline_no_ablation.sh` và `resume_step3_4.sh`.
17. **Frame 11: "Random Forest bằng LightGBM (0,493)" về recall.** Bằng nhau sau khi làm tròn: 0,4926 và 0,4929.

### 3.4 Phần trong `submission/` không còn frame nào dùng

18. **`1-lightgbm/`** (giai đoạn chia 80/20): cả 7 notebook (`00_baseline`, `01_supervised`, `01b_supervised_round2`, `04_smote`, `05_feature_engineering`, `06_tuning`, `07_tuned_plus_features`), `07_report.md`, 5 file `ket-qua/results*.csv`. Slide chỉ còn dùng `code/features.py` và bộ tham số LightGBM đã tinh chỉnh.
19. **`2-kaggle-top1/`**: `notebooks/08_kaggle_pipeline.ipynb`, `10_ml_vs_dl_tabular.ipynb`, notebook gốc của Kaggle; `08_report.md`, `09_report.md`, `10_report.md`; kết quả pilot 08, 08b, 09, 10, 10b. Slide chỉ còn dùng `code/kaggle.py`, `kaggle_state.py`, `10a_build_causal.py`, log 10a và hai số cột 216, 263 trong log 08.
20. **`3-feature-bai-bao-theo-chuoi/`**: không còn frame nào dùng số kết quả của thư mục này. Toàn bộ `ket-qua/results_12*.csv`, `results_12b.csv`, bốn file log kết quả, `12b_report.md`, `notebooks/12b_dl_protocol.ipynb` và `code/12b_dl_protocol.py` không còn lên slide. Slide chỉ còn dùng số 28 feature của pilot 12 ở frame 7; frame 12 không còn mô tả cách dựng chuỗi của pilot 12. `12_report.md`, `notebooks/12_paper_protocol.ipynb` và `code/12_paper_protocol.py` vì vậy cũng gần như không còn được dùng.
21. **`4-tai-lap-tung-stage/`**: `notebooks/02a_ctgan_tacgia_thu.ipynb`, `03d_stage2_uid_w20.ipynb` (**chưa có output nào**), `03f_stage2_algorithm1.ipynb`, `04_ra_chuoi_va_don_vi_cham.ipynb`; `ket-qua/stage2_alg1/`; `diagnostics/t2a_subset.*`; `reports/04-ra-chuoi-va-don-vi-cham.md`, `bao-cao-tai-lap-tom-tat.html` và `.pdf`.
22. **`5-full-pipeline/`**: `ket-qua/per_seed_results.json` trùng từng byte với `per_seed_results_seed42.json`; `logs/pipeline.log` trùng với `pipeline_run1_dung_o_buoc3.log`; `ket-qua/training_history.png` không lên slide.
23. **`latex/` và `BAO-CAO.pdf`**: không liên quan slide. Em chưa kiểm `BAO-CAO.pdf` có khớp bản `BAO-CAO.md` mới nhất không.

### 3.5 Việc dọn dẹp nên làm trước khi nộp (em chưa sửa gì)

26. Link trong `3-feature-bai-bao-theo-chuoi/12_report.md` trỏ tới `results/…` và `12_paper_protocol.ipynb` cùng thư mục; trong `submission/` các file này nằm ở `ket-qua/` và `notebooks/`.
27. Dòng chú thích đầu file slide ghi số lấy từ `pilot/results/results_13_{cpu,dl}.csv`. Hai file đó trùng từng byte với bản trong `6-ma-tran-mo-hinh/ket-qua/`.
28. Còn file rác: `__pycache__/` ở `4-tai-lap-tung-stage/tat-ctgan-ban-lam-viec/{data,models,utils}/` và `5-full-pipeline/code-da-va/experiments/`; `.DS_Store` ở `4-tai-lap-tung-stage/tat-ctgan-ban-lam-viec/` và `5-full-pipeline/code-tac-gia-goc/`.
