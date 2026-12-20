# Báo cáo tổng hợp: thực nghiệm lại bài TAT-CTGAN trên IEEE-CIS

Bài: *Temporal Transformer with Conditional Tabular GAN for Credit Card Fraud Detection*, MDPI Mathematics 2026, 14,
1183. Code: phụ lục `mathematics-14-01183-s001.zip` (thư mục `tat-ctgan/`). Mục tiêu: chạy lại và đánh giá khả năng
làm khớp số liệu của bài; không làm ablation.

Quy ước: **[đo]** = đo trực tiếp trên dữ liệu hoặc mô hình; **[đọc]** = đọc từ bài hoặc code; **[số học]** = tính từ
số bài ghi; **[suy đoán]** = diễn giải, chưa kiểm chứng. Mọi kết quả mô hình là **1 seed (42)**; bài ghi trung bình
± độ lệch chuẩn qua 5 seed.

## 1. Kết luận

1. **Không tái lập được số của bài.** Bài ghi AUC-ROC 0,982 / AUC-PR 0,911 / F1 0,883 cho TAT-CTGAN. Code phụ lục
   nguyên trạng cho 0,679 / 0,347 / 0,425. Sau khi sửa đầu vào theo mô tả của bài, cấu hình tốt nhất của đúng phương
   pháp trong bài đạt 0,846–0,850 / 0,579–0,641 / 0,556–0,619.
2. **Trộn mẫu CTGAN làm kết quả tệ hơn không trộn** (0,85 so với 0,899 AUC-ROC), ngược với kết luận của bài.
3. **Phần dữ liệu thô khớp, phần chuỗi không khớp.** Số dòng, số cột, số gian lận và cách chia 70/10/20 khớp. Bài ghi
   89.432 chuỗi; code sinh 13.618 chuỗi, và không cách dựng nào trong 2.047 cấu hình đã thử cho ra bộ số của bài.
4. **Code phụ lục không phải code sinh ra các bảng trong bài** [đọc + đo]: không chạy được nếu không vá, thiếu
   baseline TCN, thiếu Algorithm 1, baseline chấm trên đơn vị khác với mô tả, mô hình có 3,32 triệu tham số trong khi
   bài ghi 5,1 triệu, và tập test quá nhỏ so với các con số ở §5.9 và Hình 3.
5. **Mức điểm của bài chỉ xuất hiện khi tập test chia sẻ thông tin với tập train** [đo, mục 12]. Đánh giá sạch không
   vượt 0,91 AUC-ROC với mọi cách dựng chuỗi và mọi mô hình đã thử. Hai cấu hình đánh giá sai có chủ đích đưa điểm lên
   0,95–0,99: chuỗi chồng lấn chia ngẫu nhiên (0,954) và mẫu CTGAN có mặt trong test (0,989–0,999). Không có bằng
   chứng trực tiếp rằng tác giả đã dùng cấu hình nào trong hai cấu hình này.

### Bảng kết quả cuối cùng

Mọi dòng là 1 seed (42), ngưỡng F1 chọn trên validation. **Chỉ nhóm A và B là kết quả tái lập.** Nhóm C là phép chẩn
đoán với quy trình đánh giá sai có chủ đích, dùng để tìm nguyên nhân chênh lệch; điểm ở nhóm C không đo khả năng phát
hiện gian lận và không được dùng làm kết quả.

| Nhóm | Lượt | Mô hình | Đánh giá | AUC-ROC | AUC-PR | F1 | FPR@90% |
|---|---|---|---|---:|---:|---:|---:|
| Bài báo | Bảng 1 | TAT-CTGAN | theo bài: chia theo thời gian | 0,982 | 0,911 | 0,883 | 0,038 |
| **A. Phương pháp của bài, đánh giá sạch** | `03a` | TAT-CTGAN, code tác giả nguyên trạng | test thật, chia theo thời gian | 0,679 | 0,347 | 0,425 | 0,909 |
| | `pipeline_run` | TAT-CTGAN, `evaluate.py` của tác giả | như trên | 0,658 | 0,346 | 0,448 | – |
| | `03c` | TAT-CTGAN, bỏ `card_key` + z-score | như trên | 0,846 | 0,579 | 0,556 | 0,469 |
| | `03h` | Như `03c`, CTGAN của thư viện | như trên | 0,850 | 0,641 | 0,619 | 0,508 |
| | `03f` | Như `03c`, cắt chuỗi theo Algorithm 1 (k = 20) | test cắt theo Algorithm 1 | 0,833 | 0,543 | 0,497 | 0,474 |
| **B. Đối chứng, đánh giá sạch** (không phải phương pháp của bài) | `03g` | Transformer, không trộn CTGAN | test thật, chia theo thời gian | 0,899 | 0,751 | 0,667 | 0,360 |
| | `03b` | XGBoost trên chuỗi, không CTGAN | như trên | 0,912 | 0,731 | 0,659 | 0,267 |
| | T2a cách 4 | XGBoost, cửa sổ trượt uid dài 20 | chia giao dịch theo thời gian trước, dựng chuỗi trong từng phần | 0,890 | 0,611 | 0,565 | 0,354 |
| | T2a cách 3 | Như trên | chia ngẫu nhiên theo uid, không chung thẻ | 0,811 | 0,592 | 0,544 | 0,714 |
| **C. Chẩn đoán, đánh giá SAI có chủ đích** | T2a cách 2 | XGBoost, cửa sổ trượt uid dài 20 | chia theo thời điểm giao dịch cuối của chuỗi (13,6% chuỗi test chung giao dịch với train) | 0,919 | 0,663 | 0,611 | 0,261 |
| | T2a cách 1 | Như trên | chia ngẫu nhiên theo chuỗi (36,9% chuỗi test chung giao dịch với train) | 0,954 | 0,867 | 0,826 | 0,144 |
| | T1, `03g` | Transformer không CTGAN (mô hình đã lưu) | mẫu CTGAN chèn vào val/test, tỷ lệ 40% | 0,989 | 0,950 | 0,875 | 0,033 |
| | T1, `03h` | TAT-CTGAN, CTGAN thư viện (mô hình đã lưu) | như trên | 0,996 | 0,979 | 0,918 | 0,010 |
| | T1, `03c` | TAT-CTGAN, `CTGANFraud` (mô hình đã lưu) | như trên | 0,999 | 0,997 | 0,969 | 0,000 |

Kết quả để báo cáo: đúng phương pháp của bài đạt **0,846–0,850** AUC-ROC; cấu hình sạch tốt nhất là XGBoost trên chuỗi,
**0,912**. Khoảng cách đến bài là 0,07–0,13.

## 2. Thiết lập

- Dữ liệu: `train_transaction.csv` và `train_identity.csv` của cuộc thi IEEE-CIS (Kaggle 2019).
- Máy: Apple M3, 16 GB RAM, thiết bị `mps`; Python 3.12, torch 2.16, `ctgan` 0.13.0. Bài dùng NVIDIA A100.
- Bản gốc `tat-ctgan/` giữ nguyên. Bản làm việc `replication/tat-ctgan/` chỉ sửa ba lỗi chặn (`CHANGES.md`): CLI
  thiếu `--config`, thiếu `pyarrow`, thêm thiết bị `mps`. Mọi vá khác làm trong notebook.
- Chia dữ liệu theo code tác giả: 413.378 / 59.053 / 118.109 giao dịch; chuỗi dựng riêng trong từng phần:
  7.647 / 2.336 / 3.635 chuỗi (train thành 7.850 chuỗi sau khi trộn mẫu CTGAN).
- Mọi giả định và điểm lệch ghi ở `ASSUMPTIONS.md`.

## 3. Danh sách thực nghiệm

| Notebook | Nội dung | Kết quả chính |
|---|---|---|
| `01_data_check` | Đối chiếu số liệu §5.1.1 | Bảng thô khớp; số liệu chuỗi không khớp |
| `01b_truy_nguon_89432` | Thử 2.047 cách dựng chuỗi để tìm nguồn "89.432 chuỗi" | Không cách nào khớp đủ sáu con số |
| `02a_ctgan_tacgia_thu` | Chạy thử `CTGANFraud` của tác giả, 10 epoch | Chạy được trên MPS; khoảng 1,7 giây/epoch |
| `02b_ctgan_can_bang` | `CTGANFraud` 300 epoch, đo chất lượng mẫu | Mẫu giả bị tách khỏi gian lận thật 100% |
| `02c_ctgan_thu_vien` | Thư viện `ctgan` 0.13.0, 300 epoch (162 phút) | Mẫu giả bị tách 98–100% |
| `03a_stage2_thu` | Stage 2, code tác giả nguyên trạng | AUC-ROC 0,679 |
| `03b_xgb_chan_doan` | XGBoost chẩn đoán: theo giao dịch và trên chuỗi | 0,880 (giao dịch); 0,912 (chuỗi) |
| `03c_stage2_chuan_hoa` | Bỏ `card_key` khỏi đầu vào + z-score | AUC-ROC 0,846 |
| `03d_stage2_uid_w20` | Chuỗi cửa sổ trượt trên uid | Chưa có kết quả đã lưu |
| `03f_stage2_algorithm1` | Cắt chuỗi theo Algorithm 1, k = 5, 10, 20 | AUC-ROC 0,767–0,833 |
| `03g_stage2_khong_ctgan` | Như `03c`, không trộn CTGAN | AUC-ROC 0,899 |
| `03h_stage2_ctgan_thu_vien` | Như `03c`, CTGAN của thư viện | AUC-ROC 0,850 |
| `04_ra_chuoi_va_don_vi_cham` | Rà nhãn chuỗi và đơn vị chấm (không huấn luyện) | Xem mục 8 |
| `pipeline_run` (script) | `evaluate.py` của tác giả, đủ baseline | Xong seed 42, dừng giữa seed 43 |
| `diagnostics/t1_*` (script) | T1: chèn mẫu CTGAN vào val/test, chấm lại mô hình đã lưu (không huấn luyện) | AUC-ROC 0,989–0,999; xem mục 12 |
| `diagnostics/t2a_*` (script) | T2a: cửa sổ trượt uid, XGBoost, bốn cách chia | 0,954 khi chia ngẫu nhiên theo chuỗi; 0,811–0,890 khi chia sạch; xem mục 12 |

## 4. Dữ liệu (§5.1.1)

| Con số | Bài ghi | Đo được |
|---|---:|---:|
| Bảng transaction | 590.540 × 394 | 590.540 × 394 |
| Bảng identity | 144.233 × 41 | 144.233 × 41 |
| Giao dịch gian lận | 20.663 (≈ 3,5%) | 20.663 (3,499%) |
| Độ dài chuỗi trung bình / độ lệch chuẩn | 12,4 / 8,7 | 39,65 / 297,6 |
| Độ dài lớn nhất | 156 | 14.112 |
| Số chuỗi sau khi bỏ thẻ dưới 3 giao dịch | 89.432 | 8.879 (cả tập); 13.618 (theo code, ba phần) |
| Chuỗi có gian lận | 8.941 (10%) | 1.576 (17,8%); 2.149 (15,8%) theo code |

- [số học] 89.432 chuỗi với trung bình 12,4 cần ít nhất 1.104.485 giao dịch; dữ liệu chỉ có 590.540 (kể cả thêm
  test Kaggle cũng chỉ 1.097.231). Nhóm không chồng lấn không thể cho ra bộ số này.
- [đo] Cách gần nhất mà không ép là cửa sổ trượt dài 20 trên khoá uid: 86.348 chuỗi, 10,4% gian lận, nhưng độ dài
  lớn nhất là 20 chứ không phải 156, và trái với mô tả "card1–card6" của bài.
- [đo] Khoá card1–card6 không phải định danh thẻ: 523 khoá có hơn 156 giao dịch và gom 72,8% dữ liệu.

Chi tiết: `reports/01-du-lieu.md`, `reports/01b-truy-nguon-89432.md`.

## 5. Stage 1: CTGAN

| Chỉ số (so với Bảng 3) | Bài ghi | `CTGANFraud` của phụ lục | Thư viện `ctgan` |
|---|---:|---:|---:|
| Độ chính xác phân biệt giả/thật, gradient boosting | 0,547 | 1,000 | 1,000 |
| Độ chính xác phân biệt giả/thật, hồi quy logistic | 0,547 | 1,000 | 0,977 |
| Độ phủ tổ hợp phân loại | 0,892 | 0,000 | 0,090 |
| Dòng giả có giá trị âm ở cột không âm | – | 100% | 100% |
| Số cột tự nó tách được giả/thật trên 90% | – | 53 | 1 |

- [đọc] `CTGANFraud` lệch khỏi CTGAN chuẩn: cột phân loại không one-hot, đầu ra không tanh/softmax, vector điều kiện
  không gắn với dòng thật, 1 khối residual (bài ghi 2). `requirements.txt` có `ctgan` nhưng không file nào import.
- [đo] Bản thư viện tốt hơn bản phụ lục nhưng vẫn rất xa Bảng 3. Bài không ghi bộ phân loại dùng để tính 0,547.
- MMD của Bảng 3 không tính được vì bài không cho kernel.

## 6. Stage 2: Time-Aware Transformer

Chấm trên cùng 3.635 chuỗi test (534 có gian lận), ngưỡng F1 chọn trên validation, seed 42.

| Lượt | Cấu hình | AUC-ROC | AUC-PR | Precision | Recall | F1 | FPR@90% | Epoch chạy / tốt nhất |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Bài báo | TAT-CTGAN, Bảng 1 | 0,982 | 0,911 | 0,891 | 0,876 | 0,883 | 0,038 | 50–80 |
| `03a` | Code tác giả nguyên trạng | 0,679 | 0,347 | 0,465 | 0,391 | 0,425 | 0,909 | 21 / 11 |
| `03c` | Bỏ `card_key` + z-score, `CTGANFraud` | 0,846 | 0,579 | 0,512 | 0,609 | 0,556 | 0,469 | 11 / 1 |
| `03h` | Như `03c`, CTGAN thư viện | 0,850 | 0,641 | 0,638 | 0,601 | 0,619 | 0,508 | 12 / 2 |
| `03f` | Như `03c`, Algorithm 1 với k = 20 | 0,833 | 0,543 | 0,406 | 0,642 | 0,497 | 0,474 | 14 / 4 |
| `03g` | Như `03c`, không CTGAN | 0,899 | 0,751 | 0,644 | 0,691 | 0,667 | 0,360 | 16 / 6 |
| `03b` phần B | XGBoost trên chuỗi, không CTGAN | 0,912 | 0,731 | 0,613 | 0,713 | 0,659 | 0,267 | – |

- Dòng `03f` chấm trên test cắt theo Algorithm 1 (cách cắt có dùng nhãn); chấm trên test của code tác giả thì k = 20
  cho 0,810. Với k = 5 và 10: 0,767 và 0,810.
- **Bước sửa có tác dụng lớn nhất là sửa đầu vào** (0,679 → 0,846). Hai thay đổi (bỏ `card_key`, z-score) làm cùng
  lúc nên chưa tách được đóng góp riêng.
- **Đổi nguồn CTGAN gần như không đổi AUC-ROC** (0,846 → 0,850); chênh 0,004 nằm trong mức nhiễu của 1 seed. AUC-PR và
  F1 của bản thư viện cao hơn khoảng 0,06.
- **Mọi lượt có CTGAN đều học thuộc rất nhanh:** mô hình tốt nhất ở epoch 1–4, loss train về 0,01 trong khi AUC
  validation giảm. Bài ghi hội tụ trong 50–80 epoch.
- **Bỏ CTGAN thì kết quả cao hơn 0,05 AUC-ROC.** [suy đoán] Dòng giả luôn mang nhãn gian lận và rất dễ nhận ra, nên mô
  hình học dấu hiệu "dòng giả" thay vì dấu hiệu gian lận.
- **XGBoost trên cùng chuỗi ngang hoặc hơn Transformer**, nên trần của dữ liệu theo cách dựng này ở khoảng 0,90–0,91.

## 7. Các baseline của `evaluate.py` (seed 42)

Lượt chạy bằng script trong `pipeline_run/`, code tác giả gần như nguyên trạng (`card_key` vẫn trong đầu vào, không
chuẩn hoá), chỉ vá ba lỗi chặn: tham số `verbose`, tham số `n_jobs`, thiếu `deltas` ở baseline Transformer.

| Mô hình | Đơn vị chấm | AUC-ROC đo | AUC-ROC bài | AUC-PR đo | AUC-PR bài | F1 đo | F1 bài |
|---|---|---:|---:|---:|---:|---:|---:|
| LR + SMOTE | giao dịch | 0,785 | 0,857 | 0,126 | 0,612 | 0,227 | 0,660 |
| RF + SMOTE | giao dịch | 0,873 | 0,891 | 0,462 | 0,697 | 0,462 | 0,740 |
| XGB + SMOTE | giao dịch | 0,880 | 0,912 | 0,482 | 0,741 | 0,481 | 0,775 |
| MLP + SMOTE | giao dịch | 0,828 | 0,874 | 0,349 | 0,671 | 0,393 | 0,714 |
| CTGAN + MLP | giao dịch | 0,839 | 0,903 | 0,341 | 0,728 | 0,348 | 0,763 |
| LSTM | chuỗi | 0,870 | 0,931 | 0,604 | 0,789 | 0,600 | 0,812 |
| GRU | chuỗi | 0,875 | 0,928 | 0,619 | 0,783 | 0,579 | 0,807 |
| TCN | – | không có trong code | 0,924 | – | 0,774 | – | 0,799 |
| Transformer | chuỗi | 0,752 | 0,956 | 0,338 | 0,834 | 0,419 | 0,853 |
| TAT-CTGAN | chuỗi | 0,658 | 0,982 | 0,346 | 0,911 | 0,448 | 0,883 |

- Thứ hạng ngược với bài: TAT-CTGAN thấp nhất, GRU và LSTM cao nhất trong nhóm chuỗi.
- Nhóm "giao dịch" chấm trên 118.109 giao dịch (3,44% gian lận), nhóm "chuỗi" trên 3.635 chuỗi (14,7%); hai nhóm
  không so trực tiếp được với nhau.
- Lượt này mới xong seed 42 và đã dừng giữa seed 43; chưa rõ nguyên nhân.

## 8. Chênh lệch giữa bài và code

| Điểm | Bài ghi | Code phụ lục |
|---|---|---|
| Đầu vào mô hình | Loại identifier khỏi đầu vào | `card_key` nằm trong đặc trưng (đã label-encode) |
| Chuẩn hoá | Không nhắc | Không có; đặc trưng đưa thẳng vào lớp tuyến tính |
| Cách cắt chuỗi | Algorithm 1: k giao dịch trước gian lận; cửa sổ ngẫu nhiên cho thẻ sạch | Một chuỗi mỗi thẻ trong từng phần, giữ 50 giao dịch cuối |
| Nhãn chuỗi | Chuỗi có chứa gian lận | Tính trên toàn bộ lịch sử trước khi cắt; 58 chuỗi test mang nhãn 1 mà đầu vào không còn gian lận |
| Tỷ lệ gian lận 40% | Trong tập train đã cân bằng | 40% theo giao dịch; theo chuỗi chỉ 16,6% → 18,7% |
| Baseline điểm | Đặc trưng tổng hợp từ chuỗi, grid search | Từng giao dịch, siêu tham số cố định |
| Baseline TCN | Có trong Bảng 1 | Không có file nào cài |
| Số tham số | 5,1 triệu | 3.322.305 |
| Cỡ tập test | ≈ 17.886 chuỗi, ≈ 1.789 gian lận [số học] | 3.635 chuỗi, 534 gian lận |
| §5.9: 100 dương tính giả và 100 âm tính giả | Lấy mẫu được | Chỉ có khoảng 57 và 66 với precision/recall của Bảng 1 |
| Hình 3: nhóm độ dài "50+" | Có số | 0 chuỗi (code cắt còn 50 trước khi chia nhóm) |
| CTGAN | "We employ CTGAN [18]" | `CTGANFraud` tự viết, lệch khỏi CTGAN chuẩn |

Đo thêm về nhãn chuỗi của code [đo, notebook `04`]:

- Mô hình chỉ thấy 41,9% giao dịch test và 44,0% gian lận test (50 giao dịch cuối của mỗi thẻ).
- Chỉ dùng số giao dịch của thẻ làm điểm, không cần mô hình, đã đạt AUC-ROC 0,803. Tỷ lệ gian lận là 4,9% ở thẻ 3–5
  giao dịch và 65% ở thẻ trên 50 giao dịch.
- Chấm lại cùng dự đoán theo bốn định nghĩa nhãn khác đều cho AUC-ROC thấp hơn cách của code (0,76–0,89 với `03g`).

Chi tiết: `reports/04-ra-chuoi-va-don-vi-cham.md`.

## 9. Các điểm lệch khỏi code tác giả trong thực nghiệm này

| Lệch | Áp dụng ở | Lý do |
|---|---|---|
| Vá `verbose` của `ReduceLROnPlateau`, gán `plt` | Mọi notebook `03*` | Lỗi chặn chạy, không đổi logic |
| Trần 90 epoch (config tác giả: 200) | Mọi notebook `03*` | Không ảnh hưởng: mọi lượt đều dừng sớm |
| Bỏ `card_key` khỏi đầu vào, thêm z-score | `03c` trở đi | Theo §5.1.1; z-score bài không nhắc |
| Cắt chuỗi theo Algorithm 1 | `03f` | Bài mô tả nhưng code không cài; k do mình chọn |
| Không trộn CTGAN | `03g` | Chẩn đoán, không phải cấu hình của bài |
| CTGAN của thư viện | `02c`, `03h` | Bài viết dùng CTGAN [18]; `pac`, chiều nhiễu lấy mặc định |
| `num_workers=0` | `03f`, `03h` | Thiếu RAM; không đổi dữ liệu hay mô hình |

## 10. Giới hạn và việc chưa làm

- **Mới 1 seed.** Chênh lệch cỡ 0,01 giữa các lượt chưa kết luận được. Khoảng cách đến bài (0,08–0,13 AUC-ROC cho các
  lượt đã sửa đầu vào) lớn hơn nhiều so với độ lệch chuẩn bài ghi (0,003–0,009), nhưng độ dao động giữa các seed trên
  thiết lập này chưa được đo.
- **Chưa chạy:** 5 seed cho `03c`, `03g`, `03h`; baseline điểm với đặc trưng tổng hợp từ chuỗi và grid search;
  `03d`; phần còn lại của `evaluate.py` (seed 43–46); các script ablation, tỷ lệ mẫu giả và độ dài chuỗi của tác giả.
- **Không tính được:** MMD của Bảng 3 (thiếu kernel), k của Algorithm 1 (bài không ghi).
- **Suy đoán chưa kiểm chứng:** bộ số §5.1.1 và các bảng kết quả không được đo trên dữ liệu và code đi kèm bài; quy
  trình đánh giá thật của tác giả (mục 12 chỉ cho thấy cơ chế nào đủ sức sinh ra mức điểm của bài, không cho biết tác
  giả đã làm gì).
- **Chưa chạy sau mục 12:** T2b (Transformer trên cửa sổ trượt, chia ngẫu nhiên so với chia sạch); Algorithm 1 theo
  cách đọc "mỗi giao dịch gian lận một chuỗi".

## 11. Tệp liên quan

- Notebook: `notebooks/01*`, `02*`, `03*`, `04*` (đều đã chạy, có output, trừ `03d`).
- Báo cáo chi tiết: `reports/01-du-lieu.md`, `reports/01b-truy-nguon-89432.md`, `reports/04-ra-chuoi-va-don-vi-cham.md`.
- Giả định: `ASSUMPTIONS.md`. Thay đổi code: `CHANGES.md`.
- Chẩn đoán T1, T2a: `diagnostics/t1_inject_test.py`, `t1_check.py`, `t2a_sliding_split.py`, `t2a_subset.py`, kèm
  `*.log` và `t1_results.csv`, `t2a_results.csv`.
- Kết quả: `artifacts/stage2_*/results.json`, `artifacts/ctgan_lib_e300/quality.csv`,
  `pipeline_run/results/per_seed_results.json`.

## 12. Phân tích nguyên nhân chênh lệch: hai phép chẩn đoán T1 và T2a

**Ghi chú bắt buộc khi đọc mục này.** T1 và T2a không phải cách đánh giá đúng và không phải cấu hình của bài. Chúng
cố tình để tập test chia sẻ thông tin với tập train, nhằm trả lời một câu hỏi duy nhất: quy trình nào trên dữ liệu
này sinh ra được mức điểm 0,98 của bài. Điểm ở mục này không nói gì về khả năng phát hiện gian lận. Kết quả tái lập
là các lượt đánh giá sạch ở mục 6 và 7.

### 12.1 T1: mẫu CTGAN có mặt trong validation và test

Lý do thử [đọc]: Algorithm 1 nhận cả tập D, trộn mẫu giả thành D_balanced rồi dựng chuỗi, không có bước chia. §4.3.2
thì viết mẫu giả chỉ trộn vào "real training transactions". T1 thử nhánh thứ nhất.

Cách làm: không huấn luyện lại. Sinh mẫu giả bằng `CTGANFraud` 300 epoch của tác giả, gắn vào val và test bằng đúng hàm
`CTGANFraud.sample` và công thức số lượng mà code dùng cho train (mỗi dòng giả mượn thẻ và thời điểm ±1 ngày của một
gian lận thật trong cùng phần). Chấm bằng ba mô hình đã lưu; ngưỡng F1 chọn trên val đã chèn. Dòng tỷ lệ 0% cho lại
đúng số của các notebook `03c`, `03h`, `03g`.

| Mô hình đã lưu | Tỷ lệ gian lận đích ở val/test | Dòng giả trong test | AUC-ROC | AUC-PR | F1 | FPR@90% |
|---|---:|---:|---:|---:|---:|---:|
| `03c` (train có `CTGANFraud`) | 0% (test thật) | 0 | 0,846 | 0,579 | 0,556 | 0,469 |
| | 10% | 8.607 | 0,959 | 0,891 | 0,799 | 0,119 |
| | 20% | 24.447 | 0,995 | 0,983 | 0,930 | 0,007 |
| | 40% | 71.966 | 0,999 | 0,997 | 0,969 | 0,000 |
| `03h` (train có CTGAN thư viện) | 0% | 0 | 0,850 | 0,641 | 0,619 | 0,508 |
| | 10% | 8.607 | 0,924 | 0,803 | 0,705 | 0,218 |
| | 20% | 24.447 | 0,972 | 0,903 | 0,794 | 0,072 |
| | 40% | 71.966 | 0,996 | 0,979 | 0,918 | 0,010 |
| `03g` (train không CTGAN) | 0% | 0 | 0,899 | 0,751 | 0,667 | 0,360 |
| | 10% | 8.607 | 0,945 | 0,830 | 0,742 | 0,161 |
| | 20% | 24.447 | 0,971 | 0,890 | 0,795 | 0,075 |
| | 40% | 71.966 | 0,989 | 0,950 | 0,875 | 0,033 |

Vì sao điểm cao đến vậy [đo, `t1_check.py`, không dùng mô hình, tỷ lệ 40%]:

- 100% dòng giả có giá trị âm ở ít nhất một trong 409 cột mà dữ liệu thật không bao giờ âm; dòng thật: 0%.
- 91,2% chuỗi dương có ít nhất một dòng giả trong 50 giao dịch cuối; chuỗi âm: 0%. Trung vị 74% đầu vào của chuỗi
  dương là dòng giả.
- Luật "chuỗi có dòng mang giá trị âm" cho AUC-ROC 0,956; luật "độ dài đầu vào" cho 0,945 (62% chuỗi dương đủ 50
  giao dịch, chuỗi âm 4%).

Nhận xét:

- [đo] Có dòng giả trong test thì bài toán thành "nhận ra dòng giả", và cả mô hình chưa từng thấy dòng giả (`03g`)
  cũng vượt 0,98.
- [đo + đọc] Điểm tăng theo lượng mẫu giả, cùng chiều với Hình 2 của bài (0,951 ở 10% lên 0,982 ở 40%).
- [suy đoán] T1 cho thấy chiều và độ lớn của hiệu ứng, không tái lập con số 0,982: mẫu giả của `CTGANFraud` dễ tách
  hơn nhiều so với con số 0,547 bài tự báo. Việc `03g` ở 40% cho F1 0,875 và FPR@90% 0,033, sát 0,883 và 0,038 của
  bài, nhiều khả năng là trùng hợp.
- Cơ chế này không giải thích được 89.432 chuỗi (số chuỗi test chỉ tăng từ 3.635 lên 3.747) và trái với §4.3.2.
- Dòng `03h` là chấm chéo: mô hình huấn luyện với mẫu giả của thư viện, chấm trên mẫu giả của `CTGANFraud`.

### 12.2 T2a: chuỗi chồng lấn và cách chia train/test

Lý do thử: 89.432 chuỗi với độ dài trung bình 12,4 chỉ đạt được khi chuỗi chồng lấn [số học, mục 4]; cửa sổ trượt dài
20, bước 1, trên uid = card1 + addr1 + (ngày − D1) là cách dựng gần bộ số của bài nhất [đo, `01b`]; §5.2 của bài có
cụm "cross-validation splits" dù §5.1.1 nói chia theo thời gian [đọc].

Cách làm: dựng 86.348 chuỗi (8.950 có gian lận, 10,4%), khớp `01b`. Mỗi chuỗi thành một vector: đặc trưng của giao
dịch cuối, trung bình cả chuỗi, độ dài và khoảng thời gian. XGBoost với siêu tham số của `default.yaml`,
`scale_pos_weight` thay SMOTE, không có mẫu CTGAN. Cách 1–3 chia 70/10/20 trên chuỗi; cách 4 chia giao dịch trước.

| Cách chia | Chuỗi test | Dương ở test | Chuỗi test chung giao dịch với train | AUC-ROC | AUC-PR | F1 | FPR@90% |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Ngẫu nhiên theo chuỗi | 17.270 | 10,7% | 36,9% | 0,954 | 0,867 | 0,826 | 0,144 |
| 2. Theo thời điểm giao dịch cuối của chuỗi | 17.270 | 5,6% | 13,6% | 0,919 | 0,663 | 0,611 | 0,261 |
| 3. Ngẫu nhiên theo uid (không chung thẻ) | 17.158 | 10,7% | 0% | 0,811 | 0,592 | 0,544 | 0,714 |
| 4. Chia giao dịch 70/10/20 trước, dựng cửa sổ trong từng phần | 14.474 | 8,3% | 0% | 0,890 | 0,611 | 0,565 | 0,354 |

Tách cách 1 theo việc chuỗi test có chung giao dịch với train hay không [đo, `t2a_subset.py`]:

| Nhóm chuỗi test (cách 1) | n | Dương | AUC-ROC | AUC-PR |
|---|---:|---:|---:|---:|
| Chung giao dịch với ít nhất một chuỗi train | 6.372 | 18,0% | 0,996 | 0,983 |
| Không chung | 10.898 | 6,4% | 0,882 | 0,607 |

Trong nhóm chung, trung vị 100% giao dịch của chuỗi test đã nằm trong một chuỗi train.

Nhận xét:

- [đo] Cùng dữ liệu, cùng mô hình: 0,954 khi chuỗi chồng lấn nằm ở cả hai phía, 0,811 khi mỗi thẻ chỉ nằm một phía.
  Phần điểm cao đến từ đúng các chuỗi đã thấy ở train.
- [đo] Cách 1 cho cỡ test (17.270) và tỷ lệ dương (10,7%) sát con số suy ra từ bài (≈ 17.886; 10%). Cách chia theo
  thời gian cho tỷ lệ dương 5,6–8,3%.
- [đo] Cách 4 là cách sạch theo đúng mô tả "chia theo thời gian", cho 0,890, ngang các lượt ở mục 6.
- Giới hạn: đây là XGBoost, chưa phải Transformer; cách dựng theo uid và cửa sổ 20 là do dò, trái với mô tả
  "card1–card6" và độ dài lớn nhất 156 của bài.

### 12.3 Kết luận của mục

- [đo] Đánh giá sạch trên dữ liệu này không vượt 0,91 AUC-ROC (mọi lượt ở nhóm A và B của bảng cuối). Mức 0,95–0,99 chỉ xuất hiện khi test chia sẻ thông
  tin với train.
- [suy đoán] Trong hai cơ chế, chuỗi chồng lấn chia ngẫu nhiên khớp với bài ở nhiều điểm hơn (số chuỗi, tỷ lệ chuỗi
  gian lận, cỡ test, mức điểm). Mẫu giả trong test khớp xu hướng Hình 2.
- Không cơ chế nào giải thích được Bảng 3 (0,547 so với gần 1,000 đo được), nội dung §5.9, và bộ số độ dài chuỗi
  12,4 / 8,7 / 156.
- Không xác định được quy trình thật của tác giả, vì code phụ lục không sinh ra các bảng trong bài.
