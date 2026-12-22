# Rà chênh lệch giữa bài và code: cách dựng chuỗi và đơn vị chấm điểm

Nguồn số đo: [`notebooks/04_ra_chuoi_va_don_vi_cham.ipynb`](../notebooks/04_ra_chuoi_va_don_vi_cham.ipynb) (đã chạy, có
output, không huấn luyện gì; dùng xác suất dự đoán đã lưu của `03g` và `03h`). Văn bản bài đọc lại từ
`mathematics-14-01183.pdf` (§4.2.3, §4.3.2, §4.4, §5.1–§5.9). Code đọc từ `tat-ctgan/` (bản phụ lục).

Quy ước: **[đo]** = đếm trên dữ liệu hoặc trên dự đoán đã lưu; **[đọc]** = đọc trực tiếp từ bài hoặc code;
**[số học]** = tính từ số bài ghi; **[suy đoán]** = diễn giải của tôi. Mọi kết quả mô hình là 1 seed (42).

## Kết luận ngắn

1. **[đọc] Bài và code không chấm cùng một bài toán.** Bài mô tả mọi phương pháp trong Bảng 1 trên chuỗi (các mô hình
   điểm dùng đặc trưng tổng hợp từ chuỗi). Code chấm LR/RF/XGB/MLP trên **118.109 giao dịch** (3,44% gian lận) và các
   mô hình chuỗi trên **3.635 chuỗi** (14,7% gian lận). Hai nhóm trong cùng một bảng không so được với nhau.
2. **[đo + số học] Tập test của code quá nhỏ để sinh ra con số của bài.** §5.9 lấy mẫu 100 dương tính giả và 100 âm
   tính giả; với 534 chuỗi gian lận của test và precision/recall của Bảng 1, chỉ có khoảng 57 FP và 66 FN. Hình 3 có
   nhóm "50+", code cho 0 chuỗi ở nhóm đó.
3. **[đo] Nhãn chuỗi của code phần lớn phản ánh "thẻ có nhiều giao dịch".** Chỉ dùng số giao dịch của thẻ làm điểm,
   không cần mô hình, đã đạt AUC-ROC 0,803. Mô hình nhìn thấy 41,9% giao dịch test và 44,0% gian lận test.
4. **[đo] Không cách đổi nhãn/đơn vị nào (trên cùng dự đoán) kéo chỉ số lên gần bài.** Mọi cách thử đều cho AUC-ROC
   thấp hơn cách của code (0,899 → 0,76–0,89 với `03g`).
5. **[đọc] Code phụ lục không chạy ra được Bảng 1:** không có TCN, `evaluate.py` hỏng ở baseline Transformer, không có
   grid search, không có đặc trưng tổng hợp cho baseline. Mô hình có 3,32 triệu tham số, bài ghi 5,1 triệu **[đo]**.

[suy đoán] Khoảng cách 0,08–0,13 AUC-ROC không đến từ một lỗi dựng chuỗi hay một lựa chọn đơn vị chấm mà ta có thể sửa
để khớp. Các con số của bài nhất quán với một tập test khoảng 17.900 chuỗi, lớn gấp 5 tập mà code sinh ra, và không có
cách dựng nào đã thử tạo ra được tập đó (xem `01b-truy-nguon-89432.md`).

## 1. Đối chiếu bài với code

| # | Điểm | Bài ghi | Code phụ lục | Ảnh hưởng |
|---|---|---|---|---|
| 1 | Đơn vị của baseline điểm (LR, RF, XGB, MLP, CTGAN+MLP) | §5.1.2: đặc trưng tổng hợp từ chuỗi (mean/std/min/max số tiền, khoảng thời gian TB, tần suất, đặc trưng giao dịch gần nhất) | `evaluate.py::_aggregate_features` trả nguyên từng dòng; huấn luyện và chấm trên từng giao dịch, nhãn `isFraud` của giao dịch | Hai nhóm mô hình chấm trên hai tập test khác nhau (mục 2) |
| 2 | Cỡ tập test chuỗi | 89.432 chuỗi × 20% ≈ 17.886; 10% gian lận ≈ 1.789 **[số học]** | 3.635 chuỗi, 534 gian lận (14,7%) **[đo]** | Không tái tạo được cỡ tập |
| 3 | Cách cắt chuỗi | §4.4 và Algorithm 1: thẻ có gian lận lấy k giao dịch trước gian lận; thẻ sạch lấy cửa sổ ngẫu nhiên; k không ghi | `build_sequence_dataset`: mỗi thẻ một chuỗi, giữ 50 giao dịch cuối; không cài Algorithm 1 | Đã thử ở `03f`, không cải thiện |
| 4 | Nhãn chuỗi | "contains fraudulent activity", "1 if contains fraud" | Có gian lận ở bất kỳ đâu trong lịch sử thẻ, tính **trước** khi cắt còn 50 | 58 chuỗi test mang nhãn 1 mà đầu vào không còn gian lận nào **[đo]** |
| 5 | Chia train/val/test | §5.1.1: 70/10/20 theo thứ tự thời gian của giao dịch; không nói dựng chuỗi trước hay sau khi chia | Chia giao dịch trước, rồi dựng chuỗi riêng trong từng phần | Một thẻ có thể thành ba chuỗi ở ba phần; chuỗi test không có lịch sử từ train |
| 6 | Độ dài chuỗi ở test | §5.5: 3 đến 156; Hình 3 có nhóm "50+" | Cắt còn 50; `sequence_length_experiment.py` chia nhóm theo độ dài sau cắt nên "50+" rỗng **[đo]** | Hình 3 không sinh từ code này |
| 7 | Baseline có trong Bảng 1 | Có TCN (0,924) | Không file nào cài TCN (chỉ có mục `tcn` trong config và một dòng docstring) | Thiếu một dòng của Bảng 1 |
| 8 | Baseline Transformer | 0,956 | `_train_seq_model` gọi `model(feat)`, trong khi `TimeAwareTransformer.forward` bắt buộc có `deltas` → `TypeError` | `evaluate.py` nguyên trạng dừng ở đây, không ra được Bảng 1 |
| 9 | Tinh chỉnh baseline | §5.1.2: grid search trên validation; chọn giữa SMOTE và class weight | Siêu tham số cố định, chỉ SMOTE; LSTM/GRU không có class weight | – |
| 10 | Số tham số | Bảng 4: TAT-CTGAN 5,1 triệu; Transformer 4,7 triệu | 3.322.305 (426 đặc trưng); phần `temporal_bias` chỉ 832 tham số **[đo]** | Chênh 0,4 triệu giữa hai mô hình trong bài không thể đến từ phần time-aware của code |
| 11 | Thời gian và số epoch | §5.1.4: hội tụ trong 50–80 epoch; Bảng 4: 3,9 giờ huấn luyện Transformer trên A100 | 7.850 chuỗi train, khoảng 1 phút/epoch trên M3, dừng sớm ở epoch 11–21 **[đo, các notebook `03*`]** | [suy đoán] Hợp với một tập huấn luyện lớn hơn nhiều |
| 12 | Tiền xử lý | Điền thiếu bằng mean/mode; không nói tính trên phần nào | `_impute_and_encode` tính mean/mode và `LabelEncoder` trên toàn bộ dữ liệu trước khi chia | Rò rỉ nhỏ từ test vào train; không giải thích được khoảng cách |
| 13 | Câu chữ về đơn vị | §5.1.3: "labels all transactions as legitimate would achieve over 96% accuracy"; "rank fraudulent transactions" | – | 96% đúng ở mức giao dịch (96,5%); ở mức chuỗi với 10% gian lận phải là 90% **[số học]** |
| 14 | Chọn ngưỡng, số seed | Ngưỡng F1 chọn trên validation; 5 seed | Giống bài | Khớp |

Các điểm đã ghi ở phần trước, không lặp lại ở đây: `card_key` nằm trong đầu vào và không có chuẩn hoá (`03c`),
`CTGANFraud` lệch khỏi CTGAN chuẩn (`02c`), số chuỗi 89.432 không tái tạo được (`01`, `01b`).

## 2. Hai đơn vị chấm trong cùng Bảng 1 của code [đo]

| Nhóm mô hình trong `evaluate.py` | Đơn vị | n test | Dương | Tỷ lệ dương |
|---|---|---:|---:|---:|
| LR, RF, XGB, MLP (+SMOTE), CTGAN+MLP | giao dịch | 118.109 | 4.064 | 3,44% |
| LSTM, GRU, Transformer, TAT-CTGAN | chuỗi (thẻ ≥ 3 giao dịch) | 3.635 | 534 | 14,69% |
| Bài (suy ra từ §5.1.1) | chuỗi | ≈ 17.886 | ≈ 1.789 | 10% |

Lượt chạy `evaluate.py` của phiên khác (seed 42, đã vá lỗi ở dòng 8 bảng trên; đọc từ
`pipeline_run/pipeline_run4_evaluate.log`, AUC-ROC): LR 0,785; RF 0,873; XGB 0,880; MLP 0,828; CTGAN+MLP 0,839; LSTM
0,870; GRU 0,875; Transformer 0,752; TAT-CTGAN 0,658. Thứ hạng ngược với Bảng 1 của bài (TAT-CTGAN thấp nhất).

## 3. Tập test của code so với các con số của bài

**§5.9, "100 lỗi mỗi loại"** [đo + số học]. Với precision 0,891 và recall 0,876:

| Tập test | Chuỗi gian lận | FN suy ra | FP suy ra |
|---|---:|---:|---:|
| Code tác giả | 534 | 66 | 57 |
| Số của bài (17.886 chuỗi, 10%) | 1.789 | 222 | 192 |

Trên tập test của code không đủ 100 lỗi mỗi loại để lấy mẫu; trên tập suy ra từ số của bài thì đủ.

**Hình 3, nhóm độ dài** [đo]:

| Nhóm | Chuỗi (độ dài sau cắt, như code) | Gian lận | Chuỗi (độ dài gốc) | Gian lận |
|---|---:|---:|---:|---:|
| 3–5 | 1.501 | 73 | 1.501 | 73 |
| 6–10 | 880 | 67 | 880 | 67 |
| 11–20 | 521 | 62 | 521 | 62 |
| 21–30 | 211 | 48 | 211 | 48 |
| 31–50 | 522 | 284 | 176 | 58 |
| 50+ | 0 | 0 | 346 | 226 |

Tỷ lệ gian lận tăng mạnh theo độ dài: 4,9% ở nhóm 3–5, 65% ở các thẻ dài hơn 50 giao dịch.

## 4. Nhãn chuỗi và phần đầu vào mô hình nhìn thấy [đo]

- Giao dịch test nằm trong chuỗi: 113.075 / 118.109 (95,7%). Mô hình chỉ nhìn thấy 50 giao dịch cuối của mỗi thẻ:
  49.532 giao dịch (41,9%).
- Gian lận test: 4.064; nằm trong 50 giao dịch cuối của các chuỗi: 1.788 (44,0%).

| Nhóm chuỗi test | Số chuỗi | Độ dài gốc trung vị | Xác suất trung vị, `03g` | Xác suất trung vị, `03h` |
|---|---:|---:|---:|---:|
| Hợp lệ | 3.101 | 6 | 0,059 | 0,000 |
| Nhãn 1, không còn gian lận trong 50 giao dịch cuối | 58 | 268 | 0,994 | 0,994 |
| Nhãn 1, gian lận trong 50 giao dịch cuối, không phải giao dịch cuối | 370 | 36 | 0,988 | 0,707 |
| Nhãn 1, giao dịch cuối là gian lận | 106 | 8 | 0,917 | 0,000 |

Cả hai mô hình cho xác suất 0,994 với các chuỗi mà đầu vào không có giao dịch gian lận nào. [suy đoán] Mô hình nhận ra
"thẻ lớn" (chuỗi đủ 50 giao dịch) chứ không nhận ra giao dịch gian lận. Phép chấm dưới đây ủng hộ điều này:

| Điểm dùng để xếp hạng (3.635 chuỗi, nhãn của code) | AUC-ROC | AUC-PR |
|---|---:|---:|
| Số giao dịch của thẻ (độ dài gốc), không mô hình | 0,803 | 0,574 |
| Độ dài sau cắt (≤ 50), không mô hình | 0,798 | 0,482 |
| `03g`: Transformer không CTGAN | 0,899 | 0,751 |
| `03h`: Transformer + CTGAN thư viện | 0,850 | 0,641 |

`03h` (có CTGAN) cho xác suất trung vị 0,000 với 106 chuỗi mà giao dịch cuối là gian lận (phần lớn là thẻ ngắn), tức
bỏ sót gần hết nhóm này; `03g` thì không.

## 5. Đổi nhãn/đơn vị chấm trên cùng dự đoán [đo]

Không huấn luyện lại. Các cách B–E không phải cách của bài hay của code; mô hình được huấn luyện với nhãn A nên B–E chỉ
cho biết độ nhạy của chỉ số, không phải ước lượng cho một mô hình huấn luyện theo nhãn đó.

| Cách chấm | n | Tỷ lệ dương | `03g` AUC-ROC | `03g` AUC-PR | `03h` AUC-ROC | `03h` AUC-PR |
|---|---:|---:|---:|---:|---:|---:|
| A. Như code | 3.635 | 14,7% | 0,899 | 0,751 | 0,850 | 0,641 |
| B. Bỏ chuỗi nhãn 1 không còn gian lận trong đầu vào | 3.577 | 13,3% | 0,888 | 0,714 | 0,833 | 0,581 |
| C. Nhãn = có gian lận trong 50 giao dịch cuối | 3.635 | 13,1% | 0,879 | 0,666 | 0,822 | 0,508 |
| D. Nhãn = giao dịch cuối là gian lận | 3.635 | 2,9% | 0,763 | 0,160 | 0,684 | 0,057 |
| E. Chỉ chuỗi không bị cắt (≤ 50 giao dịch) | 3.289 | 9,4% | 0,853 | 0,597 | 0,774 | 0,439 |

Cách chấm của code (A) là cách có lợi nhất cho mô hình trong năm cách. Không cách nào tiến gần 0,982.

## 6. Chưa kiểm

- Chưa huấn luyện lại mô hình theo nhãn C hoặc D, cũng chưa dựng baseline điểm với đặc trưng tổng hợp từ chuỗi như
  §5.1.2 mô tả. Đây là các lượt chạy mới, cần boss quyết.
- Chưa thử giả thuyết "tập test của bài cũng chứa dòng CTGAN" (oversampling trước khi chia). Bài viết rõ mẫu giả chỉ
  trộn vào train (§4.3.2), nên đây chỉ là suy đoán, chưa có bằng chứng.
- Số của `pipeline_run` ở mục 2 là 1 seed, do phiên khác chạy; tôi chỉ đọc log, không kiểm lại.
