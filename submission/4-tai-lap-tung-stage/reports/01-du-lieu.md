# Phần 1 — Dữ liệu IEEE-CIS so với §5.1.1 của bài báo

Nguồn số đo: [`notebooks/01_data_check.ipynb`](../notebooks/01_data_check.ipynb) (đã chạy, có output), số thô ở
[`01_data_check.json`](01_data_check.json). Số bài ghi lấy từ §5.1.1 (trang 15–16) và §5.5 (trang 17) của
`mathematics-14-01183.pdf`, đã đọc lại trực tiếp từ PDF. Giả định dùng khi đo: [`../ASSUMPTIONS.md`](../ASSUMPTIONS.md).

Quy ước: **đo được** = đếm trực tiếp trên dữ liệu Kaggle; **suy đoán** = diễn giải của tôi, được ghi rõ.

## 1. Bài báo ghi / đo được / lệch

Cách nhóm dùng cho các dòng 7–13: nối chuỗi card1–card6 (NaN → `"NA"`), đúng như
`data/preprocessing.py::_build_card_key` của tác giả, trên toàn bộ 590.540 giao dịch, sắp theo `TransactionDT`.

| # | Con số | Bài báo ghi | Đo được | Lệch |
|---|---|---:|---:|---:|
| 1 | Dòng bảng transaction | 590.540 | 590.540 | khớp |
| 2 | Cột bảng transaction | 394 | 394 | khớp |
| 3 | Dòng bảng identity | 144.233 | 144.233 | khớp |
| 4 | Cột bảng identity | 41 | 41 | khớp |
| 5 | Số giao dịch gian lận | 20.663 | 20.663 | khớp |
| 6 | Tỷ lệ gian lận | ≈ 3,5% | 3,499% | khớp |
| – | Số cột sau khi gộp (bài không ghi) | – | 434 (= 394 + 41 − 1) | – |
| – | Giao dịch có dữ liệu identity (bài không ghi) | – | 144.233 / 590.540 (24,4%) | – |
| 7 | Độ dài chuỗi trung bình | 12,4 | 39,65 | +220% |
| 8 | Độ lệch chuẩn độ dài | 8,7 | 297,6 | ×34 |
| 9 | Độ dài nhỏ nhất | 1 | 1 | khớp |
| 10 | Độ dài lớn nhất | 156 | 14.112 | ×90 |
| – | Tổng số thẻ (trước lọc; bài không ghi trực tiếp) | ≈ 47.624 *(suy ra = 590.540 / 12,4)* | 14.893 | −69% |
| 11 | Số chuỗi sau khi bỏ thẻ < 3 giao dịch | 89.432 | 8.879 | −90% |
| 12 | Số chuỗi có ít nhất một gian lận | 8.941 | 1.576 | −82% |
| 13 | Tỷ lệ chuỗi có gian lận | 10% | 17,75% | +7,8 điểm |
| 14 | Chia theo thời gian 70/10/20 | 70/10/20 | 413.378 / 59.054 / 118.108 giao dịch | khớp (đúng tỷ lệ) |
| 15 | Độ dài chuỗi §5.5 | 3 đến 156 | 3 đến 14.112 (sau lọc) | max lệch ×90 |

Số card1–card6 khớp với lần kiểm tra sơ bộ trước (14.893 thẻ, trung bình 39,7, max 14.112, 8.879 thẻ ≥ 3,
1.576 có gian lận).

**Phân bố độ dài (đo được):** trung vị chỉ 4 giao dịch/thẻ, nhưng 523 khoá có hơn 156 giao dịch và gom
429.801 giao dịch (72,8% dữ liệu). Khoá lớn nhất `9500_321.0_150.0_visa_226.0_debit` có 14.112 giao dịch.
*Suy đoán:* các khoá card1–card6 lớn này là nhóm thẻ cùng ngân hàng/loại thẻ chứ không phải một người dùng,
nên card1–card6 không phải định danh thẻ.

### Theo cách mã tác giả dựng (chia trước, dựng chuỗi riêng trong từng phần, cắt còn 50)

Mã phụ lục chia 70/10/20 theo `TransactionDT` trên từng giao dịch, sau đó `build_sequence_dataset` nhóm
card1–card6 **trong từng phần**, bỏ nhóm < 3, gán nhãn chuỗi trước khi cắt, rồi giữ 50 giao dịch cuối.

| Phần | Giao dịch | Gian lận | Thẻ | TB / ĐLC độ dài | Max | Chuỗi ≥ 3 | Chuỗi ≥ 3 có gian lận | Tỷ lệ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 413.378 | 14.538 | 13.245 | 31,2 / 220,4 | 9.651 | 7.647 | 1.266 | 16,6% |
| val | 59.054 | 2.061 | 5.374 | 11,0 / 55,0 | 2.058 | 2.336 | 349 | 14,9% |
| test | 118.108 | 4.064 | 7.474 | 15,8 / 88,0 | 3.003 | 3.635 | 534 | 14,7% |
| **Tổng** | 590.540 | 20.663 | – | – | – | **13.618** | **2.149** | 15,8% |

Ảnh hưởng của cắt còn 50 giao dịch cuối (đo được):

| Phần | Chuỗi bị cắt | trong đó chuỗi gian lận | Giao dịch bị bỏ | Chuỗi nhãn 1 nhưng 50 GD cuối không còn gian lận | TB / ĐLC sau cắt |
|---|---:|---:|---:|---:|---:|
| train | 935 | 597 | 283.487 | 189 | 16,0 / 15,9 |
| val | 196 | 129 | 25.420 | 39 | 12,7 / 14,2 |
| test | 346 | 226 | 63.542 | 58 | 13,6 / 14,8 |
| Tổng | 1.477 | 952 | 372.449 (63% dữ liệu) | 286 | – |

Đo thêm: 6.222 khoá thẻ có mặt ở cả train và test; 1.101 khoá chỉ có ở test.

Nhận xét (đo được): ngay cả theo đúng mã tác giả, số chuỗi là 13.618 chứ không phải 89.432; cắt 50 bỏ 63%
giao dịch; 286 chuỗi mang nhãn gian lận mà phần đầu vào còn lại không có giao dịch gian lận nào. Thú vị là
trung bình độ dài *sau cắt* ở val/test (12,7 / 13,6) gần 12,4, nhưng độ lệch chuẩn (14–15) và max (50) không
khớp 8,7 và 156, nên tôi không coi đó là lời giải thích.

## 2. So các cách dựng chuỗi

Năm con số của bài: **89.432 chuỗi ≥ 3; 8.941 có gian lận; TB 12,4; ĐLC 8,7; max 156** (min 1).
Cột "TB/ĐLC (tất cả)" tính trên mọi nhóm trước lọc, như cách bài viết (vì bài ghi min = 1); cột "TB/ĐLC (≥ 3)"
tính sau lọc. Mọi dòng đều đo được trên 590.540 giao dịch train, trừ hai dòng cuối.

| Cách dựng | Số nhóm | TB / ĐLC (tất cả) | Max | Chuỗi ≥ 3 | Có gian lận | Tỷ lệ | TB / ĐLC (≥ 3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Bài báo ghi** | *≈47.624 (suy ra)* | **12,4 / 8,7** | **156** | **89.432** | **8.941** | **10,0%** | ? |
| card1–card6 (mã tác giả) | 14.893 | 39,7 / 297,6 | 14.112 | 8.879 | 1.576 | 17,8% | 65,6 / 383,3 |
| chỉ card1 | 13.553 | 43,6 / 329,1 | 14.932 | 8.419 | 1.518 | 18,0% | 69,3 / 415,4 |
| card1+card2 | 14.524 | 40,7 / 314,9 | 14.891 | 8.713 | 1.559 | 17,9% | 66,9 / 404,4 |
| card1–card6 + addr1 | 43.018 | 13,7 / 101,0 | 9.900 | 19.237 | 2.702 | 14,0% | 29,1 / 149,7 |
| card1–card6 + addr1 + P_emaildomain | 94.873 | 6,2 / 35,7 | 4.002 | 33.270 | 3.454 | 10,4% | 15,4 / 59,1 |
| uid = card1 + addr1 + (day − D1) | 217.850 | 2,7 / 5,5 | 1.414 | 56.575 | 3.772 | 6,7% | 7,0 / 9,5 |
| uid + P_emaildomain | 273.919 | 2,2 / 4,2 | 1.414 | 53.898 | 3.090 | 5,7% | 6,1 / 8,4 |
| Alg. 1, card1–card6, mỗi GD gian lận 1 cửa sổ, k = 10 | 33.729 | 8,2 / 4,0 | 11 | 27.310 | 20.007 | 73,3% | 9,9 / 2,4 |
| Alg. 1, card1–card6, mỗi GD gian lận, k = 20 | 33.729 | 14,2 / 8,5 | 21 | 27.310 | 20.007 | 73,3% | 17,3 / 6,4 |
| Alg. 1, card1–card6, mỗi GD gian lận, k = 155 | 33.729 | 75,7 / 70,4 | 156 | 27.310 | 20.007 | 73,3% | 93,1 / 67,2 |
| Alg. 1, card1–card6, mỗi thẻ gian lận, k = 20 | 14.893 | 6,9 / 7,2 | 21 | 8.599 | 1.296 | 15,1% | 11,0 / 7,0 |
| Alg. 1, card1–card6, mỗi thẻ gian lận, k = 155 | 14.893 | 12,1 / 24,5 | 156 | 8.599 | 1.296 | 15,1% | 20,1 / 29,9 |
| Alg. 1, uid, mỗi GD gian lận, k = 155 | 230.397 | 3,0 / 5,5 | 156 | 64.323 | 11.520 | 17,9% | 7,7 / 8,8 |
| Alg. 1, uid, mỗi thẻ gian lận, k = 155 | 217.850 | 2,6 / 4,0 | 156 | 54.073 | 1.270 | 2,3% | 6,7 / 6,5 |
| Khối không chồng lấn L = 10 (thử thêm) | 68.552 | 8,6 / 2,9 | 10 | 61.465 | 10.303 | 16,8% | 9,5 / 1,6 |
| Khối không chồng lấn L = 156 (thử thêm) | 17.421 | 33,9 / 55,0 | 156 | 11.402 | 3.329 | 29,2% | 51,1 / 61,3 |
| train + test Kaggle, card1–card6 | 19.311 | 56,8 / 500,3 | 26.121 | 11.924 | ≥ 1.655 | – | 91,2 / 634,2 |
| train + test Kaggle, uid | 386.568 | 2,8 / 5,8 | 1.602 | 100.062 | ≥ 3.868 | – | 7,5 / 10,1 |

Đầy đủ k = 5, 10, 20, 50, 155 cho cả hai cách đọc Algorithm 1 có trong notebook. Với "train + test", test
không có nhãn nên số chuỗi có gian lận là cận dưới.

Nhận xét (đo được):

- Không cách nào cho đồng thời năm con số. Cách gần nhất về **số chuỗi** là uid trên train + test
  (100.062, lệch +12%) hoặc uid trên train (56.575, −37%), nhưng độ dài TB/max và tỷ lệ gian lận (≤ 6,7%)
  lệch xa.
- Cách gần nhất về **TB/ĐLC (tất cả)** là Alg. 1 card1–card6, mỗi giao dịch gian lận, k = 20 (14,2 / 8,5),
  nhưng số chuỗi 27.310 và tỷ lệ gian lận 73% thì không khớp, max 21.
- Cách gần nhất về **tỷ lệ chuỗi gian lận 10%** là card1–card6 + addr1 + P_emaildomain (10,4%), nhưng
  33.270 chuỗi, TB 6,2, max 4.002.
- Max đúng bằng 156 chỉ đạt được khi tự đặt cửa sổ 156 (k = 155 hoặc L = 156); không có khoá nhóm tự nhiên
  nào cho max 156.

## 3. Nhất quán nội tại của bài (chỉ dùng số bài ghi)

| Phép tính | Kết quả | Nhận xét |
|---|---:|---|
| Số thẻ suy ra = 590.540 / 12,4 | ≈ 47.624 | Nếu 12,4 là trung bình trên mọi thẻ (bài ghi min = 1, nên là trước lọc) |
| Lọc thẻ ≥ 3 phải cho ≤ 47.624 chuỗi | bài ghi 89.432 | **Mâu thuẫn**: sau lọc nhiều chuỗi hơn tổng số thẻ trước lọc |
| Nếu 12,4 là trung bình trên 89.432 chuỗi sau lọc | cần 1.108.957 giao dịch | Gấp 1,88 lần 590.540 → mâu thuẫn (trừ khi chuỗi chồng lấn/lặp giao dịch hoặc dùng cả train + test 1.097.231 — gần nhưng vẫn thiếu, và test không có nhãn) |
| Nếu 89.432 chuỗi không chồng lấn phủ hết 590.540 giao dịch | TB tối đa 6,6 | Không thể là 12,4 |
| 8.941 / 89.432 | 9,998% | Đúng 10,0% đến 4 chữ số |
| (156 − 12,4) / 8,7 | z ≈ 16,5 | Có thể với phân phối lệch phải, không tự nó là mâu thuẫn |
| 12,4 − 2 × 8,7 | −5,0 | Cùng với min 1 cho thấy phân phối rất lệch; không mâu thuẫn |

*Suy đoán:* chỉ có một cách để 89.432 và 12,4 cùng đúng với 590.540 giao dịch là chuỗi **chồng lấn**
(một giao dịch nằm trong nhiều chuỗi, ví dụ cửa sổ trượt), mà bài không mô tả và mã phụ lục không làm.
Tôi chưa thử cửa sổ trượt vì không có tham số nào trong bài để định nó; nếu boss muốn, đây là hướng duy nhất
còn lại có thể cho ra đúng số chuỗi.

## 4. Kết luận

**Khớp (đo được):** mọi con số về bảng thô — 590.540 × 394, 144.233 × 41, 20.663 gian lận (3,5%), và cách
chia 70/10/20 theo thời gian. Số cột sau khi gộp là 434 (bài không ghi).

**Không khớp (đo được):** mọi con số về chuỗi. Theo đúng mô tả "card identifiers derived from card1–card6"
(cũng là mã của tác giả): 14.893 thẻ, TB 39,7, ĐLC 297,6, max 14.112, 8.879 chuỗi ≥ 3, 1.576 có gian lận
(17,8%), so với bài 12,4 / 8,7 / 156 / 89.432 / 8.941 (10%). Theo đúng mã tác giả (chuỗi dựng riêng trong từng
phần): 13.618 chuỗi, 2.149 có gian lận.

**Có cách hiểu nào tái tạo được không:** không. Trong 7 khoá nhóm, 20 biến thể Algorithm 1, 4 biến thể khối,
và 2 biến thể train + test, không biến thể nào khớp quá một hoặc hai trong năm con số cùng lúc. Bản thân các
con số của bài cũng mâu thuẫn với nhau (89.432 chuỗi sau lọc > 47.624 thẻ suy ra trước lọc), nên không có
cách nhóm không chồng lấn nào trên 590.540 giao dịch có thể cho ra cả hai. *Suy đoán:* mô tả chuỗi trong
§5.1.1 không được sinh ra từ mã phụ lục; mọi bảng kết quả dựa trên "89.432 chuỗi" không thể được tái tạo
từ mô tả trong bài.

**Hệ quả cho các phần sau:** phải chọn một cách dựng chuỗi làm chính, biết trước rằng nó sẽ không khớp
mô tả dữ liệu của bài. Lựa chọn hợp lý nhất (đề xuất, chờ boss quyết):

1. **Mã tác giả nguyên trạng** (card1–card6, dựng trong từng phần, cắt 50): bám sát "những gì tác giả
   công bố" nhất; nhược điểm là khoá không phải định danh thẻ và 63% giao dịch bị cắt bỏ.
2. **uid = card1 + addr1 + (day − D1)**: gần định danh thẻ thật hơn, số chuỗi gần nhất (56.575), nhưng
   lệch khỏi cả bài lẫn mã.
3. Chạy cả hai, lấy (1) làm chính và (2) làm phân tích độ nhạy.
