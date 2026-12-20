# Phần 1b — Truy nguồn bộ dữ liệu "89.432 chuỗi" của bài báo

Nguồn số đo: [`notebooks/01b_truy_nguon_89432.ipynb`](../notebooks/01b_truy_nguon_89432.ipynb) (đã chạy, có output,
~60 giây), bảng đầy đủ 2.047 cấu hình ở [`01b_truy_nguon_89432.csv`](01b_truy_nguon_89432.csv). Phần trước:
[`01-du-lieu.md`](01-du-lieu.md).

Quy ước: **[đo]** = đếm trên dữ liệu Kaggle hoặc đọc trực tiếp từ PDF, code, file zip, trang web;
**[số học]** = tính từ các con số bài ghi; **[suy đoán]** = diễn giải của tôi.

## Kết luận ngắn

1. **[số học] Không có cách nhóm (không chồng lấn) nào trên dữ liệu thật cho ra được bộ số của bài.** 89.432 chuỗi
   với TB ≥ 12,35 cần ít nhất 1.104.485 giao dịch. Train Kaggle có 590.540 (chỉ đủ cho TB 6,60), train + test cũng
   chỉ 1.097.231 (TB tối đa 12,27). Kết quả này không phụ thuộc khoá nhóm, cách tách phiên hay cách lọc.
2. **[đo] Trong 2.047 cấu hình đã thử, không cấu hình nào khớp cả sáu con số, kể cả khi nới sai số lên ±15%.**
   Ứng viên tự nhiên gần nhất (không ép) là cửa sổ trượt bước 1, dài W ≈ 18–24, trên khoá uid = card1 + addr1 +
   (day − D1). Nó cho 86.348 chuỗi, 8.950 chuỗi có gian lận (10,4%), TB 11,1 và ĐLC 7,4 sau lọc. Cả năm con số đều
   nằm trong ±15% của bài. Nhưng max bằng 20, không phải 156; min sau lọc là 3; và cách dựng này khác mô tả
   "card1–card6" của bài lẫn code phụ lục. Ở nhóm phân hoạch thuần, cấu hình gần nhất có tỷ lệ gian lận chỉ 8% và
   TB/ĐLC lệch 25–95%.
3. **[đo] Code phụ lục không sinh ra các con số trong bài.** Toàn bộ code có dấu thời gian 26/3/2026, đúng ngày
   bản sửa được nộp và sau ngày nộp bài 9/2/2026. Hình 3 có nhóm "50+", nhưng code cắt mọi chuỗi còn tối đa 50 nên
   nhóm này luôn rỗng. Code tác giả cho ra 13.618 chuỗi, không phải 89.432.
4. **[số học] Bộ (TB 12,4; ĐLC 8,7; max 156) khó cùng xảy ra.** Với phân phối có TB và ĐLC như vậy, xác suất có một
   chuỗi dài 156 trong khoảng 100 nghìn chuỗi gần bằng 0. Muốn có 89.432 chuỗi sau khi lọc thì cần khoảng 1,1–1,2
   triệu giao dịch.
5. **Trả lời câu hỏi chính: không tìm được cách dựng nào ra đúng 89.432 / 8.941 / 12,4 / 8,7 / 1 / 156.** Chỉ có
   cách dựng ở ý 2 gần đúng được năm trên sáu con số, nhưng nó trái với mô tả của bài và không cho ra max 156.
   [suy đoán] Khả năng cao nhất là bộ số §5.1.1 không được đo trên dữ liệu và code đi kèm bài. Có thể chúng được viết
   ra hoặc lấy từ một lần chạy khác không công bố. Tôi không có bằng chứng trực tiếp cho điều này: không có báo cáo
   phản biện công khai, không có repo, không có bài báo nào khác dùng các con số này.

---

## 1. Mọi con số và chi tiết liên quan trong bài (đọc lại đủ 28 trang)

| # | Nội dung bài ghi | Vị trí | Đối chiếu |
|---|---|---|---|
| 1 | Nhận bài 9/2/2026, sửa 26/3/2026, nhận đăng 27/3/2026, xuất bản 1/4/2026 | tr. 1 | Code phụ lục có dấu thời gian 26/3/2026 (mục 4) |
| 2 | Dữ liệu "accessed on 1 February 2026" | tr. 15, chú thích §5.1.1 | 8 ngày trước ngày nộp bài |
| 3 | Bảng transaction có 590.540 dòng × 394 cột; bảng identity có 144.233 dòng × 41 cột | tr. 15 §5.1.1 | khớp **[đo]** |
| 4 | 20.663 giao dịch gian lận, ≈ 3,5% | tr. 15 | khớp **[đo]** |
| 5 | Gộp hai bảng theo TransactionID; điền thiếu bằng trung bình hoặc mode; mã hoá biến phân loại | tr. 15 | – |
| 6 | "group transactions by card identifiers (derived from card1–card6 features) and sort … TransactionDT" | tr. 15 | – |
| 7 | **Độ dài TB 12,4, ĐLC 8,7, min 1, max 156** "transactions per card" | tr. 15 | không khớp |
| 8 | Bỏ thẻ dưới 3 giao dịch; **89.432 chuỗi**, **8.941 chuỗi có gian lận (10%)** | tr. 15 | không khớp |
| 9 | Chia theo thời gian 70/10/20, tính trên "transactions (chronologically)" | tr. 16 | – |
| 10 | "a trivial classifier that labels all transactions as legitimate would achieve over 96% accuracy" | tr. 16 §5.1.3 | **[số học]** Đúng ở mức giao dịch (96,5%). Ở mức chuỗi với 10% chuỗi gian lận, con số này phải là 90%. |
| 11 | Đệm hoặc cắt chuỗi về tối đa 50 giao dịch | tr. 17 §5.1.4 | code cũng làm vậy |
| 12 | 10 khoảng thời gian (1 giờ … 1 năm); CTGAN 300 epoch, batch 500, λ = 10; tỷ lệ gian lận 40% | tr. 17 | – |
| 13 | Số mẫu tổng hợp chọn để tỷ lệ gian lận đạt "typically between 30 and 50% of the total training set" | tr. 14 §4.4 | – |
| 14 | Algorithm 1: chuỗi kèm k giao dịch trước gian lận; thẻ sạch lấy một cửa sổ ngẫu nhiên; nhóm theo "user" | tr. 14 | Bài không cho giá trị k; code không cài Algorithm 1 |
| 15 | Mẫu tổng hợp được trộn vào rồi nhóm lại theo card identifiers | tr. 13 §4.3.2 | code làm đúng như vậy (mục 6 của notebook) |
| 16 | Hình 2: tỷ lệ gian lận 10–70% | tr. 19 | không cho cỡ mẫu |
| 17 | "ranging from 3 to 156 transactions"; Hình 3 chia nhóm 3–5, 6–10, 11–20, 21–30, 31–50, 50+ | tr. 20 §5.5 | Code cắt về 50 nên nhóm "50+" luôn rỗng **[đo, đọc code]** |
| 18 | Hình 4: chuỗi minh hoạ dài 12 và 16 giao dịch; chữ ghi trọng số "exceeding 0.3" và (0,28; 0,31; 0,35) | tr. 21 | [quan sát bằng mắt] Các ô tương ứng trên thang màu chỉ cỡ 0,15–0,25 |
| 19 | Hình 5: khoảng 1.500 điểm hợp lệ và vài trăm điểm gian lận | tr. 22 | không cho cỡ mẫu |
| 20 | 0,71 giây cho mỗi 1000 chuỗi, tức 1408 chuỗi/giây, "approximately 17,000 transactions per second (given average sequence length of 12)" | tr. 23 §5.8 | **[số học]** 1408 × 12 = 16.896, nhất quán với TB ≈ 12 |
| 21 | "sensitivity to … cross-validation splits" | tr. 18 | Bài dùng chia theo thời gian, không dùng cross-validation |
| 22 | Code "will be made publicly available upon publication" | tr. 25 | Không tìm thấy repo công khai (mục 5) |

## 2. Các ràng buộc số học (notebook mục 3 và 9)

| Phép tính | Kết quả | Ý nghĩa |
|---|---:|---|
| 8.941 / 89.432 | 0,09998 | Đúng 10,0%. 0,1 × 89.432 = 8.943,2 nên 8.941 không phải phép nhân tròn, nhưng sát. |
| 89.432 × 12,35 (cận dưới khi làm tròn thành 12,4) | 1.104.485 | Số giao dịch tối thiểu nếu là phân hoạch |
| 590.540 / 89.432 | 6,60 | TB tối đa trên train (bài dùng) |
| 1.097.231 / 89.432 (train + test Kaggle) | 12,27 | Vẫn < 12,35 |
| 144.233 / 89.432 (chỉ GD có identity) | 1,61 | Loại |
| Toàn bộ train + CTGAN ρ = 30 / 40 / 50% | 814.110 / 949.795 / 1.139.754 GD | Chỉ ρ = 50% đủ về tổng số, nhưng mẫu tổng hợp mang khoá thẻ cũ nên không tạo thêm chuỗi (mục 3.3) |
| Phần train 70% + CTGAN ρ = 40% (như code) | 664.733 GD | Đúng bằng số dòng của `train_balanced.parquet` mà phiên phần 2 đã sinh **[đo]** |
| 590.540 / 12,4 | 47.624 | Số thẻ nếu TB tính trên mọi thẻ. Nhỏ hơn 89.432, tức có nhiều chuỗi sau lọc hơn số thẻ trước lọc. |
| Âm nhị thức (dịch 1) có TB 12,4, ĐLC 8,7 | 5,9% nhóm < 3 → 95.058 nhóm, 1,18 triệu GD; max kỳ vọng ≈ 87; P(X ≥ 156) ≈ 0 | Max 156 không hợp với TB và ĐLC này |
| Log-chuẩn có TB 12,4, ĐLC 8,7 | 1,3% nhóm < 3 → 90.646 nhóm, 1,12 triệu GD; max kỳ vọng ≈ 149 | Gần 156 hơn, nhưng vẫn cần gấp đôi lượng dữ liệu |
| Dữ liệu thật card1–card6 | 40% nhóm < 3; ĐLC 297,6; max 14.112 | Đuôi nặng đến mức không có chuỗi nào trông giống bộ số của bài |

Từ bảng trên: nếu chuỗi là phân hoạch giao dịch, như cách bài mô tả "nhóm theo thẻ", thì 89.432 và 12,4 không thể
cùng đúng trên dữ liệu thật **[số học]**. Chỉ còn ba khả năng: (a) chuỗi chồng lấn; (b) thêm dòng ngoài dữ liệu
thật; (c) con số không sinh từ dữ liệu này.

## 3. Các giả thuyết đã thử (2.047 cấu hình, notebook mục 4–10)

Thước đo: trung bình của |ln(đo/bài)| trên sáu con số (số chuỗi, số chuỗi gian lận, tỷ lệ, TB, ĐLC, max). Bằng 0
nghĩa là khớp hoàn toàn; 0,05 ≈ lệch 5%. TB, ĐLC và max được thử theo cả hai cách đọc (trước lọc / sau lọc ≥ 3), lấy
cách đọc gần hơn. "Khớp" nghĩa là lệch không quá 5%.

### 3.1 Bảng tốt nhất theo từng loại [đo]

| Loại | Cấu hình tốt nhất | Chuỗi | Gian lận | Tỷ lệ | TB | ĐLC | Max | Khớp | Điểm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bài báo** | – | **89.432** | **8.941** | **10,0%** | **12,4** | **8,7** | **156** | 6 | 0 |
| **Cửa sổ trượt `full`, bước 1 (ứng viên tự nhiên gần nhất)** | uid, W = 20 | 86.348 | 8.950 | 10,4% | 11,11 *(sau lọc)* | 7,39 | **20** | 3 | 0,400 |
| Như trên, W = 18 hoặc 24 | uid (card1–6), W = 18 / uid, W = 24 | 90.144 / 78.996 | 9.187 / 8.172 | 10,2% / 10,3% | 10,63 / 11,51 | 6,56 / 8,89 | 18 / 24 | 3 / 2 | 0,45 / 0,37 |
| Mỗi GD một chuỗi lịch sử, **lấy mẫu con** 8.941 + 80.491 | uid, k = 156, nhãn = GD cuối gian lận | 89.432 *(ép)* | 8.941 *(ép)* | 10,0% *(ép)* | 11,06 | 16,62 | 156 *(= k)* | 4 | 0,127 |
| Như trên, chọn k để (TB, ĐLC) gần nhất | uid, k = 40 | 89.432 *(ép)* | 8.941 *(ép)* | 10% *(ép)* | 9,60 | 8,96 | 40 | 4 | – |
| Cửa sổ trượt, giữ cửa sổ đuôi | uid, W = 156, bước 5, tính sau lọc | 86.217 | 6.903 | 8,0% | 9,46 | 14,39 | 156 | 2 | 0,215 |
| Phân hoạch: khoá × tách phiên × chặn × tập dữ liệu | train + test, card1+card2, tách khi cách > 6 giờ, chặn 156 | 75.256 | ≥ 6.301 | ≥ 8,4% | 9,40 | 16,94 | 156 | 1 | 0,274 |
| Cửa sổ trượt chỉ lấy cửa sổ đủ dài | uid, W = 25, bước 1 | 77.594 | 7.993 | 10,3% | 11,57 | 9,22 | 25 | 1 | 0,374 |
| Bỏ thẻ dài hơn 156 | uid | 56.567 | 3.770 | 6,7% | 6,90 | 6,89 | 148 | 0 | 0,433 |
| Bỏ thẻ dài hơn phân vị | card1–6 + addr1 + P_email, q = 99,5% | 32.795 | 3.086 | 9,4% | 10,99 | 14,54 | 123 | 0 | 0,500 |
| Mỗi GD một chuỗi lịch sử, không lấy mẫu | uid, k = 156 | 280.062 | 11.520 | 4,1% | 11,05 | 16,99 | 156 | 1 | 0,511 |
| Trộn CTGAN mô phỏng (code tác giả, ρ 30–50%) | uid, toàn bộ train, ρ = 30% | 60.919 | 8.116 | 13,3% | 10,22 | 22,44 | 1.414 | 0 | 0,686 |
| Trộn CTGAN thật (`train_balanced.parquet`, 300 epoch, ρ = 40%) | card_key của tác giả | 7.850 | 1.469 | 18,7% | 50,19 *(trước lọc)* | 364,5 | 15.336 | 0 | 2,431 |
| Tham chiếu: card1–card6 trên train (đúng mô tả) | – | 8.879 | 1.576 | 17,8% | 39,65 | 297,6 | 14.112 | 0 | 2,303 |

Thước đo điểm phạt max rất nặng: max 20 so với 156 là gấp 7,8 lần. Vì vậy ứng viên cửa sổ trượt bước 1 có điểm
0,40, dù năm con số còn lại của nó gần hơn mọi cấu hình khác không bị ép.

Phân bố số con số khớp trên 2.047 cấu hình [đo]:

| Số con số khớp | 0 | 1 | 2 | 3 | 4 | 5–6 |
|---|---:|---:|---:|---:|---:|---:|
| Số cấu hình | 1.355 | 576 | 62 | 46 | 8 | 0 |

Trong 54 cấu hình khớp 3–4 con số, 48 cấu hình là "lấy mẫu con": số chuỗi, số chuỗi gian lận và tỷ lệ là do tôi
chọn. 6 cấu hình còn lại khớp mà không bị ép:

- 4 cấu hình cửa sổ trượt bước 1 trên uid, W = 18 hoặc 20 (có trùng lặp giữa lưới thô và lưới mịn), khớp số chuỗi,
  số chuỗi gian lận và tỷ lệ.
- 2 cấu hình phân hoạch (card1–6 + DeviceInfo hoặc + id_31/id_33, tách phiên 1 giờ, chặn 156), khớp tỷ lệ, ĐLC và
  max, nhưng chỉ có khoảng 33 nghìn chuỗi.

Không cấu hình nào khớp số chuỗi và max cùng lúc mà không bị ép.

### 3.2 Chi tiết từng nhóm giả thuyết boss yêu cầu

- **Cửa sổ trượt chồng lấn** (mục 4 và 4b; 896 + 120 cấu hình; khoá card1–6, card1, uid, card1–6 + addr1; W từ 5 đến 156; bước
  từ 1 đến W; có hoặc không giữ cửa sổ đuôi). [đo] Cửa sổ cố định cho độ dài dồn về W, nên ĐLC nhỏ. Muốn max 156 thì
  W ≥ 156, khi đó TB của card1–card6 vượt 80–115. Cấu hình có số chuỗi gần 89.432 nhất là card1–6 + addr1, W = 20,
  bước 5: 90.652 chuỗi (lệch 1,4%), nhưng tỷ lệ gian lận 23,7%, TB 14,4, max 20. **Ứng viên tự nhiên tốt nhất** là
  uid, cửa sổ chỉ lấy đủ W (thẻ ngắn hơn W giữ nguyên cả thẻ), bước 1, W = 18–24. Nó cho số chuỗi 79–92 nghìn, số
  chuỗi gian lận 8,2–9,5 nghìn, tỷ lệ 10,2–10,4%, TB 10,6–11,5 và ĐLC 6,6–8,9 sau lọc. Nhưng max = W.
- **Mỗi giao dịch một chuỗi lịch sử, rồi lấy mẫu con** (mục 5 và 5b). [đo] Lấy mẫu con ép được ba con số đầu. TB và
  ĐLC chỉ phụ thuộc k, còn max đúng bằng k. Với uid, k = 156 cho TB 11,05 và ĐLC 16,99 (gần gấp đôi 8,7). Điểm gần
  (12,4; 8,7) nhất là k = 40: TB 9,60, ĐLC 8,96, max 40. Với card1–card6, k = 13 cho TB 12,37 nhưng ĐLC chỉ 2,10.
  Không k nào cho cả ba.
- **Trộn mẫu CTGAN** (mục 6; mô phỏng đúng `CTGANFraud.sample`: khoá thẻ lấy từ một giao dịch gian lận thật,
  thời điểm ±86.400 giây; thêm bản thật do phiên phần 2 sinh). [đo] Số nhóm không đổi: 14.893 trên toàn bộ train,
  13.245 trên phần train 70%. Số chuỗi chỉ tăng nhẹ, từ 8.879 lên 9.130, vì vài thẻ ngắn có gian lận vượt ngưỡng 3.
  Nếu cho mỗi dòng tổng hợp một thẻ mới thì các dòng đó thành nhóm dài 1 và bị lọc. Bản thật cho 7.850 chuỗi, max
  15.336. Kết luận: trộn CTGAN không thể tạo ra 89.432 chuỗi.
- **Chỉ giao dịch có identity (inner join, 144.233)**. [số học] TB tối đa 1,61 trên 89.432 chuỗi. [đo] Trong lưới
  (mục 7), mọi cấu hình trên tập này đều cho dưới 20 nghìn chuỗi.
- **Gộp train + test Kaggle (1.097.231)**. [số học] Vẫn thiếu khoảng 7 nghìn giao dịch để đạt TB 12,35. [đo] Gần
  nhất về số chuỗi: uid + P_emaildomain, tách khi cách > 30 ngày, chặn 50, được 88.562 chuỗi (lệch 1%). Nhưng TB khi
  đó chỉ 1,9 trước lọc / 5,9 sau lọc, và chuỗi gian lận ≥ 3.036. uid, chặn 156 cho 100.095 chuỗi, TB sau lọc 7,46.
- **Khoá khác và khoá sau điền thiếu** (14 khoá: card1–6 sau khi điền mode, + ProductCD, + addr1/addr2,
  + P_email, + DeviceInfo, + id_31/id_33, uid với card1–6). [đo] Điền mode chỉ gộp 14.893 nhóm xuống 14.861, gần như
  không đổi. Tách phiên theo ngưỡng 1 giờ đến 30 ngày cùng chặn 50 hoặc 156 cho 882 cấu hình. Như đã chứng minh ở
  mục 2, không cấu hình nào vượt được ràng buộc số học.
- **Loại ngoại lai theo phân vị hoặc chặn 156** (mục 8). [đo] Bỏ thẻ card1–card6 dài hơn 156 còn 8.356 chuỗi, TB
  11,2 trước lọc, ĐLC 20,3, 13,6% có gian lận. TB gần đúng, nhưng số chuỗi chỉ bằng 1/10.
- **Giải ngược bằng lưới** (mục 7 và 10). [đo] Mỗi con số riêng lẻ đều có cấu hình chạm tới: số chuỗi 88.562;
  tỷ lệ 10,0%; TB 12,73; ĐLC 8,69; max 156. Nhưng năm cấu hình đó hoàn toàn khác nhau, và mỗi cấu hình lệch xa ở các
  con số còn lại (bảng "gần nhất theo từng tiêu chí" trong notebook).
- **Bộ dữ liệu công khai khác** [số học, không tải dữ liệu]. Theo kích thước công bố, dữ liệu thẻ châu Âu có 284.807
  giao dịch, 492 gian lận, không có mã thẻ. PaySim có khoảng 6,36 triệu giao dịch, 8.213 gian lận, `nameOrig` gần
  như duy nhất. Elliptic có 203.769 nút. Không bộ nào cho tự nhiên 89.432 chuỗi hoặc 8.941 chuỗi gian lận. Chuỗi gian
  lận 10% cũng không khớp với tỷ lệ gốc của bộ nào. Phép thử này chỉ là đối chiếu số học, tôi chưa đo trên các bộ đó.

## 4. Dấu vết trong code và file zip phụ lục [đo]

- File zip tải từ MDPI (`https://www.mdpi.com/2227-7390/14/7/1183/s1`) có SHA-256 trùng với file boss đang có
  (`a3089fdb…a394d17a`). Không có phiên bản phụ lục nào khác.
- Mọi file trong zip có mtime trong khoảng **26/3/2026 22:50–23:13**, theo giờ máy nén. Toàn bộ 4.373 dòng code nằm
  trong 23 phút đó.
- Mọi file mang cùng một thuộc tính `com.apple.quarantine` `0081;69c55a7f;Chrome;…`: được Chrome tải về trong một
  lần, lúc **2026-03-26 16:10:39 UTC**. Đây là ngày ghi "Revised" trên bài. [suy đoán] Code được dựng hoặc tải về lúc
  sửa bài, không phải code dùng để chạy thí nghiệm trước khi nộp (9/2/2026).
- `configs/default.yaml` ghi "All values taken directly from the paper (Section 5.1.4)". [suy đoán] Code được viết
  theo bài, không phải bài viết theo code.
- `sequence_length_experiment.py` tính độ dài sau khi đã cắt về `max_seq_len = 50`, nên nhóm `(51, 999, "50+")`
  luôn rỗng. Hình 3 lại có điểm "50+" với sai số chuẩn, nên Hình 3 không thể sinh từ code này.
- Code không cài Algorithm 1 (không có cửa sổ k, không lấy cửa sổ ngẫu nhiên cho thẻ sạch), không có hằng số nào
  trùng 89.432, 8.941, 12,4, 8,7 hay 156, và không có test nào dùng dữ liệu thật.
- `tests/test_dataset.py` và `tests/test_transformer.py` có cùng kích thước (5.739 byte) nhưng nội dung khác nhau.

## 5. Tài liệu bên ngoài

| Nguồn | Điều đọc được | Loại |
|---|---|---|
| [MDPI, trang bài](https://www.mdpi.com/2227-7390/14/7/1183) | Feature Paper, xuất bản 1/4/2026; không dẫn repo GitHub | [đo, đọc web] |
| [MDPI, trang versions/notes](https://www.mdpi.com/2227-7390/14/7/1183/notes) | Có bản PDF gốc (1/4/2026) và một lần "article html file updated" ngày 3/9/2026 (loại "Update"); không có đính chính, erratum hay bình luận | [đo, đọc web] |
| [MDPI, review report](https://www.mdpi.com/2227-7390/14/7/1183/review_report) | HTTP 404: bài không công bố báo cáo phản biện | [đo] |
| [MDPI, phụ lục s1](https://www.mdpi.com/2227-7390/14/7/1183/s1) | Zip 65.764 byte, trùng SHA-256 với bản boss có | [đo] |
| [Trang Bristol của bài](https://research-information.bris.ac.uk/en/publications/temporal-transformer-with-conditional-tabular-gan-for-credit-card/) | HTTP 403, không đọc được | – |
| Tìm "89,432" + IEEE-CIS, và "12.4" + chuỗi card1–card6 | Chỉ thấy chính bài này; không bài nào khác dùng các con số đó | [đo, tìm web] |
| [elm-as/CRDFX](https://github.com/elm-as/CRDFX) | Dựng "217,850 reconstructed card-holders" bằng uid = card1 + addr1 + (day − D1) trên 590.540 GD; **trùng đúng** số nhóm uid tôi đo (217.850) | [đo, đọc web] — kiểm chứng chéo cho cách đếm của tôi |
| [Ajha2005/Sequential-Fraud-Detection](https://github.com/Ajha2005/Sequential-Fraud-Detection) | Một khoá thẻ khác cho 161.453 thẻ, "at least half … contain one transaction" | [đo, đọc web] |
| [CTCN, PeerJ CS 2023](https://peerj.com/articles/cs-1634) | CTGAN + TCN cho gian lận thẻ; cùng ý tưởng nhưng không dùng 89.432 | [đo, tìm web]; chưa đọc kỹ cách dựng chuỗi |
| Các bài khác dùng IEEE-CIS theo chuỗi (kết quả tìm kiếm: arXiv 2605.18913 dùng cửa sổ 36.000 chuỗi; arXiv 2609.34031 dùng 5.527 nhóm) | Số chuỗi khác hẳn; không bài nào báo bộ số giống bài này | [đo, tìm web; chỉ đọc đoạn trích, chưa mở toàn văn] |

Không tìm thấy bản preprint, repo công khai của tác giả, hay báo cáo phản biện nào giải thích cách dựng.

## 6. Kết luận

**Có tìm được cách dựng ra đúng hoặc rất gần 89.432 không? Không.**

- [số học] Mọi cách "nhóm giao dịch theo thẻ" (phân hoạch) trên 590.540 giao dịch đều bị loại, dù dùng khoá nào,
  tách phiên hay chặn thế nào. Gộp test Kaggle cũng không đủ dữ liệu.
- [đo] Các cách chồng lấn (cửa sổ trượt, lịch sử mỗi giao dịch) khớp được số chuỗi và tỷ lệ khi ta tự chọn tham
  số. Nhưng max luôn bằng kích thước cửa sổ. Khi cửa sổ là 156 thì TB hoặc ĐLC lệch xa; khi TB và ĐLC gần đúng thì
  max chỉ khoảng 20.
- [đo] Trộn mẫu CTGAN theo đúng code tác giả không tạo thêm chuỗi, vì mẫu tổng hợp mượn khoá của thẻ đã có.
- [đo] Code phụ lục cho 13.618 chuỗi (phần 1), có ngày tạo trùng ngày sửa bài, và không thể sinh Hình 3.

**Giả thuyết gần nhất mà không ép:** cửa sổ trượt dài 20, bước 1, trên uid = card1 + addr1 + (day − D1). Thẻ ngắn
hơn 20 giữ nguyên cả thẻ, rồi bỏ chuỗi dưới 3. Kết quả [đo]:

| | Bài | Đo được | Lệch |
|---|---:|---:|---:|
| Số chuỗi | 89.432 | 86.348 | −3,4% |
| Chuỗi có gian lận | 8.941 | 8.950 | +0,1% |
| Tỷ lệ | 10,0% | 10,4% | +0,4 điểm |
| TB / ĐLC (sau lọc) | 12,4 / 8,7 | 11,1 / 7,4 | −10% / −15% |
| Min / max | 1 / 156 | 3 / 20 | max sai gấp 7,8 lần |

[suy đoán] Sự gần đúng về số chuỗi và tỷ lệ 10% khá đáng chú ý. Nhưng tôi **không** coi đây là lời giải, vì bốn lẽ:

- max 156 là bất khả với mọi cửa sổ dài ≤ 24;
- bài nói rõ nhóm theo card1–card6 và min 1;
- tham số W = 20, bước 1 là do tôi dò, bài không nhắc tới;
- trong lưới hơn 2 nghìn cấu hình, việc một vài cấu hình tình cờ gần ở vài con số là điều dự kiến được.

Nếu muốn kiểm thêm, có thể thử mô hình phần 2 trên cách dựng này như một phân tích độ nhạy.

Giả thuyết "mỗi giao dịch một chuỗi lịch sử theo uid, k = 156, lấy mẫu con" có điểm tốt hơn vì max = 156. Nhưng số
chuỗi và tỷ lệ của nó là do ép, và ĐLC 16,6 gần gấp đôi 8,7.

**Có nhất quán với phần còn lại của bài không:** Bộ số §5.1.1 chỉ nhất quán với §5.5 (3–156) và §5.8 (TB ≈ 12).
Nó mâu thuẫn với: cỡ dữ liệu (§5.1.1, mục 2); câu "trên 96% accuracy" ở mức chuỗi (§5.1.3); và "cắt về 50"
(§5.1.4) cộng với code, so với nhóm "50+" ở Hình 3.

**Những khả năng chưa loại trừ:**

1. Tác giả dùng một khoá hoặc quy trình khác hoàn toàn, chưa công bố. Ví dụ có thể là dữ liệu sau khi gộp với
   một nguồn ngoài, hoặc chuỗi được lấy mẫu lặp. Không kiểm được nếu tác giả không cung cấp.
2. Tác giả lấy chuỗi từ dữ liệu đã cân bằng bằng một cách gán khoá thẻ khác code phụ lục, ví dụ GAN sinh cả
   card1–card6. [số học] Cần ρ ≥ 48,6% trên toàn bộ train, và các thẻ "mới" phải có ≥ 3 giao dịch, nên khó.
3. Số liệu được viết minh hoạ hoặc ước lượng, không đo. [suy đoán] Khả năng này phù hợp nhất với các dấu hiệu:
   ràng buộc số học bị vi phạm, 8.941/89.432 tròn 10%, Hình 3 không sinh được từ code, Hình 4 có thang màu không
   khớp chữ, và code được tạo đúng ngày sửa bài.

**Đề xuất cho các phần sau:** giữ nguyên cách dựng đã chọn ở phần 1 (code tác giả, hoặc uid làm phân tích độ nhạy).
Ghi trong báo cáo cuối rằng bộ số §5.1.1 không tái tạo được, kèm lập luận số học ở mục 2. Nếu thầy muốn, có thể
email tác giả liên hệ (jl3758@cornell.edu, theo tr. 1) hỏi script dựng chuỗi; việc gửi thư là để boss quyết.
