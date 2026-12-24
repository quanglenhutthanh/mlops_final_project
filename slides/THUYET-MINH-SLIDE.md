# Thuyết minh từng slide

Tài liệu đi kèm `slides-thuc-nghiem.tex` (22 trang). Mỗi trang có bốn phần: ý chính, giải thích, lời trình bày gợi ý, và notebook nguồn của số liệu.

- Số trang theo thứ tự hiện tại của file tex: bảng năm mô hình ở trang 10, bảng so sánh feature ở trang 11, slide điều chỉnh sau full pipeline ở phụ lục (trang 20). `slide_draft.pdf` phải biên dịch lại mới khớp thứ tự này.
- Đường dẫn tính từ `submission/main/`.
- "Notebook final" là `fraud-detection/notebooks/fraud_detection_combo4_end_to_end.ipynb`.
- Các notebook `01`–`03h` của phần TAT-CTGAN nằm trong `3-dieu-chinh-sau-full-pipeline/notebooks/`.
- Mọi lượt chạy dùng seed 42, một seed.
- Cuối tài liệu có hai phần giải thích chi tiết: A về feature, B về cấu hình năm mô hình.

## Bảng tra nhanh

| Trang | Slide | Notebook hoặc nguồn |
|---|---|---|
| 1 | Trang đầu | Notebook final; `2-full-pipeline`; `03c`, `03g` |
| 2 | Nội dung | Không có số liệu |
| 3 | Tổng quan IEEE-CIS | `00_eda.ipynb` |
| 4 | Mất cân bằng lớp, PR-AUC | `00_eda.ipynb`; notebook final mục 3.1 |
| 5 | Năm mô hình | Notebook final mục 6 |
| 6 | 431 cột thô đến 325 feature | Notebook final mục 3.2, 3.4, 5 |
| 7 | 37 feature tự tạo | Notebook final mục 3.3, 3.5, 5 |
| 8 | Chống rò rỉ, SHAP | Notebook final mục 5, 9.2 |
| 9 | Setup | Notebook final mục 3.5, 4, 6 |
| 10 | Năm mô hình trên test | Notebook final mục 7.1 |
| 11 | Trước và sau feature engineering | `13_matrix_cpu.ipynb`, `13_matrix_dl.ipynb`; notebook final mục 7.1 |
| 12 | Kiến trúc TAT-CTGAN | Không có notebook: `default.yaml` |
| 13 | Chấm theo thẻ | `01_data_check.ipynb`, `01b_truy_nguon_89432.ipynb` |
| 14 | Full pipeline của tác giả | Không có notebook: `per_seed_results_seed42.json` |
| 15 | Pipeline MLOps | Notebook final mục 6; code `fraud-detection/` |
| 16 | Thành phần MLOps | Notebook final mục 7.3, 10; code `fraud-detection/` |
| 17 | Kết luận | Notebook final mục 7.1, 7.2, 9.2; `2-full-pipeline`; `03c`, `03g`, `03b` |
| 18 | Giới hạn | Notebook final mục 7.1, 7.2, 8, 9.1, 10; `13_matrix_dl.ipynb` |
| 19 | Tài liệu tham khảo | Không có số liệu |
| 20 | Phụ lục: điều chỉnh sau full pipeline | `03a`, `03c`, `03h`, `03g`, `03b` |
| 21 | Phụ lục: Stage 1 | `02b_ctgan_can_bang.ipynb`, `02c_ctgan_thu_vien.ipynb` |
| 22 | Phụ lục: T1, T2a | Không có notebook: `diagnostics/t1_inject_test.py`, `t2a_sliding_split.py` |

---

## Trang 1. Trang đầu

**Ý chính.** Bài trình bày có hai phần: mô hình final của đồ án, và việc tái lập bài báo TAT-CTGAN.

**Giải thích.**

- Dữ liệu: 590.540 giao dịch, 3,50% là gian lận.
- Mô hình final: LightGBM trên 325 feature, PR-AUC 0,571 và ROC-AUC 0,910 trên test.
- Tái lập: code của bài báo chạy nguyên trạng cho ROC-AUC 0,658; sau điều chỉnh đạt 0,846–0,899; bài báo ghi 0,982.

**Lời trình bày gợi ý.** "Nhóm em trình bày phần thực nghiệm của đồ án phát hiện gian lận trên bộ IEEE-CIS. Có hai kết quả chính. Một là mô hình final, LightGBM trên 325 feature, đạt PR-AUC 0,571 trên test. Hai là nhóm chạy lại code của bài báo TAT-CTGAN và không tái lập được con số bài báo công bố."

**Nguồn.**

- 0,571 và 0,910: notebook final mục 7.1.
- 0,658: `2-full-pipeline/ket-qua/per_seed_results_seed42.json`.
- 0,846–0,899: `03c_stage2_chuan_hoa.ipynb`, `03g_stage2_khong_ctgan.ipynb`.

## Trang 2. Nội dung

**Ý chính.** Bảy mục và một phụ lục.

**Lời trình bày gợi ý.** "Bài gồm bảy phần: dữ liệu, thuật toán, feature engineering, kết quả mô hình final, tái lập TAT-CTGAN, pipeline MLOps và kết luận. Phụ lục có ba trang, dùng khi hỏi đáp." Trang này nên lướt trong khoảng 15 giây.

**Nguồn.** Không có số liệu riêng.

## Trang 3. IEEE-CIS: 590.540 giao dịch trong 182 ngày

**Ý chính.** Bộ dữ liệu lớn, nhiều cột, thiếu nhiều, và tên cột bị ẩn nghĩa.

**Giải thích.**

- Hai bảng: `train_transaction` nối trái với `train_identity` theo `TransactionID`. Chỉ 24,4% giao dịch có dòng identity.
- 431 cột feature: 400 cột số, 31 cột phân loại. Trung bình 45% số ô bị thiếu.
- Không có mã thẻ. Muốn theo dõi một khách hàng phải tự ghép khóa từ `card1`, `addr1` và `D1`. Khóa này quay lại ở trang 7.
- Chỉ dùng phần train của Kaggle vì phần test không có nhãn.

**Lời trình bày gợi ý.** "Dữ liệu là giao dịch thật của Vesta, 590 nghìn giao dịch trong 182 ngày. Có ba khó khăn: gần một nửa số ô bị thiếu, tên cột bị ẩn nghĩa nên không biết cột nào là gì, và không có mã thẻ nên phải tự suy ra khách hàng."

**Nguồn.** `00_eda.ipynb` (590.540; 20.663; 431 cột; 45,4% ô thiếu; 24,4% có identity; 182 ngày).

## Trang 4. Chỉ 3,50% giao dịch là gian lận

**Ý chính.** Vì dữ liệu mất cân bằng nên metric chính là PR-AUC, không phải accuracy.

**Giải thích.**

- 20.663 / 590.540 = 3,50%.
- Accuracy vô nghĩa: mô hình đoán tất cả là hợp lệ đã đúng 96,50%.
- PR-AUC là diện tích dưới đường precision–recall của lớp gian lận. Mô hình đoán ngẫu nhiên có PR-AUC bằng tỉ lệ gian lận, tức khoảng 0,035. Vì vậy 0,571 là cao gấp khoảng 16 lần mức ngẫu nhiên.
- ROC-AUC báo kèm vì bài báo TAT-CTGAN lấy ROC-AUC làm metric chính. ROC-AUC ít nhạy với mất cân bằng nên thường trông cao.

**Lời trình bày gợi ý.** "Chỉ 3,5% giao dịch là gian lận. Nếu dùng accuracy thì đoán bừa tất cả là hợp lệ cũng được 96,5%. Nhóm em dùng PR-AUC vì nó đo trực tiếp trên lớp gian lận. ROC-AUC được báo kèm để so với bài báo."

**Nguồn.** `00_eda.ipynb`; notebook final mục 3.1 (in 569.877 hợp lệ, 20.663 gian lận, accuracy 96,50%).

## Trang 5. Năm mô hình có giám sát

Chi tiết cấu hình từng mô hình: xem "Giải thích chi tiết B" ở cuối tài liệu.

**Ý chính.** Năm mô hình cùng train trên một bộ feature; mô hình có PR-AUC validation cao nhất được phục vụ.

**Giải thích.**

- **LR:** mô hình tuyến tính, làm mốc đơn giản nhất. Đầu vào 460 cột sau khi one-hot và thêm cờ thiếu.
- **Random Forest:** 300 cây train độc lập, mỗi lá ít nhất 5 mẫu.
- **LightGBM:** gradient boosting, cây sau sửa lỗi của cây trước. Dừng sớm ở 3.331 cây. Đây là mô hình duy nhất được tinh chỉnh.
- **MLP:** mạng hai lớp ẩn 512 và 256, dropout 0,3.
- **GRU:** đọc chuỗi tối đa 10 giao dịch gần nhất của cùng `uid`, 128 đơn vị ẩn.
- Không mô hình nào cân bằng lại lớp (không SMOTE, không trọng số lớp).

**Lời trình bày gợi ý.** "Nhóm em so năm mô hình từ đơn giản đến phức tạp: tuyến tính, hai mô hình cây, mạng nơ-ron, và mạng đọc chuỗi. Cần lưu ý trước một điều: chỉ LightGBM được tinh chỉnh, bốn mô hình kia dùng cấu hình cố định."

**Nguồn.** Notebook final mục 6 (bảng thiết bị, số cây, số đầu vào); `fraud-detection/configs/config.yaml`.

## Trang 6. Từ 431 cột thô đến 325 feature

Chi tiết cách tính từng feature: xem "Giải thích chi tiết A" ở cuối tài liệu.

**Ý chính.** Bỏ bớt cột `V` trùng thông tin, thêm 37 feature tự tạo, và giữ nguyên ô thiếu.

**Giải thích.**

- 325 = 92 cột thô ngoài nhóm `V` + 196 cột `V` giữ lại + 37 feature tự tạo.
- Lọc cột `V`: 339 cột `V` có nhiều cột gần trùng nhau. Duyệt theo thứ tự, bỏ cột có |r| > 0,9 với một cột đã giữ. Bỏ được 143 cột.
- 252 cột thiếu quá 20%, 12 cột thiếu quá 90%.
- Không điền ô thiếu khi đọc dữ liệu. Lý do là việc thiếu tự nó mang thông tin: nhóm không có thông tin thiết bị gian lận 2,1%, desktop 6,5%, mobile 10,2%.
- LightGBM tự xử lý ô thiếu. LR, MLP, GRU điền trung vị kèm cờ báo thiếu. Random Forest chỉ điền trung vị.

**Lời trình bày gợi ý.** "Từ 431 cột, nhóm em bỏ 143 cột V trùng thông tin và thêm 37 feature tự tạo, còn 325. Nhóm em không điền ô thiếu, vì giao dịch thiếu thông tin thiết bị có tỉ lệ gian lận thấp hơn hẳn: 2,1% so với 10,2% ở mobile. Điền bừa sẽ xóa mất tín hiệu này."

**Nguồn.** Notebook final mục 3.2 (tỉ lệ theo thiết bị), mục 3.4 (252 và 12 cột), mục 5 (325 = 288 + 5 + 19 + 13; giữ 196/339 cột `V`).

## Trang 7. 37 feature tự tạo trong bốn nhóm

Chi tiết công thức từng nhóm: xem "Giải thích chi tiết A" ở cuối tài liệu.

**Ý chính.** Mỗi nhóm feature xuất phát từ một quan sát cụ thể trong EDA.

**Giải thích.**

- **Thời gian (2):** giờ và thứ. Tỉ lệ gian lận theo giờ dao động từ 2,3% đến 10,6%.
- **Số tiền (3):** log số tiền, phần lẻ, số chữ số thập phân. Trung vị số tiền của hai lớp gần nhau (68,5 và 75,0 USD), nên số tiền thô không đủ để phân biệt.
- **Tần suất (13):** giá trị này xuất hiện bao nhiêu phần trăm trong train. Cho mô hình biết thẻ, địa chỉ, email, thiết bị này quen hay lạ.
- **Lịch sử (19):** tính từ các giao dịch trước của cùng khóa: đã có bao nhiêu giao dịch, cách giao dịch trước bao lâu, số tiền lần này so với trung bình các lần trước. Tỉ lệ gian lận tăng từ 2,6% ở lần đầu lên 6,4% khi khách đã có trên 10 giao dịch.
- **Khóa `uid`:** `card1` + `addr1` + (ngày giao dịch − `D1`). `D1` là số ngày từ khi mở thẻ, nên hiệu này xấp xỉ ngày mở thẻ, cố định cho một khách. `uid` chỉ dùng để gom nhóm, không đưa vào mô hình.

**Lời trình bày gợi ý.** "37 feature chia bốn nhóm. Quan trọng nhất là nhóm lịch sử: vì dữ liệu không có mã khách hàng, nhóm em ghép khóa uid từ số thẻ, địa chỉ và ngày mở thẻ, rồi tính xem khách này trước đó đã giao dịch bao nhiêu lần, số tiền lần này có bất thường so với các lần trước không."

**Nguồn.** Notebook final mục 3.5 (theo giờ), mục 3.3 (trung vị số tiền), mục 5 (bảng 2,6% đến 6,4%); code ở `fraud-detection/src/fraud/features/builder.py` và `history.py`.

## Trang 8. Chống rò rỉ, và feature nào có ích

**Ý chính.** Feature được tính sao cho không nhìn tương lai; nhóm lịch sử là nhóm tự tạo có ích nhất.

**Giải thích.**

- **Không rò rỉ:** bảng tần suất và danh sách cột `V` chỉ học trên 70% train. Feature lịch sử chỉ nhìn giao dịch xảy ra trước; giao dịch cùng thời điểm không thấy nhau; không dùng nhãn.
- **Không lệch giữa train và phục vụ:** `FeatureBuilder` đã fit được đóng gói chung với mô hình. Đã kiểm tra chấm một dòng đơn lẻ cho đúng feature như chấm trong một lô.
- **SHAP:** đo mỗi feature đóng góp bao nhiêu vào điểm của mô hình, tính trên 1.000 giao dịch test.
- Top 10 có hai feature tự tạo: `fe_card1_days_since_first` (hạng 2) và `fe_card1_amt_mean_prev` (hạng 6).
- Tỉ trọng: cột thô ngoài `V` 49%, cột `V` 21%, lịch sử 17%, tần suất 8%, thời gian và số tiền 4%.
- 19 feature lịch sử chỉ là 6% số cột nhưng góp 17% tổng |SHAP|.

**Lời trình bày gợi ý.** "Với feature lịch sử, câu hỏi đầu tiên là có rò rỉ không. Mỗi giao dịch chỉ nhìn các giao dịch trước nó và không dùng nhãn. Về hiệu quả: 19 feature lịch sử chỉ chiếm 6% số cột nhưng đóng góp 17% theo SHAP. SHAP chỉ cho biết mô hình dựa vào đâu, không phải nguyên nhân gây gian lận."

**Nguồn.** Notebook final mục 5 (kiểm tra một dòng và một lô), mục 9.2 (bảng tỉ trọng, biểu đồ 15 feature đứng đầu).

## Trang 9. Setup: chia 70/10/20 theo thời gian

**Ý chính.** Chia theo thời gian, không xáo trộn; test chỉ dùng để báo cáo.

**Giải thích.**

- Train 413.378 giao dịch (3,52% gian lận), validation 59.053 (3,49%), test 118.109 (3,44%).
- Chia theo thời gian vì tỉ lệ gian lận theo tuần trôi từ 1,85% đến 5,06%. Chia ngẫu nhiên sẽ cho cùng một thẻ rơi vào cả train lẫn test, làm kết quả cao giả.
- Validation dùng chung cho ba việc: dừng sớm, chọn mô hình, chọn ngưỡng. Vì vậy số trên validation lạc quan; chỉ test là công bằng.
- Cổng kiểm định: PR-AUC ≥ 0,40; ROC-AUC ≥ 0,85; độ trễ p95 ≤ 100 ms.
- Cấu hình LightGBM: learning rate 0,03; 255 lá; tối đa 5.000 cây; dừng sớm sau 100 vòng, dừng ở 3.331 cây.

**Lời trình bày gợi ý.** "Nhóm em chia theo thời gian: 70% đầu để train, 10% kế để validation, 20% cuối để test. Không chia ngẫu nhiên vì trong thực tế mô hình luôn dự đoán tương lai từ quá khứ. Tập test chỉ dùng một lần để báo cáo."

**Nguồn.** Notebook final mục 4 (bảng chia), mục 3.5 (1,85% đến 5,06%), mục 6 (3.331 cây); `fraud-detection/configs/config.yaml`.

## Trang 10. LightGBM dẫn đầu cả sáu metric trên test

**Ý chính.** Kết quả chính của mô hình final: LightGBM đạt PR-AUC 0,571 và ROC-AUC 0,910.

**Giải thích.**

- Thứ tự PR-AUC: LightGBM 0,571; MLP 0,469; Random Forest 0,464; LR 0,445; GRU 0,438. Mức ngẫu nhiên là 0,034.
- Precision, Recall, F1 tính tại ngưỡng cho F1 cao nhất trên validation, chọn riêng cho từng mô hình rồi áp nguyên cho test.
- Recall @ FPR 1%: bắt được bao nhiêu phần trăm gian lận khi chỉ chấp nhận báo nhầm 1% giao dịch hợp lệ. LightGBM bắt được 48,4%.
- LightGBM hơn mô hình thứ hai khoảng 0,10 PR-AUC. Khoảng cách này gồm cả phần của việc tinh chỉnh, nên không chứng minh bốn thuật toán kia kém hơn chừng đó.
- Bản trước của đồ án (54 feature) đạt PR-AUC 0,479 với LightGBM, theo README của bản đó.

**Lời trình bày gợi ý.** "Đây là bảng kết quả chính. LightGBM đứng đầu cả sáu metric, PR-AUC 0,571, gấp khoảng 16 lần mức ngẫu nhiên. Tại mức báo nhầm 1%, mô hình bắt được 48% số ca gian lận. Nhóm em nói rõ một giới hạn: chỉ LightGBM được tinh chỉnh, nên khoảng cách 0,10 có lợi cho LightGBM."

**Nguồn.** Notebook final mục 7.1 (bảng năm mô hình, cả 30 ô). Một lần train, phiên bản `20261222-170205-ece4f2`. Con số 0,479: `fraud-detection/README.md` và notebook final mục 7.1.

## Trang 11. Feature engineering thêm 0,027 PR-AUC cho LightGBM

**Ý chính.** Feature tự tạo giúp rõ hai mô hình cây; ba mô hình còn lại chưa kết luận được.

**Giải thích.**

- Cùng năm mô hình, cùng cách chia, chỉ khác bộ feature: 431 cột gốc so với 325 feature.
- LightGBM 0,544 lên 0,571 (+0,027). Random Forest 0,440 lên 0,464 (+0,024). LR 0,442 lên 0,445 (+0,003).
- LightGBM dùng cùng một cấu hình ở cả hai cột, nên +0,027 không đến từ việc tinh chỉnh.
- MLP và GRU train trên GPU của Mac (MPS) nên mỗi lần train ra số hơi khác, dù cùng seed. Slide ghi khoảng giữa các lần train: hai lần với 431 cột gốc, bốn lần với 325 feature. Khoảng dao động này lớn hơn chênh lệch giữa hai bộ feature.
- Ngay trên 431 cột gốc LightGBM đã đứng đầu (0,544), nên thứ hạng mô hình không phụ thuộc vào feature engineering.

**Lời trình bày gợi ý.** "Để biết 37 feature có tác dụng không, nhóm em chạy cùng năm mô hình trên 431 cột gốc. LightGBM tăng 0,027, Random Forest tăng 0,024. Với MLP và GRU, mỗi lần train lại cho số khác nhau nhiều hơn cả chênh lệch giữa hai bộ feature, nên nhóm em không kết luận."

**Nguồn.**

- Cột 431 cột gốc, LR, Random Forest, LightGBM: `1-ma-tran-mo-hinh/notebooks/13_matrix_cpu.ipynb`, dòng `raw431`.
- Cột 431 cột gốc, MLP và GRU: `1-ma-tran-mo-hinh/notebooks/13_matrix_dl.ipynb` (0,461 và 0,435) và lượt chạy script trước đó trong `1-ma-tran-mo-hinh/ket-qua/results_13_dl.csv` (0,453 và 0,432).
- Cột 325 feature: notebook final mục 7.1 (MLP 0,469; GRU 0,438); đầu dưới của khoảng từ `13_matrix_dl.ipynb`, dòng `combo4_330` (MLP 0,461; GRU 0,378).
- Ba mô hình lặp lại được cho cùng số ở hai nguồn: `13_matrix_cpu.ipynb` trên 325 feature cũng ra 0,445; 0,464; 0,571.

## Trang 12. Kiến trúc TAT-CTGAN

**Ý chính.** Bài báo đề xuất hai stage: CTGAN sinh gian lận giả để cân bằng lớp, rồi Transformer đọc chuỗi giao dịch của từng thẻ.

**Giải thích.**

- **Stage 1, CTGAN:** một GAN cho dữ liệu dạng bảng. Generator sinh giao dịch gian lận giả, discriminator phân biệt giả với thật. Mạng 256–256, train kiểu WGAN-GP, 300 epoch. Mẫu giả được trộn vào train để nâng tỉ lệ gian lận từ 3,50% lên 40%.
- **Stage 2, Time-Aware Transformer:** encoder 4 lớp, 8 head, `d_model` 256. Mỗi thẻ là một chuỗi giao dịch. Điểm "time-aware" là thêm embedding cho khoảng thời gian giữa hai giao dịch liền nhau, chia ngưỡng từ 1 giờ đến 1 năm.
- Đầu ra là xác suất chuỗi có gian lận, tức một điểm cho cả thẻ, không phải cho từng giao dịch.

**Lời trình bày gợi ý.** "Theo yêu cầu của thầy, nhóm em tái lập bài báo TAT-CTGAN. Ý tưởng gồm hai bước: dùng CTGAN sinh thêm giao dịch gian lận giả để cân bằng dữ liệu, sau đó dùng Transformer đọc cả chuỗi giao dịch của một thẻ, có tính đến khoảng thời gian giữa các giao dịch."

**Nguồn.** Không có notebook. Cấu hình ở `2-full-pipeline/code-da-va/configs/default.yaml`. Tỉ lệ 40% và số mẫu giả in trong `02b_ctgan_can_bang.ipynb`. Hình lấy từ Hình 1 của bài báo.

## Trang 13. Bài báo chấm theo thẻ

**Ý chính.** Bài báo chấm theo chuỗi, mỗi thẻ một nhãn. Đây là bài toán khác với chấm từng giao dịch của mô hình final.

**Giải thích.**

- Bốn bước dựng chuỗi theo code phụ lục: ghép khóa thẻ từ `card1` đến `card6`; chia giao dịch 70/10/20 theo thời gian; mỗi thẻ một chuỗi, giữ 50 giao dịch cuối, bỏ thẻ dưới 3 giao dịch; nhãn chuỗi là 1 nếu có ít nhất một giao dịch gian lận.
- Kết quả: 7.647 chuỗi train, 2.336 validation, 3.635 test.
- Tỉ lệ dương đổi từ 3,44% (theo giao dịch) lên 14,7% (theo chuỗi), vì một thẻ chỉ cần một giao dịch gian lận là thành dương.
- Cách chấm này không giống chạy thật: mỗi thẻ chỉ có một điểm, tính sau khi đã có cả chuỗi.
- Bài báo ghi 89.432 chuỗi với 10% dương. Code phụ lục chỉ sinh 13.618 chuỗi. Nhóm thử 2.047 cấu hình dựng chuỗi, không cấu hình nào khớp đủ bộ số của bài.

**Lời trình bày gợi ý.** "Trước khi xem kết quả cần hiểu bài báo chấm cái gì. Bài báo không chấm từng giao dịch mà chấm cả thẻ: thẻ A có một giao dịch gian lận thì cả chuỗi mang nhãn 1. Vì vậy số của phần này không so trực tiếp với mô hình final được. Ngoài ra bài báo ghi 89 nghìn chuỗi, trong khi code của chính bài báo chỉ sinh 13 nghìn."

**Nguồn.**

- Số chuỗi từng phần, 14,7%, 13.618: `01_data_check.ipynb`.
- 2.047 cấu hình: `01b_truy_nguon_89432.ipynb`, bảng đầy đủ ở `3-dieu-chinh-sau-full-pipeline/reports/01b_truy_nguon_89432.csv`.
- Số giao dịch từng phần: `2-full-pipeline/logs/pipeline.log`.

## Trang 14. Chạy full pipeline của tác giả

**Ý chính.** Chạy nguyên code của tác giả, TAT-CTGAN đạt ROC-AUC 0,658, thấp nhất trong 9 mô hình và cách xa 0,982 bài ghi.

**Giải thích.**

- Bảng có hai nhóm, chấm trên hai tập khác nhau nên không so chéo được: năm mô hình chấm từng giao dịch (118.109 giao dịch) và bốn mô hình chấm theo chuỗi (3.635 chuỗi).
- Mỗi mô hình có cột "đo" (nhóm chạy được) và cột "bài" (bài báo ghi). Mọi mô hình đều đo thấp hơn bài ghi.
- Trong nhóm chuỗi, thứ hạng ngược với bài: GRU 0,875 và LSTM 0,870 cao nhất; Transformer 0,752; TAT-CTGAN 0,658.
- Code không chạy được nguyên trạng, phải vá 6 lỗi (thiếu gói, tham số thư viện đã bỏ, lời gọi thiếu đối số).
- Mới xong 1 trên 5 seed. LR chạm trần số vòng lặp mà chưa hội tụ, nên số của LR không đáng tin.

**Lời trình bày gợi ý.** "Nhóm em chạy nguyên script của tác giả, không tinh chỉnh gì, chỉ vá 6 lỗi khiến code không chạy được. Mô hình đề xuất TAT-CTGAN đạt 0,658, thấp nhất bảng, trong khi bài ghi 0,982. Thứ hạng cũng ngược: GRU và LSTM đơn giản hơn lại cao hơn."

**Nguồn.** Không có notebook. Cả 18 ô cột "đo" từ `2-full-pipeline/ket-qua/per_seed_results_seed42.json`; log ở `2-full-pipeline/logs/`; code đã vá ở `2-full-pipeline/code-da-va/`. Cột "bài" chép từ bài báo, đối chiếu được ở mục 2.5 của `submission/BAO-CAO.md`.

## Trang 15. Pipeline: từ CSV đến API

**Ý chính.** Một lệnh chạy hết từ dữ liệu đến mô hình; mô hình chỉ được phục vụ khi qua cổng kiểm định.

**Giải thích.**

- Hàng trên là huấn luyện: đọc CSV, kiểm tra chất lượng dữ liệu, tạo 325 feature, train năm mô hình và ghi vào MLflow, rồi qua cổng kiểm định.
- Hàng dưới là phục vụ: FastAPI nhận giao dịch mới, Prometheus thu metric, Grafana hiển thị và cảnh báo.
- Mô hình thắng được đóng gói chung với `FeatureBuilder` đã fit thành một file, nên train và API dùng chung một code feature.
- Trượt cổng thì lệnh train báo lỗi, mô hình vào `artifacts/rejected` và không ghi đè mô hình đang phục vụ.
- API trả về xác suất và một trong ba quyết định: APPROVE, REVIEW, BLOCK.

**Lời trình bày gợi ý.** "Về MLOps, toàn bộ hàng trên chạy bằng một lệnh. Điểm nhóm em muốn nhấn là cổng kiểm định: mô hình mới phải đạt PR-AUC từ 0,40, ROC-AUC từ 0,85 và độ trễ p95 dưới 100 mili giây thì mới thay được mô hình đang chạy."

**Nguồn.** Notebook final mục 6 (cổng kiểm định đạt cả ba); `fraud-detection/src/fraud/models/train.py`; `fraud-detection/configs/config.yaml`; 10 luật cảnh báo ở `fraud-detection/monitoring/prometheus/alert_rules.yml`.

## Trang 16. Thành phần MLOps

**Ý chính.** Liệt kê các thành phần đã làm, và nói rõ phần nào đã đo, phần nào chưa kiểm chứng.

**Giải thích.**

- **Đã đo:** mô hình đang lưu qua cả ba cổng (PR-AUC 0,571; ROC-AUC 0,910; p95 5,1 ms). `/feedback` nhận nhãn xác nhận để tính recall khi đang chạy.
- **Chưa kiểm chứng:** Docker image chưa build thử; workflow CI chưa kích hoạt; chưa có feature store; chưa tự train lại.
- **Điểm yếu cần nói thẳng:** API chưa tự tính lịch sử thẻ. Bên gọi phải gửi kèm 19 trường lịch sử. Thiếu thì PR-AUC test còn 0,507 và API không báo lỗi.
- Responsible AI: đo chênh lệch FPR, TPR theo sáu thuộc tính đại diện, vì IEEE-CIS không có thuộc tính được bảo vệ.

**Lời trình bày gợi ý.** "Bảng bên trái là các thành phần. Bên phải nhóm em tách rõ cái đã đo và cái chưa kiểm chứng. Hạn chế lớn nhất là API chưa tự tính được lịch sử thẻ, nên muốn chạy thật cần thêm một kho lưu lịch sử cập nhật theo từng giao dịch."

**Nguồn.**

- 0,507 khi thiếu lịch sử thẻ: notebook final mục 10.
- Độ trễ: notebook final mục 7.3 in p95 5,0 ms khi đo lại. Con số 5,1 ms trên slide là số lúc train, lưu trong `metadata.json`, file này không có trong `main`.
- Endpoint: `fraud-detection/src/fraud/serving/app.py`. Bốn nhóm test: `fraud-detection/tests/`.

## Trang 17. Kết luận

**Ý chính.** Bốn kết luận, hai về mô hình final, một về ngưỡng quyết định, một về tái lập.

**Giải thích.**

- LightGBM trên 325 feature: PR-AUC 0,571 và ROC-AUC 0,910 trên test, dẫn đầu cả sáu metric.
- Trong 37 feature tự tạo, nhóm lịch sử có ích nhất: 19 feature góp 17% tổng |SHAP|.
- Hai ngưỡng REVIEW và BLOCK giảm 65,9% chi phí kỳ vọng so với không dùng mô hình. REVIEW bắt 80,3% ca gian lận khi gắn cờ 14,6% giao dịch. Con số chi phí dựa trên giả định 5 USD mỗi lần kiểm tra thủ công. Slide chi tiết về hai ngưỡng đang ẩn, nên phần này chỉ xuất hiện ở kết luận.
- Không tái lập được TAT-CTGAN: nguyên trạng 0,658, sau điều chỉnh 0,846–0,899, bài ghi 0,982. Mọi cách đánh giá sạch đã thử không vượt 0,912.

**Lời trình bày gợi ý.** "Tóm lại có bốn điểm. Mô hình final là LightGBM, PR-AUC 0,571. Feature lịch sử thẻ là nhóm tự tạo có ích nhất. Với hai ngưỡng quyết định, chi phí kỳ vọng giảm khoảng 66%. Và nhóm em không tái lập được con số của bài báo: cao nhất đạt 0,899 so với 0,982."

**Nguồn.**

- 0,571; 0,910: notebook final mục 7.1.
- 17% và hạng 2: notebook final mục 9.2.
- 65,9%; 80,3%; 14,6%: notebook final mục 7.2.
- 0,658: `2-full-pipeline/ket-qua/per_seed_results_seed42.json`.
- 0,846–0,899 và 0,912: `03c_stage2_chuan_hoa.ipynb`, `03g_stage2_khong_ctgan.ipynb`, `03b_xgb_chan_doan.ipynb`.

## Trang 18. Giới hạn

**Ý chính.** Nêu thẳng những gì kết quả chưa chứng minh được.

**Giải thích.**

- Chỉ LightGBM được tinh chỉnh, nên bảng so sánh có lợi cho LightGBM.
- MLP và GRU dao động giữa các lần train: PR-AUC test của GRU từ 0,378 đến 0,438.
- Validation dùng chung cho ba việc, nên PR-AUC 0,719 trên validation là lạc quan. Precision của ngưỡng BLOCK giảm từ 90% trên validation xuống 81,2% trên test.
- API chưa tự tính lịch sử thẻ; thiếu 19 trường này PR-AUC còn 0,507. Drift của nhóm feature này chưa được giám sát dù trôi mạnh nhất.
- Công bằng: cả sáu thuộc tính đại diện vượt ngưỡng quy ước; tỉ số FPR giữa các nhóm từ 2,1 đến 3,2 tại ngưỡng REVIEW.
- Mọi kết quả mới chạy 1 seed.
- Mức 0,95–0,99 của bài báo chỉ xuất hiện khi test chia sẻ thông tin với train. Đây là cơ chế khả dĩ, chưa phải bằng chứng về quy trình tác giả đã dùng.

**Lời trình bày gợi ý.** "Nhóm em nêu rõ các giới hạn. Kết quả mới chạy một seed. Bảng so sánh có lợi cho LightGBM vì chỉ nó được tinh chỉnh. Mô hình có chênh lệch giữa các nhóm người dùng, nên ngưỡng REVIEW chỉ nên chuyển giao dịch cho người kiểm tra, không tự động từ chối."

**Nguồn.**

- 0,438 và 0,719: notebook final mục 7.1 và mục 8. 0,378: `13_matrix_dl.ipynb`.
- 90% xuống 81,2%: notebook final mục 7.2.
- 0,507: notebook final mục 10. Drift nhóm lịch sử: notebook final mục 8.
- Tỉ số FPR 2,1 đến 3,2: notebook final mục 9.1.
- Mức 0,95–0,99: `3-dieu-chinh-sau-full-pipeline/diagnostics/t1_results.csv`, `t2a_results.csv`.

## Trang 19. Tài liệu tham khảo

**Ý chính.** Chín tài liệu: bộ dữ liệu [1], bài báo được tái lập [2], và các phương pháp đã dùng [3]–[9].

**Lời trình bày gợi ý.** Không cần đọc. Nếu được hỏi: bài báo được tái lập là [2], Chen và cộng sự, tạp chí *Mathematics* 2026.

**Nguồn.** Không có số liệu.

## Trang 20. Phụ lục: điều chỉnh sau full pipeline

**Ý chính.** Sửa từng điểm của Stage 2 thì ROC-AUC tăng từ 0,679 lên 0,899, nhưng vẫn dưới 0,982 và không hơn XGBoost.

**Giải thích.**

- `03a`: code tác giả nguyên trạng, làm điểm xuất phát: 0,679.
- `03c`: bỏ khóa thẻ khỏi đầu vào và chuẩn hóa z-score: 0,846. Đây là bước tăng lớn nhất. Hai thay đổi làm cùng lúc nên chưa tách được đóng góp riêng.
- `03h`: như `03c`, thay CTGAN của tác giả bằng thư viện `ctgan`: 0,850.
- `03g`: như `03c`, không trộn mẫu CTGAN: 0,899. Tức bỏ hẳn mẫu giả lại cho kết quả tốt nhất, ngược kết luận của bài báo.
- `03b`: đối chứng, XGBoost trên cùng chuỗi, không CTGAN: 0,912.
- Sau mọi điều chỉnh, Transformer vẫn cách số bài ghi 0,083 (0,982 − 0,899).
- Cùng cấu hình nguyên trạng, full pipeline cho 0,658 còn notebook `03a` cho 0,679. Chênh lệch này chưa giải thích được.

**Lời trình bày gợi ý.** Dùng khi được hỏi "đã thử sửa gì chưa". "Nhóm em thử ba hướng. Chuẩn hóa đầu vào và bỏ khóa thẻ giúp nhiều nhất, từ 0,679 lên 0,846. Bỏ hẳn mẫu giả của CTGAN lại cho kết quả tốt nhất, 0,899. Nhưng một XGBoost đơn giản trên cùng dữ liệu đã đạt 0,912."

**Nguồn.**

| Lượt | Notebook |
|---|---|
| `03a` | `03a_stage2_thu.ipynb` |
| `03c` | `03c_stage2_chuan_hoa.ipynb` |
| `03h` | `03h_stage2_ctgan_thu_vien.ipynb` |
| `03g` | `03g_stage2_khong_ctgan.ipynb` |
| `03b` | `03b_xgb_chan_doan.ipynb` |

File kết quả kèm theo ở `3-dieu-chinh-sau-full-pipeline/ket-qua/` (`stage2_ctgan_lib/comparison.csv`, `stage2_no_ctgan/results.json`). Số chuỗi và 534 chuỗi gian lận: `01_data_check.ipynb`.

## Trang 21. Phụ lục: Stage 1, mẫu giả của CTGAN

**Ý chính.** Mẫu giả do CTGAN sinh ra bị phân biệt với mẫu thật gần như tuyệt đối, nên trộn vào không giúp được mô hình.

**Giải thích.**

- Phép thử: train một bộ phân loại để phân biệt giao dịch giả với giao dịch thật. Độ chính xác gần 0,5 nghĩa là giả giống thật. Bài ghi 0,547. Đo được 1,000 với code tác giả và 0,977–1,000 với thư viện `ctgan`.
- Độ phủ tổ hợp phân loại: bài ghi 0,892; đo được 0,000 và 0,090. Mẫu giả hầu như không tái hiện các tổ hợp giá trị có trong dữ liệu thật.
- 100% dòng giả có giá trị âm ở những cột không bao giờ âm.
- Stage 1 sinh 251.355 giao dịch gian lận giả.
- Môi trường: Apple M3 (MPS), 1 seed. Bài báo dùng A100, 5 seed.

**Lời trình bày gợi ý.** Dùng khi được hỏi "vì sao bỏ CTGAN lại tốt hơn". "Vì mẫu giả quá khác mẫu thật. Một bộ phân loại đơn giản phân biệt được giả với thật ở độ chính xác 100%, trong khi bài ghi 54,7%. Mô hình Stage 2 có thể chỉ học cách nhận ra mẫu giả thay vì học gian lận."

**Nguồn.**

- Code tác giả: `02b_ctgan_can_bang.ipynb`.
- Thư viện `ctgan`: `02c_ctgan_thu_vien.ipynb`.
- Bảng tổng hợp: `3-dieu-chinh-sau-full-pipeline/ket-qua/ctgan_lib_e300/quality.csv`.
- Số chuỗi và 2.047 cấu hình: `01_data_check.ipynb`, `01b_truy_nguon_89432.ipynb`.

## Trang 22. Phụ lục: mức điểm của bài chỉ xuất hiện khi test chia sẻ thông tin với train

**Ý chính.** Hai phép thử cố tình đánh giá sai cho thấy ROC-AUC 0,95–0,99 xuất hiện khi có rò rỉ.

**Giải thích.**

- **T1:** chèn mẫu CTGAN vào cả validation và test với tỉ lệ 40%. ROC-AUC lên 0,989–0,999. Lý do: mẫu giả rất dễ nhận ra (trang 21), nên test có mẫu giả thì điểm cao giả.
- **T2a, cách 1:** dựng chuỗi bằng cửa sổ trượt chồng lấn rồi chia ngẫu nhiên theo chuỗi. ROC-AUC 0,954. Lý do: cùng một giao dịch nằm trong cả chuỗi train lẫn chuỗi test.
- **Hai cách chia sạch trên cùng chuỗi:** chia theo thời gian trước rồi mới dựng chuỗi cho 0,890; chia theo thẻ, không chung thẻ, cho 0,811.
- Hai phép thử này không phải kết quả tái lập. Kết luận dừng ở mức cơ chế khả dĩ, không khẳng định tác giả đã làm như vậy.

**Lời trình bày gợi ý.** Dùng khi được hỏi "vậy bài báo lấy 0,982 từ đâu". "Nhóm em không biết chắc. Nhóm em chỉ thử ngược lại: cố tình đánh giá sai theo hai cách thì điểm lên đúng mức bài báo ghi. Còn khi đánh giá sạch thì điểm rơi về khoảng 0,81 đến 0,89. Đây là một cách giải thích khả dĩ, nhóm em không khẳng định tác giả đã làm vậy."

**Nguồn.** Không có notebook.

- T1: `3-dieu-chinh-sau-full-pipeline/diagnostics/t1_inject_test.py`, kết quả ở `t1_results.csv` (các dòng tỉ lệ 0,4: 0,9994; 0,9962; 0,9894).
- T2a: `3-dieu-chinh-sau-full-pipeline/diagnostics/t2a_sliding_split.py`, kết quả ở `t2a_results.csv` (cách 1: 0,954; cách 3: 0,811; cách 4: 0,890).

---

## Giải thích chi tiết A. Feature

Phần này bổ sung cho trang 6, 7, 8. Nội dung đọc từ code trong `fraud-detection/src/fraud/features/builder.py` và `history.py`.

### A.1 Từ 431 cột thô xuống 288 cột thô

- **Giữ nguyên 92 cột ngoài nhóm `V`:** số tiền, `ProductCD`, `card1`–`card6`, `addr`, `dist`, email, `C1`–`C14`, `D1`–`D15`, `M1`–`M9`, và các cột identity (`id_*`, `DeviceType`, `DeviceInfo`).
- **Lọc 339 cột `V` còn 196:**
    - Lấy mẫu 100.000 dòng train, tính ma trận tương quan giữa các cột `V`.
    - Duyệt lần lượt `V1`, `V2`, …: giữ cột đầu tiên; cột sau chỉ được giữ nếu |r| với mọi cột đã giữ đều ≤ 0,9.
    - Kết quả bỏ 143 cột. Đây là lọc tham lam theo thứ tự, không dùng nhãn.
- **31 cột phân loại** (chuỗi như `ProductCD`, `card4`, email, `DeviceInfo`): đổi thành mã số nguyên theo thứ tự xuất hiện trong train. Giá trị chưa từng thấy trong train hoặc ô thiếu thành NaN.
- **Ô thiếu giữ nguyên là NaN.** Bước tạo feature không điền gì; việc điền, nếu cần, thuộc về từng mô hình (phần B).

### A.2 Nhóm thời gian (2 feature)

`TransactionDT` là số giây tính từ một mốc ẩn.

| Feature | Công thức | Ý nghĩa |
|---|---|---|
| `fe_hour` | (DT ÷ 3600) mod 24 | Giờ trong ngày, 0–23 |
| `fe_dow` | (DT ÷ 86400) mod 7 | Thứ trong tuần, 0–6 |

Vì mốc thời gian ẩn nên giờ 0 chưa chắc là nửa đêm theo giờ địa phương; mô hình chỉ cần chu kỳ lặp lại. Lý do có nhóm này: tỉ lệ gian lận theo giờ dao động từ 2,3% đến 10,6%.

### A.3 Nhóm số tiền (3 feature)

| Feature | Công thức | Ý nghĩa |
|---|---|---|
| `fe_amt_log` | log(1 + số tiền) | Nén đuôi dài: số tiền từ 0,25 đến gần 32.000 USD |
| `fe_amt_cents` | số tiền − phần nguyên | Phần lẻ, ví dụ 47,95 cho 0,95 |
| `fe_amt_decimals` | số chữ số thập phân, 0 đến 3 | 50 cho 0; 47,95 cho 2; 35,044 cho 3 |

`fe_amt_decimals` có ích vì số tiền quy đổi từ ngoại tệ thường có ba chữ số thập phân, tức gián tiếp cho biết giao dịch có phải ngoại tệ không. Lý do có nhóm này: trung vị số tiền của hai lớp gần nhau (68,5 và 75,0 USD), nên số tiền thô không tách được.

### A.4 Nhóm tần suất (13 feature)

- **Công thức:** `fe_freq_X` = số dòng train mang giá trị đó của cột X, chia cho tổng số dòng train.
- **13 cột được tính:** `card1`, `card2`, `card3`, `card5`, `addr1`, `addr2`, `dist1`, `P_emaildomain`, `R_emaildomain`, `DeviceInfo`, `id_30`, `id_31`, `id_33`.
- **Giá trị đặc biệt:** giá trị chưa từng thấy trong train cho 0; ô thiếu cho NaN.
- **Ý nghĩa:** cho mô hình biết thẻ, địa chỉ, email, thiết bị này phổ biến hay hiếm. Mã `card1 = 13926` tự nó không có nghĩa, nhưng "mã này chiếm 0,001% số giao dịch" thì có.
- **Chống rò rỉ:** bảng tần suất chỉ đếm trên 70% train, rồi áp cho validation và test.

### A.5 Nhóm lịch sử (19 feature)

**Hai khóa gom nhóm:**

- **`card1`:** mã thẻ thô, một mã có thể gồm nhiều khách.
- **`uid`:** `card1` + `addr1` + (ngày giao dịch − `D1`). `D1` là số ngày từ khi thẻ được dùng lần đầu, nên hiệu này là một hằng số cho mỗi khách. `uid` xấp xỉ một khách hàng. Dòng thiếu `card1` hoặc `D1` thì không có `uid` và không có lịch sử.

**Năm thống kê tính cho cả hai khóa** (10 feature):

| Hậu tố | Cách tính | Ý nghĩa |
|---|---|---|
| `cnt_prev` | số giao dịch trước đó của cùng khóa | Khách mới hay khách quen |
| `dt_since_prev` | số giờ từ giao dịch liền trước | Giao dịch dồn dập hay thưa |
| `amt_mean_prev` | trung bình số tiền các giao dịch trước | Mức chi quen thuộc |
| `amt_ratio_prev` | số tiền lần này ÷ trung bình trên | Lần này có bất thường so với thói quen không |
| `days_since_first` | số ngày từ lần đầu thấy khóa này | Thẻ đã hoạt động bao lâu |

**Số giá trị khác nhau đã thấy** (`nuniq_prev_*`, 9 feature): trước giao dịch này, khóa đó đã dùng bao nhiêu email, thiết bị, khoảng cách khác nhau.

- Với `uid` (4 feature): `P_emaildomain`, `R_emaildomain`, `DeviceInfo`, `dist1`.
- Với `card1` (5 feature): bốn cột trên và `addr1`.

Tổng: `uid` có 5 + 4 = 9, `card1` có 5 + 5 = 10.

**Ba quy tắc chống rò rỉ, đều nằm trong code:**

- Mỗi dòng chỉ cộng các dòng có `TransactionDT` nhỏ hơn hẳn.
- Hai giao dịch cùng một giây không thấy nhau.
- Nhãn `isFraud` không được dùng ở bất kỳ feature nào.

Nhờ ba quy tắc này, nhóm lịch sử được tính một lần trên cả bảng đã sắp theo thời gian mà không rò rỉ từ test về train.

## Giải thích chi tiết B. Cấu hình năm mô hình

Phần này bổ sung cho trang 5 và 9. Nội dung đọc từ `fraud-detection/configs/config.yaml` và code trong `fraud-detection/src/fraud/models/` (`classical.py`, `deep.py`, `preprocess.py`). Các con số "thực tế" lấy từ notebook final mục 6.

Điểm chung: cùng 325 feature, cùng train 70%, seed 42, không trọng số lớp, không SMOTE. Khác nhau ở cách xử lý đầu vào và ở cấu hình.

### B.1 Tiền xử lý số dùng chung cho LR, MLP, GRU

LightGBM và Random Forest không cần bước này. Ba mô hình còn lại cần đầu vào dày và cùng thang đo, nên các cột số đi qua năm bước, đều fit trên train:

1. Cắt giá trị về khoảng phân vị 0,1%–99,9% để giảm ảnh hưởng ngoại lai.
2. Lấy log(1 + x) cho cột không âm và lệch mạnh (độ lệch > 3).
3. Điền trung vị vào ô thiếu.
4. Chuẩn hóa về trung bình 0, độ lệch chuẩn 1.
5. Thêm cờ báo thiếu (0/1). Các cột thiếu cùng lúc trên cùng các dòng dùng chung một cờ.

### B.2 LR (hồi quy logistic)

- **Cách học:** điểm là tổ hợp tuyến tính của đầu vào, đưa qua hàm sigmoid. Không tự học được tương tác giữa các cột.
- **Đầu vào:** cột số qua năm bước ở B.1. Cột phân loại có tối đa 30 giá trị thì one-hot; cột nhiều giá trị hơn thì thay bằng số lần xuất hiện trong train. Tổng 460 cột đầu vào.
- **Cấu hình:** `C = 1` (mức phạt L2 mặc định), tối đa 2.000 vòng lặp.
- **Thực tế:** hội tụ sau 164 vòng.

### B.3 Random Forest

- **Cách học:** nhiều cây quyết định train độc lập, mỗi cây trên một mẫu bootstrap; điểm là trung bình của các cây.
- **Đầu vào:** 325 feature, ô thiếu điền trung vị của train, không có cờ thiếu. Vì vậy mô hình này mất tín hiệu "thiếu".
- **Cấu hình:**
    - `n_estimators = 300`: 300 cây.
    - `min_samples_leaf = 5`: mỗi lá ít nhất 5 giao dịch, hạn chế học thuộc.
    - `max_features = sqrt`: mỗi lần chia chỉ xét khoảng 18 feature ngẫu nhiên (căn của 325), để các cây khác nhau.

### B.4 LightGBM

- **Cách học:** gradient boosting. Các cây được train nối tiếp, mỗi cây mới sửa phần sai của tổng các cây trước.
- **Đầu vào:** 325 feature, ô thiếu giữ nguyên NaN. Tại mỗi nút, LightGBM tự học nên đưa ô thiếu sang nhánh nào.
- **Cấu hình** (mô hình duy nhất được tinh chỉnh):

| Tham số | Giá trị | Tác dụng |
|---|---|---|
| `learning_rate` | 0,03 | Mỗi cây chỉ sửa một phần nhỏ; cần nhiều cây nhưng ổn định hơn |
| `num_leaves` | 255 | Mỗi cây tối đa 255 lá, tức cây khá phức tạp |
| `min_child_samples` | 100 | Mỗi lá ít nhất 100 giao dịch, để bù lại số lá lớn |
| `colsample_bytree` | 0,4 | Mỗi cây chỉ dùng 40% số feature, chọn ngẫu nhiên |
| `subsample` | 0,8 | Mỗi cây chỉ dùng 80% số dòng |
| `reg_lambda` | 1,0 | Phạt L2 trên giá trị lá |
| `n_estimators` | 5.000 | Trần số cây |
| Dừng sớm | 100 vòng | Dừng khi PR-AUC validation không tăng sau 100 cây liên tiếp |

- **Thực tế:** dừng ở 3.331 cây.

### B.5 MLP

- **Cách học:** mạng nơ-ron truyền thẳng, chấm từng giao dịch độc lập.
- **Đầu vào:** cột số qua năm bước ở B.1. 31 cột phân loại đi qua embedding: mỗi giá trị được học thành một vector 2 đến 16 chiều; giá trị xuất hiện dưới 5 lần trong train gộp chung một mã.
- **Kiến trúc:** đầu vào → lớp 512 → lớp 256 → 1 đầu ra. Sau mỗi lớp ẩn có BatchNorm, ReLU và dropout 0,3 (tắt ngẫu nhiên 30% nơ-ron khi train để chống học thuộc).
- **Thực tế:** 422.001 tham số; epoch tốt nhất là 12, dừng ở epoch 22.

### B.6 GRU

- **Cách học:** mạng hồi quy, đọc lần lượt các giao dịch của một khách và giữ một "trạng thái nhớ" 128 chiều.
- **Đầu vào:** với mỗi giao dịch, lấy chính nó và tối đa 9 giao dịch liền trước của cùng `uid`, xếp từ cũ đến mới (chuỗi dài 10). Khách có ít hơn 10 giao dịch thì đệm bên trái; phần đệm không làm đổi trạng thái.
- **Mỗi bước trong chuỗi:** biểu diễn của một giao dịch giống hệt MLP (cột số đã xử lý cộng embedding), thêm hai số: log số giờ từ giao dịch trước, và cờ báo không có giao dịch trước.
- **Kiến trúc:** mỗi bước qua một lớp tuyến tính 128 và ReLU → GRUCell 128 → lớp tuyến tính ra 1 điểm, lấy ở bước cuối.
- **Không dùng nhãn của các giao dịch trước** làm đầu vào.
- **Thực tế:** 184.817 tham số; epoch tốt nhất là 3, dừng ở epoch 13.

### B.7 Cách train chung của MLP và GRU

| Thiết lập | Giá trị |
|---|---|
| Bộ tối ưu | AdamW, learning rate 0,001, weight decay 0,00001 |
| Batch | 2.048 giao dịch |
| Hàm mất mát | Binary cross-entropy |
| Giảm learning rate | Nhân 0,5 khi PR-AUC validation không tăng sau 2 epoch |
| Dừng sớm | Sau 10 epoch không cải thiện, tối đa 100 epoch |
| Mô hình giữ lại | Trọng số của epoch có PR-AUC validation cao nhất |
| Thiết bị | GPU của Mac (MPS) |

Train trên MPS là lý do hai mô hình này không lặp lại từng bit giữa các lần train dù cùng seed.

### B.8 Ba điểm dễ bị hỏi

- **Cột phân loại trong LightGBM và Random Forest** được đưa vào dưới dạng mã số nguyên như một cột số thường, không khai báo là cột phân loại. Mã gán theo thứ tự xuất hiện nên thứ tự của mã không mang ý nghĩa.
- **Random Forest là mô hình duy nhất mất tín hiệu "thiếu"**, vì nó điền trung vị mà không có cờ thiếu. Đây có thể là một phần lý do nó kém LightGBM, nhưng nhóm chưa kiểm chứng riêng.
- **Bảng so sánh không công bằng về mức đầu tư:** chỉ LightGBM được tinh chỉnh, bốn mô hình kia dùng đúng một cấu hình cố định như trên.
