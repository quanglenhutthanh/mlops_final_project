# Báo cáo pilot 12b: thêm MLP và GRU vào so sánh giao thức của pilot 12 (1 seed)

Notebook: [`12b_dl_protocol.ipynb`](12b_dl_protocol.ipynb) (nguồn: [`12b_dl_protocol.py`](12b_dl_protocol.py)) · Log: [`results/12b_dl_protocol.log`](results/12b_dl_protocol.log) · Kết quả: [`results/results_12b.csv`](results/results_12b.csv) · Chạy ngày 14/12/2026 trên Mac (8 nhân, 16 GB, MPS), tổng **23,4 phút**

## Câu hỏi

Pilot 12 ([`12_report.md`](12_report.md)) cho thấy giao thức chuỗi của bài báo TAT-CTGAN (A10) đẩy AUC-PR của LR / LightGBM lên 0,747 / 0,788, trong khi giao thức đề tài (B, chấm mọi giao dịch, causal) chỉ được 0,402 / 0,461. Pilot này thêm hai mô hình DL trong **cùng** thiết kế:

1. DL thu hẹp hay nới rộng khoảng cách A10 − B?
2. GRU (đọc chuỗi giao dịch thô của thẻ) có hơn MLP / LightGBM ở B không?

## Thiết lập

- **Dữ liệu, khóa thẻ, 28 feature (k = 10), các tập A1 / A10 / B / B10, metric, `record`:** phần 1–4 chép nguyên từ `12_paper_protocol.py` (bản commit 42b400f; đã `diff`, giống hệt), cùng seed 42. Đã kiểm: 12 dòng log về split, số thẻ, số chuỗi và tỉ lệ dương của A1 / A10 từng split, kiểm nhãn "chuỗi có chứa fraud" **khớp từng ký tự** với `results/12_paper_protocol.log` đã commit. Ngưỡng chọn trên val của chính tập được chấm, như pilot 12.
- **MLP** (kiến trúc pilot 10): 24 cột số của 28 feature, xử lý như LR của pilot 12 (cắt quantile 0,1–99,9%, log1p cột không âm lệch, impute median, cờ thiếu, standardize; fit trên train của tập đang dùng) → 27 cột; 4 categorical (ProductCD, card4, card6, P_emaildomain) → embedding (mã của pilot 12 + 1, 0 = thiếu / chưa thấy; số mã 6 / 5 / 5 / 60). 512 → 256 → 1, BatchNorm, ReLU, dropout 0,3. 162.817 tham số.
- **GRU:** đầu vào là chuỗi **10 giao dịch gần nhất của thẻ, tới và gồm giao dịch cuối** (causal; thẻ có ít hơn 10 giao dịch tới nay được đệm trái + mask). Mỗi bước: log1p(TransactionAmt), log1p(giờ tới giao dịch trước của thẻ; thiếu với giao dịch đầu của thẻ), C1–C14, D1, dist1, xử lý như trên (C1–C14, dist1 được log1p thêm theo luật độ lệch), fit trên các giao dịch nằm trong chuỗi train của tập đang dùng → 21 cột số (18 + 3 cờ); 4 categorical → embedding như MLP. **Không** đưa nhãn của giao dịch trước vào. Kiến trúc: Linear 64 + ReLU mỗi bước → **GRUCell 1 lớp, hidden 128** (bước đệm giữ nguyên trạng thái: h ← m·h_mới + (1 − m)·h, h₀ = 0) → trạng thái sau giao dịch cuối → Linear 128→64, ReLU, dropout 0,2 → 1. 87.041 tham số. Nhãn = nhãn của giao dịch cuối, như pilot 12.
- **Huấn luyện chung** (như pilot 10): AdamW lr 1e-3, weight decay 1e-5, batch 2048, tối đa 40 epoch, giảm lr ×0,5 khi AUC-PR val không tăng 2 epoch, dừng sớm sau 5 epoch, giữ trọng số epoch tốt nhất. none / class weight (`pos_weight` của `BCEWithLogitsLoss` = âm / dương của train: 0,51 ở A1, 7,23 ở A10, 27,4 ở B). Train trên A1, A10, B; chấm thêm trên B và B10 như `EVAL_EXTRA` của pilot 12.
- Số LR / LightGBM lấy từ `results/results_12.csv` (seed 42, bản commit 42b400f).

## Kết quả (test, seed 42)

### AUC-PR theo giao thức (cột "none" trừ khi ghi khác)

| Mô hình | A10 → A10 | B → B | **A10 − B** | A10 → B | B → B10 | A10 → B10 | A1 → A1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LR | 0,747 | 0,402 | 0,345 | 0,198 | 0,557 | 0,358 | 0,966 |
| LightGBM | **0,788** | **0,461** | 0,327 | **0,232** | **0,616** | 0,389 | 0,977 |
| MLP | 0,786 | 0,445 | 0,341 | 0,214 | 0,604 | 0,378 | 0,977 |
| MLP weight | 0,780 | 0,450 | 0,330 | 0,191 | 0,612 | 0,353 | 0,976 |
| GRU | 0,785 | 0,384 | **0,401** | 0,190 | 0,550 | 0,343 | 0,974 |
| GRU weight | 0,779 | 0,331 | 0,448 | 0,201 | 0,517 | 0,346 | 0,975 |

### Chi tiết A10 và B của DL

| Train → chấm | Mô hình | val PR | **AUC-PR** | AUC-ROC | P | R | F1 | R @ FPR 1% | FPR @ R 90% | Epoch tốt nhất | Train (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A10 → A10 | MLP none | 0,789 | **0,786** | 0,936 | 0,83 | 0,61 | 0,71 | 0,58 | 0,23 | 19/24 | 29 |
| A10 → A10 | MLP weight | 0,783 | 0,780 | 0,935 | 0,81 | 0,61 | 0,70 | 0,58 | 0,23 | 24/29 | 32 |
| A10 → A10 | GRU none | 0,779 | **0,785** | 0,934 | 0,81 | 0,63 | 0,70 | 0,58 | 0,22 | 7/12 | 67 |
| A10 → A10 | GRU weight | 0,774 | 0,779 | 0,934 | 0,79 | 0,62 | 0,70 | 0,56 | 0,23 | 7/12 | 77 |
| B → B | MLP none | 0,573 | **0,445** | 0,869 | 0,47 | 0,43 | 0,45 | 0,39 | 0,43 | 37/40 | 181 |
| B → B | MLP weight | 0,548 | **0,450** | 0,869 | 0,54 | 0,40 | 0,46 | 0,39 | 0,42 | 37/40 | 203 |
| B → B | GRU none | 0,516 | **0,384** | 0,849 | 0,37 | 0,38 | 0,37 | 0,29 | 0,50 | 17/22 | 445 |
| B → B | GRU weight | 0,483 | 0,331 | 0,853 | 0,33 | 0,42 | 0,37 | 0,17 | 0,46 | 9/14 | 255 |

### Đối chiếu với Bảng 1 bài báo (AUC-PR / AUC-ROC)

| Nguồn | LR | Cây tăng cường | MLP | GRU |
|---|---|---|---|---|
| Bài báo (giao thức A, grid search, 5 seed) | + SMOTE 0,612 / 0,857 | XGB + SMOTE 0,741 / 0,912 | + SMOTE 0,671 / 0,874 | 0,783 / 0,928 |
| Pilot 12/12b A10 (giao thức A, 1 seed) | 0,747 / 0,920 | LGBM 0,788 / 0,939 | 0,786 / 0,936 | 0,785 / 0,934 |
| Pilot 12/12b B (giao thức đề tài, 1 seed) | 0,402 / 0,842 | LGBM 0,461 / 0,876 | 0,445–0,450 / 0,869 | 0,384 / 0,849 |

**Thời gian thật:** 23,4 phút cho cả script. Trên B: MLP ~5 s/epoch (181–203 s), GRU ~20 s/epoch (255–445 s); dự đoán test (118.108 giao dịch) ≤ 0,2 s với MLP, ~2 s với GRU. **Máy bị chia sẻ:** suốt lượt chạy, một session khác chạy pilot 12 với seed khác (LightGBM) và một tiến trình Python khác dùng ~280% CPU; load average ~16 trên 8 nhân. Thời gian trên vì vậy chậm hơn máy rảnh.

## Nhận xét

1. **Ở A10, bốn mô hình gần như bằng nhau.** MLP 0,786, GRU 0,785, LightGBM 0,788; chỉ LR thấp hơn (0,747). AUC-ROC 0,934–0,939. GRU của mình khớp GRU của bài báo (0,785 so với 0,783), còn MLP không SMOTE đã cao hơn MLP + SMOTE của bài báo (0,786 so với 0,671). Dưới giao thức A, trần ~0,79 do giao thức và feature quyết định, không do loại mô hình.
2. **DL không thu hẹp khoảng cách A10 − B; GRU còn nới rộng nó.** A10 − B: LightGBM 0,327, MLP 0,341, LR 0,345, GRU 0,401 (0,448 với class weight). Lý do: ở A10 mọi mô hình đều chạm cùng trần, còn ở B, nơi phải phân biệt fraud với giao dịch hợp lệ trong cùng thẻ, GRU yếu nhất. Mô hình học trên A10 rồi chấm trên B đều chỉ được 0,19–0,23, DL không khá hơn ML (MLP 0,214, GRU 0,190, LightGBM 0,232). Kết luận của pilot 12 (chênh lệch chủ yếu do giao thức) không đổi khi thêm DL.
3. **Ở B, GRU không hơn MLP hay LightGBM.** Thứ tự AUC-PR: LightGBM 0,461 > MLP 0,445–0,450 > LR 0,402 > GRU 0,384. GRU cũng thua ở AUC-ROC (0,849 so với 0,869–0,876), Recall @ FPR 1% (0,29 so với 0,39) và trên B10 (0,550 so với 0,604–0,616). MLP gần bằng LightGBM (−0,01 đến −0,016) trên 28 feature này. Nghĩa là đọc chuỗi 10 giao dịch thô không đem thêm gì so với các tổng hợp đơn giản trên cùng cửa sổ (mean/std/min/max số tiền, khoảng thời gian, tần suất), ít nhất với GRU nhỏ, không tinh chỉnh, 1 seed.
4. **GRU hội tụ sớm và dễ quá khớp.** Ở A10, GRU đạt đỉnh ở epoch 7 rồi val giảm; ở B, epoch 17 (none) và 9 (weight). Khoảng val − test ở B: GRU 0,13–0,15, MLP 0,10–0,13, LightGBM 0,12, nên một phần lý do GRU thấp có thể là ngưỡng/chọn epoch theo val không tổng quát sang test (val và test cách nhau về thời gian).
5. **Class weight:** với MLP gần như không đổi (±0,006 ở A10 và B), với GRU có hại ở B (0,384 → 0,331). Giống pilot 10 và 12: class weight không giúp AUC-PR.
6. **A1** (đúng chữ Algorithm 1, dương 43% ở test): mọi mô hình 0,974–0,977, chỉ phản ánh tỉ lệ dương. A1 → B của MLP rất thấp (0,110 none / 0,179 weight), thấp hơn cả LR (0,260): mô hình học trên tập 66% dương bị lệch nhiều hơn khi chấm thật.

**Kết luận:** thêm DL không đổi bức tranh của pilot 12. Dưới giao thức bài báo, MLP và GRU đạt ~0,785, ngang LightGBM và ngang GRU của bài báo; dưới giao thức đề tài, MLP 0,445–0,450 (gần LightGBM 0,461) và GRU chỉ 0,384. Khoảng A10 − B không hẹp lại với DL (0,34 với MLP) và rộng ra với GRU (0,40). Trên 28 feature kiểu bài báo, GRU không có lợi thế ở B.

## Giới hạn

- **1 seed** (42), MPS không tất định hoàn toàn nên chạy lại có thể lệch nhẹ; chưa đo độ dao động. Các chênh lệch dưới ~0,02 (MLP so với LightGBM ở A10 và B) chưa đủ để xếp hạng.
- **MLP trên B chạm trần 40 epoch** (epoch tốt nhất 37/40, val vẫn đang tăng chậm), nên số MLP ở B có thể hơi thấp so với nếu train lâu hơn.
- Không tinh chỉnh GRU: 1 lớp, hidden 128, chiếu 64, không thử 2 lớp, hidden 64, lr khác, dropout trên chuỗi, hay k > 10 (bài báo dùng chuỗi tới 50). GRU chỉ thấy 10 giao dịch như feature tổng hợp; với k dài hơn, GRU có thể có lợi hơn tổng hợp k = 10. Chưa thử.
- Đầu vào GRU chỉ gồm 18 cột số + 4 categorical của mỗi giao dịch (đúng các cột "giao dịch gần nhất" của pilot 12), không có cột V, M, id. Bài báo có thể đưa nhiều cột hơn.
- Bộ xử lý số của GRU fit trên các giao dịch trong chuỗi train (tất cả thuộc split train). Bảng mã categorical dùng chung với pilot 12 (fit trên mọi giao dịch train), kể cả khi train trên A.
- Không dùng SMOTE / CTGAN như bài báo; chỉ none và class weight.
- Thời gian đo trên máy đang bị chia sẻ (xem trên); không so được trực tiếp với thời gian của pilot 12.
- `results_12b.csv` bị `.gitignore` bỏ qua (luật `*.csv`), như `results_12.csv`, nên được thêm vào git bằng `git add -f`.
- Notebook là một lần chạy lại riêng (15/12/2026, ~14 phút trên máy rảnh), không phải lần chạy cho bảng số ở trên. Torch trên MPS không tất định hoàn toàn nên số trong notebook lệch nhẹ so với `results_12b.csv`: phần lớn |Δ PR-AUC test| ≤ 0,005, lớn nhất là GRU weight train B (B→B 0,331 → 0,353; B→B10 0,517 → 0,526). Thứ tự giữa các mô hình và giao thức không đổi. Bảng số và CSV/log giữ theo lần chạy 14/12.

## Chạy lại (từ `pilot/`)

```
caffeinate -i ../.venv/bin/python -u 12b_dl_protocol.py                  # ~23 phút trên máy đang bận, ghi results/results_12b.csv + log
P12B_QUICK=1 ../.venv/bin/python -u 12b_dl_protocol.py                   # thử nhanh (2 epoch), ghi log *_quick, không ghi CSV
P12B_MODELS=gru P12B_SEED=7 ../.venv/bin/python -u 12b_dl_protocol.py    # một mô hình / seed khác (ghi đè CSV)
```

Script nạp torch, không nạp LightGBM, nên không có xung đột OpenMP.

Notebook được sinh từ file `.py` (mỗi `# %%` là một ô) bằng `nbformat`, rồi chạy bằng `nbclient` với cwd = `pilot/`, kèm `caffeinate -i`. Chạy notebook sẽ ghi đè `results_12b.csv` và log.
