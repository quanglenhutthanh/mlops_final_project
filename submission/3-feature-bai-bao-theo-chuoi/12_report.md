# Báo cáo pilot 12: tái hiện giao thức dữ liệu của bài báo TAT-CTGAN bằng LR và LightGBM (3 seed)

Notebook: [`12_paper_protocol.ipynb`](12_paper_protocol.ipynb) (nguồn: [`12_paper_protocol.py`](12_paper_protocol.py), seed 42) · Log: [`results/12_paper_protocol.log`](results/12_paper_protocol.log) · Kết quả: [`results/results_12.csv`](results/results_12.csv) (seed 42), [`results_12_s7.csv`](results/results_12_s7.csv), [`results_12_s2026.csv`](results/results_12_s2026.csv) (log `12_paper_protocol_s7.log`, `_s2026.log`) · Chạy ngày 14/12/2026 trên Mac (8 nhân, 16 GB)

## Câu hỏi

Chen et al., *Mathematics* 2026, 14, 1183 ([`refs/mathematics-14-01183.pdf`](../refs/mathematics-14-01183.pdf)) báo trên IEEE-CIS, cùng kiểu chia 70/10/20 theo thời gian, AUC-PR 0,911 (TAT-CTGAN), 0,741 (XGB + SMOTE), 0,612 (LR + SMOTE). Pilot 10 của mình, chấm từng giao dịch với 263 feature Kaggle, chỉ được 0,58 (LightGBM). Khoảng chênh này đến từ mô hình hay từ **giao thức**? Bài báo chấm theo chuỗi của thẻ, gán nhãn "chuỗi có chứa fraud", cắt chuỗi fraud kết thúc đúng tại giao dịch fraud, lấy thẻ sạch bằng cửa sổ ngẫu nhiên, và dựng val/test y hệt (Algorithm 1, §4.4, §5.1.1). Pilot này giữ nguyên **một** bộ feature kiểu bài báo và mô hình rẻ, chỉ đổi giao thức.

## Thiết lập

- **Dữ liệu:** `common.load_data("train")` (590.540 dòng, sắp theo `TransactionDT`). Chia theo vị trí như pilot 10: 70% train (413.378, fraud 3,52%) / 10% val (59.054, 3,49%) / 20% test (118.108, 3,44%).
- **Khóa thẻ** (bài báo chỉ nói "derived from card1–card6"): ghép chuỗi `str(card1)|…|str(card6)`, ô thiếu thành `"nan"` (một giá trị riêng). Được 14.893 thẻ, trong đó 8.879 thẻ có ≥ 3 giao dịch (giữ 582.615 giao dịch, mất 283 fraud).
- **Feature kiểu bài báo (§5.1.2), 28 cột**, tính trên **k = 10** giao dịch gần nhất của thẻ, tới và gồm giao dịch đang xét (bài báo không nói k). Gồm: mean/std/min/max `TransactionAmt`; khoảng thời gian trung bình giữa các giao dịch (giờ); số giao dịch trong cửa sổ `win_n`; tần suất `win_n / max(độ dài cửa sổ theo ngày, 1 giờ)`; và cột của giao dịch gần nhất: `TransactionAmt`, `ProductCD`, `card4`, `card6`, `P_emaildomain`, C1–C14, D1, dist1. Bảng mã categorical fit trên giao dịch train; thiếu hoặc chưa thấy thành NaN. Feature của chuỗi A kết thúc ở giao dịch i **đúng bằng** feature của dòng i ở B: cùng một hàm, nên chỉ có giao thức thay đổi.
- **A (giao thức bài báo):** chỉ thẻ có ≥ 3 giao dịch (lọc trên toàn bộ dữ liệu). Mỗi chuỗi được xếp vào split theo `TransactionDT` của giao dịch cuối; ngữ cảnh có thể lùi về split trước. Trong mỗi split:
  - Dương: mỗi giao dịch fraud tạo một chuỗi kết thúc tại nó.
  - Âm: chỉ lấy từ **thẻ sạch** (thẻ không có fraud nào trong split). Giao dịch hợp lệ của thẻ có fraud không bao giờ thành mẫu âm. Giao dịch cuối được rút ngẫu nhiên đều trong các giao dịch của thẻ sạch (seed 42), rồi lùi k giao dịch như chuỗi dương, nên độ dài cửa sổ của hai lớp có cùng cách sinh. Bỏ cửa sổ âm nào chứa fraud từ split trước. Đã kiểm: mọi chuỗi dương chứa fraud, mọi chuỗi âm không chứa.
  - **A1** (đúng chữ Algorithm 1): một cửa sổ cho mỗi thẻ sạch. Được 37.127 chuỗi, tỉ lệ dương 55% (train 66%, val 33%, test 43%).
  - **A10** (khớp tỉ lệ ~10% bài báo báo): rút không hoàn lại 9 × số dương cửa sổ âm. Được 178.371 chuỗi, dương 11,4% (val/test đúng 10%; train 12,2% vì chỉ có 103.667 giao dịch sạch).
  - **val/test dựng y hệt train.** Đây là chỗ nghi rò nhãn: cách chọn mẫu phụ thuộc nhãn (thẻ có fraud chỉ góp mẫu dương), điều không làm được khi chấm thật.
- **B (giao thức đề tài):** mọi giao dịch, nhãn `isFraud` của chính nó, feature causal (cửa sổ chỉ gồm giao dịch đã đến).
- **Chấm chéo (không train):** mô hình train trên A cũng được chấm trên B. Ngoài ra có **B10**: giao dịch thật với nhãn của chính nó, rút mẫu âm cho tỉ lệ dương 10%, nhưng âm lấy từ **mọi** thẻ ≥ 3 giao dịch. B → B10 tách phần nhờ tỉ lệ dương, A10 → B10 tách phần nhờ luật "âm chỉ từ thẻ sạch". Ngưỡng luôn chọn trên val của chính tập được chấm.
- **Mô hình** (fit chỉ trên train của tập đang dùng):
  - **LR:** cắt quantile 0,1–99,9%, log1p cho cột không âm lệch, impute median, cờ thiếu, standardize; one-hot 4 cột categorical; `lbfgs`, C = 1.
  - **LightGBM:** `TUNED` của pilot 07, tối đa 5000 cây, dừng sớm theo AUC-PR val.
  - Mỗi mô hình chạy none và class weight (`balanced` / `scale_pos_weight` = âm/dương của train). Không dùng SMOTE hay CTGAN.
- **Metric như pilot 10:** AUC-PR (`average_precision_score`), AUC-ROC, P/R/F1 tại ngưỡng tối đa F1 trên val áp cho test, Recall @ FPR 1%. Thêm FPR @ recall 90% của bài báo. Đã kiểm F1 = 2PR/(P+R) ở mọi dòng và AUC-ROC ≥ TPR·(1 − FPR).

## Kết quả (test, seed 42)

Đủ cột val/test, ngưỡng, thời gian trong `results_12.csv`.

| Giao thức (train → chấm) | Mô hình | Dương test | **AUC-PR** | AUC-ROC | P | R | F1 | R @ FPR 1% | FPR @ R 90% | Train (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 → A1 | LR none / weight | 0,433 | 0,966 / 0,966 | 0,968 | 0,94 | 0,87 | 0,90 | 0,69 | 0,07 | 0,2 |
| A1 → A1 | LGBM none / weight | 0,433 | 0,977 / 0,977 | 0,979 | 0,96 | 0,87 | 0,91 | 0,79 | 0,04 | 11 |
| **A10 → A10** | **LR none** | 0,100 | **0,747** | 0,920 | 0,79 | 0,58 | 0,67 | 0,53 | 0,26 | 2 |
| A10 → A10 | LR weight | 0,100 | 0,742 | 0,923 | 0,78 | 0,57 | 0,66 | 0,51 | 0,25 | 2,5 |
| **A10 → A10** | **LGBM none** | 0,100 | **0,788** | 0,939 | 0,85 | 0,60 | 0,71 | 0,58 | 0,21 | 56 (551 cây) |
| A10 → A10 | LGBM weight | 0,100 | 0,786 | 0,938 | 0,87 | 0,58 | 0,70 | 0,58 | 0,22 | 90 (781 cây) |
| B → B10 | LR none | 0,100 | 0,557 | 0,840 | 0,60 | 0,46 | 0,52 | 0,33 | 0,50 | 6 |
| B → B10 | LGBM none | 0,100 | 0,616 | 0,874 | 0,68 | 0,48 | 0,56 | 0,39 | 0,42 | 86 |
| **B → B** | **LR none** | 0,034 | **0,402** | 0,842 | 0,61 | 0,31 | 0,41 | 0,34 | 0,49 | 6 |
| B → B | LR weight | 0,034 | 0,380 | 0,843 | 0,59 | 0,28 | 0,38 | 0,31 | 0,49 | 16 |
| **B → B** | **LGBM none** | 0,034 | **0,461** | 0,876 | 0,50 | 0,43 | 0,47 | 0,39 | 0,41 | 86 (515 cây) |
| B → B | LGBM weight | 0,034 | 0,439 | 0,865 | 0,55 | 0,40 | 0,46 | 0,38 | 0,44 | 122 (832 cây) |
| A10 → B | LR / LGBM none | 0,034 | 0,198 / 0,232 | 0,753 / 0,769 | | | 0,23 / 0,27 | 0,16 / 0,20 | 0,63 / 0,59 | |
| A1 → B | LR / LGBM none | 0,034 | 0,260 / 0,233 | 0,760 / 0,722 | | | 0,29 / 0,27 | 0,22 / 0,21 | 0,68 / 0,69 | |

**Đối chiếu** (AUC-PR / AUC-ROC / F1 / FPR @ R 90%):

| Nguồn | LR | Cây tăng cường |
|---|---|---|
| Bài báo, Bảng 1 (giao thức A, + SMOTE, grid search, 5 seed) | 0,612 / 0,857 / 0,660 / 0,182 | XGB 0,741 / 0,912 / 0,775 / 0,108 |
| Pilot 12 A10 (giao thức A, feature bài báo) | 0,747 / 0,920 / 0,668 / 0,260 | LGBM 0,788 / 0,939 / 0,705 / 0,206 |
| Pilot 12 B (giao thức đề tài, feature bài báo) | 0,402 / 0,842 / 0,411 / 0,492 | LGBM 0,461 / 0,876 / 0,466 / 0,411 |
| Pilot 10 (giao thức đề tài, 263 feature Kaggle causal) | 0,439 / 0,862 / 0,437 / — | LGBM 0,575–0,584 / 0,912–0,917 / 0,55–0,57 / — |

Bài báo còn báo TAT-CTGAN 0,911 / 0,982 và Transformer 0,834 / 0,956.

### Ba seed (42, 7, 2026): trung bình ± độ lệch chuẩn trên test

Seed đổi cả cách rút cửa sổ ngẫu nhiên (A1, A10, B10) lẫn LightGBM. LR trên B tất định nên độ lệch bằng 0. Train của A10 cũng giống hệt nhau ở cả 3 seed: train chỉ có 103.667 giao dịch sạch, ít hơn 9 × số dương, nên lấy hết. Vì vậy A10 → B của LR không đổi.

| Giao thức, mô hình | AUC-PR | AUC-ROC | F1 | R @ FPR 1% | FPR @ R 90% |
|---|---:|---:|---:|---:|---:|
| A10 → A10 lr_none | 0,747 ± 0,000 | 0,920 ± 0,000 | 0,668 ± 0,000 | 0,526 ± 0,001 | 0,260 ± 0,001 |
| A10 → A10 lr_weight | 0,742 ± 0,000 | 0,922 ± 0,000 | 0,658 ± 0,003 | 0,509 ± 0,001 | 0,253 ± 0,001 |
| A10 → A10 lgbm_none | 0,788 ± 0,001 | 0,939 ± 0,001 | 0,705 ± 0,002 | 0,586 ± 0,004 | 0,207 ± 0,002 |
| A10 → A10 lgbm_weight | 0,786 ± 0,001 | 0,938 ± 0,000 | 0,698 ± 0,006 | 0,583 ± 0,002 | 0,214 ± 0,002 |
| B → B10 lr_none | 0,559 ± 0,002 | 0,839 ± 0,001 | 0,520 ± 0,001 | 0,332 ± 0,006 | 0,502 ± 0,002 |
| B → B10 lgbm_none | 0,619 ± 0,005 | 0,873 ± 0,001 | 0,563 ± 0,004 | 0,389 ± 0,004 | 0,418 ± 0,001 |
| B → B lr_none | 0,402 ± 0,000 | 0,842 ± 0,000 | 0,411 ± 0,000 | 0,338 ± 0,000 | 0,492 ± 0,000 |
| B → B lr_weight | 0,380 ± 0,000 | 0,843 ± 0,000 | 0,376 ± 0,000 | 0,307 ± 0,000 | 0,494 ± 0,000 |
| B → B lgbm_none | 0,461 ± 0,002 | 0,875 ± 0,000 | 0,466 ± 0,008 | 0,391 ± 0,003 | 0,412 ± 0,002 |
| B → B lgbm_weight | 0,441 ± 0,003 | 0,864 ± 0,001 | 0,461 ± 0,003 | 0,383 ± 0,003 | 0,437 ± 0,007 |
| A10 → B10 lgbm_none | 0,389 ± 0,003 | 0,768 ± 0,001 | 0,366 ± 0,003 | 0,200 ± 0,004 | 0,594 ± 0,002 |
| A10 → B lr_none | 0,198 ± 0,000 | 0,753 ± 0,000 | 0,233 ± 0,000 | 0,159 ± 0,000 | 0,628 ± 0,000 |
| A10 → B lgbm_none | 0,230 ± 0,004 | 0,769 ± 0,002 | 0,273 ± 0,004 | 0,199 ± 0,001 | 0,589 ± 0,003 |
| A1 → A1 lr_none | 0,966 ± 0,001 | 0,968 ± 0,000 | 0,895 ± 0,006 | 0,707 ± 0,020 | 0,072 ± 0,002 |
| A1 → A1 lgbm_none | 0,977 ± 0,001 | 0,978 ± 0,001 | 0,909 ± 0,003 | 0,787 ± 0,003 | 0,045 ± 0,003 |
| A1 → B lgbm_none | 0,231 ± 0,005 | 0,720 ± 0,002 | 0,277 ± 0,010 | 0,207 ± 0,009 | 0,688 ± 0,003 |

Độ lệch giữa các seed ≤ 0,005 AUC-PR ở mọi dòng, nhỏ hơn hàng chục lần khoảng A − B (+0,33). Các kết luận dưới đây vẫn đứng vững với 3 seed. Class weight kém none một cách nhất quán ở B (LR −0,022, LightGBM −0,020) và gần như ngang ở A10.

**Thời gian thật:** seed 42 chạy một mình hết 8,2 phút (dựng feature + 3 tập mất 6 giây; LightGBM trên B tốn 3,5 phút; dự đoán test ≤ 17 s). Nhanh hơn nhiều so với ước tính 15–30 phút vì chỉ có 28 feature. Seed 7 và 2026 hết 12,8 và 14,1 phút, vì chạy cùng lúc với pilot 12b (MLP/GRU trên MPS), nên thời gian train của hai seed này không dùng để so được.

## Nhận xét

1. **Giao thức A tự nó đẩy AUC-PR lên mức của bài báo, với mô hình rẻ và không SMOTE.** Ở tỉ lệ dương 10%, LR được 0,747 và LightGBM 0,788, đều **cao hơn** LR + SMOTE (0,612) và XGB + SMOTE (0,741) của bài báo. AUC-ROC 0,92–0,94 cũng ngang hoặc hơn 0,857–0,912 của họ. Vậy các baseline ML trong Bảng 1 không có gì bất thường; con số cao chủ yếu là của giao thức.
2. **A − B = phần nhờ giao thức:** +0,33 AUC-PR với LightGBM (0,788 so với 0,461) và +0,35 với LR (0,747 so với 0,402); AUC-ROC +0,06 / +0,08. Với LightGBM, khoảng +0,33 tách được thành hai phần gần bằng nhau:
   - **Tỉ lệ dương 3,4% → 10%:** B → B10 tăng 0,461 → 0,616 (+0,155). Đây chỉ là tính chất của AUC-PR, AUC-ROC không đổi (0,876 / 0,874).
   - **Âm chỉ lấy từ thẻ sạch, chuỗi dương kết thúc tại fraud:** B10 → A10 tăng 0,616 → 0,788 (+0,17), AUC-ROC 0,874 → 0,939. Hai feature có gain lớn nhất ở A là `gap_mean_h` và `win_n`/`freq_per_day` (thuộc tính nhịp giao dịch của thẻ), còn ở B là các cột C và số tiền. Lý do: ở A, mô hình chỉ cần phân biệt "thẻ có fraud" với "thẻ sạch" (thẻ có fraud thường giao dịch dày, nhiều fraud liền nhau), không cần phân biệt giao dịch fraud với giao dịch hợp lệ **trong cùng một thẻ có fraud**. Đó chính là phần khó của bài toán thật, và giao thức A bỏ nó đi bằng cách chọn mẫu theo nhãn.
   - A1 (đúng chữ, dương 43% ở test) còn cho tới 0,977. Con số này chủ yếu phản ánh tỉ lệ dương, không so được với ai.
3. **Mô hình học trên giao thức A tệ hơn khi chấm thật.** A10 → B chỉ được 0,232 (LGBM) / 0,198 (LR), bằng một nửa B → B (0,461 / 0,402), dù ROC trên A là 0,94. Cách dựng mẫu của A dạy mô hình đi đường tắt ở cấp thẻ; đường tắt đó không dùng được khi phải chấm từng giao dịch. Ngay cả trên B10 (cùng tỉ lệ 10%), mô hình A10 (0,389) cũng thua mô hình B (0,616).
4. **B so với pilot 10 = giá trị của FE Kaggle so với FE đơn giản:** cùng giao thức, LightGBM tăng 0,461 → 0,575–0,584 (+0,11–0,12) và LR tăng 0,402 → 0,428–0,439 (+0,03). Như vậy giao thức (+0,33) tác động lớn gấp khoảng 3 lần bộ feature (+0,12). FE Kaggle giúp cây nhiều hơn giúp LR.
5. **Class weight không giúp ở cả A và B** (chênh ≤ 0,02, thường âm), giống pilot 10.
6. **Không tái hiện được số chuỗi của bài báo.** Với khóa card1–card6, A1 có 37.127 chuỗi (55% dương) và A10 có 178.371 chuỗi (11%), so với 89.432 chuỗi và 10% của bài báo. Thống kê thẻ cũng không khớp: mỗi thẻ (≥ 3 giao dịch) có trung bình 65,6 giao dịch (độ lệch 383, max 14.112), trong khi bài báo ghi 12,4 / 8,7 / max 156, và min = 1 mâu thuẫn với chính bộ lọc ≥ 3 của họ. 590.540 / 12,4 ≈ 47.600 thẻ, nhiều gấp ~3 lần số thẻ có được từ card1–card6. Có lẽ họ dùng khóa khác (thêm addr1, email, D1n...) hoặc cắt thẻ dài thành nhiều chuỗi. Bài báo không đủ chi tiết để biết.

**Kết luận:** khoảng cách giữa 0,58 (pilot 10) và 0,74–0,91 (bài báo) chủ yếu do giao thức, không do mô hình. Dưới giao thức của bài báo, LR không SMOTE đã đạt 0,75. Hai mốc này không so trực tiếp được. Đề tài nên giữ giao thức B và có thể dẫn pilot này khi giải thích vì sao số của mình thấp hơn tài liệu.

## Thảo luận: vì sao bài báo dựng như vậy, và nên dùng giao thức nào

**Lý do bài báo nêu (§4.4):** họ muốn cho mô hình "ngữ cảnh hành vi thật". Giao dịch fraud thường đến sau một loạt giao dịch hợp lệ của cùng thẻ, nên chuỗi fraud được dựng gồm các giao dịch hợp lệ phía trước rồi kết thúc tại fraud. Ý này hợp lý, nhất là với mô hình chuỗi (Transformer, LSTM, GRU).

**Lý do có thể có (suy đoán, bài báo không nói):**

- Mỗi mẫu là một chuỗi kèm một nhãn, đúng khuôn bài toán phân loại chuỗi. Chấm từng giao dịch thì mỗi giao dịch phải dựng riêng một chuỗi lịch sử, tốn hơn nhiều.
- Mỗi thẻ sạch chỉ lấy một cửa sổ, nên số mẫu âm giảm, tỉ lệ dương lên khoảng 10% và chi phí train giảm. Cân bằng dữ liệu là trọng tâm của bài báo (CTGAN).
- Lấy mẫu theo nhãn khi **train** là một kỹ thuật cân bằng chấp nhận được, giống undersampling. Vấn đề là **val/test cũng dựng y hệt**. Nhiều khả năng đây là sơ suất khi thiết kế thí nghiệm chứ không phải cố ý.

**Ngữ cảnh không phải chỗ khác nhau giữa A và B.** Ở cả hai, mỗi giao dịch đều kèm k giao dịch trước đó của thẻ. Với giao dịch fraud, đó chính là chuỗi giao dịch hợp lệ dẫn tới fraud. Feature của chuỗi A kết thúc ở giao dịch i giống hệt feature của dòng i ở B. A và B chỉ khác ở **cách chọn mẫu để chấm**:

| | B (đề tài) | A10 (bài báo) |
|---|---|---|
| Đơn vị chấm | từng giao dịch | chuỗi của thẻ, kết thúc ở một giao dịch |
| Giao dịch được lấy | mọi giao dịch | chỉ thẻ có ≥ 3 giao dịch |
| Mẫu dương | giao dịch fraud | chuỗi kết thúc đúng tại giao dịch fraud |
| Mẫu âm | mọi giao dịch hợp lệ, kể cả của thẻ có fraud | chỉ từ thẻ sạch, cửa sổ ngẫu nhiên |
| Tỉ lệ dương | ~3,4% (thật) | ~10% (rút bớt mẫu âm) |
| Val/test | như vận hành | dựng như train (cần biết trước thẻ nào có fraud) |

Ý tưởng "ngữ cảnh" không cần đến hai bước "bỏ giao dịch hợp lệ của thẻ có fraud" và "rút bớt mẫu âm". Đây là hai quyết định lấy mẫu riêng, và chính chúng làm số đo tăng: +0,155 nhờ tỉ lệ dương, +0,17 nhờ chỉ lấy mẫu âm từ thẻ sạch (LightGBM).

**B phù hợp hơn cho đề tài:**

1. Khớp với vận hành: mỗi giao dịch tới phải được chấm ngay, chỉ dựa vào quá khứ, với tỉ lệ fraud thật. Cũng đúng yêu cầu của đề xuất (`refs/03-assignment-ml-vs-dl-ieeecis.pdf`).
2. A10 dùng thông tin không có khi chấm thật: biết trước thẻ nào có fraud, và biết chuỗi nào kết thúc tại fraud. Đây là rò nhãn qua cách chọn mẫu.
3. A10 bỏ mất phần khó nhất của bài toán: phân biệt giao dịch fraud với giao dịch hợp lệ trong cùng một thẻ có fraud. Mô hình chỉ còn phải học "thẻ này có fraud không".
4. Mô hình chọn theo A dùng thật thì kém: LightGBM học trên A10 chấm trên B chỉ được 0,232, bằng một nửa mô hình học trên B (0,461).

**Cách dùng hai giao thức trong báo cáo đề tài:**

- **B là kết quả chính**, dùng để kết luận ML so với DL và chọn mô hình.
- **A10 là kết quả tham chiếu**, chỉ để đặt cạnh bài báo. Ghi rõ đây là số theo giao thức của họ, không dùng để chọn mô hình, và báo kèm dòng A10 → B.
- Với mô hình chuỗi (GRU, Transformer): mỗi giao dịch nhận chuỗi lịch sử causal của thẻ làm đầu vào, nhãn là giao dịch cuối, chấm mọi giao dịch như B. Cách này giữ được ý tưởng ngữ cảnh của bài báo. Khi train có thể rút bớt mẫu âm để cân bằng, miễn val/test giữ nguyên tỉ lệ thật.
- Kiểu chấm theo chuỗi chỉ hợp lý khi bài toán thật là cảnh báo ở cấp thẻ ("thẻ này có bị chiếm đoạt không"). Khi đó vẫn phải chấm mọi thẻ ở mọi thời điểm, không chọn mẫu theo nhãn.

## Giới hạn

- 3 seed, không phải 5 như bài báo. Chưa tinh chỉnh LR, LightGBM dùng `TUNED` của pilot 07. Bài báo dùng grid search, SMOTE và 5 seed. Không chạy RF hay XGB. MLP và GRU nằm ở pilot 12b (`12b_report.md`).
- **Giả định bài báo không nói:** cách ghép khóa thẻ, k = 10, định nghĩa "tần suất" và "khoảng thời gian trung bình", lọc ≥ 3 trên toàn bộ dữ liệu, "thẻ sạch" tính theo từng split, vị trí cửa sổ ngẫu nhiên (rút đều theo giao dịch), bỏ cửa sổ âm chứa fraud cũ, và cách đạt 10% (A10 rút nhiều cửa sổ mỗi thẻ; Algorithm 1 chỉ nói một cửa sổ). Đổi các lựa chọn này có thể đổi con số cụ thể. Chưa thử k khác (`P12_K`).
- Tỉ lệ dương ở A1 lệch giữa các split (train 66% / val 33% / test 43%), nên ngưỡng chọn trên val không hợp với test, và AUC-PR A1 không so được với các dòng khác.
- Feature của bài báo được hiểu là feature tổng hợp + feature giao dịch gần nhất. Bài báo có thể dùng nhiều cột hơn (họ đưa cả bảng đã xử lý vào CTGAN). Chưa thêm các cột V, M, id.
- Theo cách dựng, ngữ cảnh chuỗi dương của thẻ có nhiều fraud liền nhau chứa các fraud trước đó (feature không chứa nhãn, nhưng nhịp giao dịch của chuỗi fraud bị lộ). Đây là một phần của giao thức, không tách riêng.
- Notebook chỉ có seed 42; seed 7 và 2026 chạy bằng script. `results_12*.csv` bị `.gitignore` bỏ qua (luật `*.csv`) nên được thêm vào git bằng `git add -f`.

## Chạy lại (từ `pilot/`)

```
caffeinate -i ../.venv/bin/python -u 12_paper_protocol.py          # ~8 phút, ghi results/results_12.csv + log
P12_QUICK=1 ../.venv/bin/python -u 12_paper_protocol.py            # thử nhanh (200 cây), ghi *_quick, không ghi CSV chính
P12_SEED=7 caffeinate -i ../.venv/bin/python -u 12_paper_protocol.py     # seed khác: ghi results_12_s7.csv + log _s7
P12_SEED=2026 caffeinate -i ../.venv/bin/python -u 12_paper_protocol.py
P12_K=30 ../.venv/bin/python -u 12_paper_protocol.py                     # đổi k (seed 42 ghi đè results_12.csv)
```

Script không nạp torch nên không cần lưu ý thứ tự import.

Notebook được sinh từ file `.py` (mỗi `# %%` là một ô) bằng `nbformat`, rồi chạy bằng `nbclient` với cwd = `pilot/`, kèm `caffeinate -i`. Lần chạy notebook ngày 15/12/2026 (~4 phút) cho mọi metric trùng khớp với `results_12.csv` (seed 42).
