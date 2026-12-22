# Giả định trong quá trình thực nghiệm lại

Mỗi mục ghi: giả định, vì sao, và có ảnh hưởng tới con số nào.

## Phần 0 — Chuẩn bị

- Python 3.12.6, venv riêng `replication/.venv`; phiên bản gói ở `requirements.lock.txt`. Ngoài các gói được giao,
  cài thêm `ipykernel`, `nbconvert`, `nbclient` để chạy notebook (boss yêu cầu viết kiểm tra dữ liệu bằng notebook
  thay cho script).
- Máy: Apple M3, macOS, không CUDA; thiết bị mặc định sau sửa là `mps`.
- `pytest` trên bản làm việc: 23 đạt, 1 hỏng (`tests/test_ctgan.py::TestCTGANFraud::test_gradient_penalty_runs`,
  `RuntimeError: mat1 and mat2 shapes cannot be multiplied (8x17 and 16x32)`), giống lần chạy trước. Không sửa.

## Phần 1 — Dữ liệu

1. **Dữ liệu:** `train_transaction.csv` và `train_identity.csv` từ `ieee-fraud-detection.zip` (bản Kaggle 2019).
   Bài chỉ dùng phần train có nhãn; phần test Kaggle chỉ dùng trong một phép thử phụ (d′), đọc thẳng từ zip.
2. **Khoá card1–card6:** nối chuỗi `card1..card6` sau `fillna("NA").astype(str)`, đúng hàm
   `_build_card_key` của tác giả. NaN được coi là một giá trị riêng (không bỏ dòng). Số thực hiện dạng
   `"321.0"`; điều này không đổi cách nhóm.
3. **Thứ tự thời gian:** sắp theo `TransactionDT`. Khi chia 70/10/20 dùng `sort_values` mặc định như
   `_temporal_split` (không ổn định khi trùng thời điểm); mốc cắt `int(n*0.7)`, `int(n*0.8)`.
4. **Độ dài chuỗi:** "min 1" trong bài ⇒ trung bình/độ lệch chuẩn/min/max tính **trước** lọc ≥ 3. Notebook báo
   cả số sau lọc vì bài không nói rõ.
5. **Độ lệch chuẩn:** `ddof = 1` (mẫu). Với hàng nghìn nhóm, khác biệt so với `ddof = 0` không đáng kể.
6. **Chuỗi có gian lận:** chuỗi có ít nhất một giao dịch `isFraud == 1`, tính trước khi cắt 50 (như mã tác giả).
7. **"uid" Kaggle:** `card1 + addr1 + (floor(TransactionDT / 86400) − D1)`; `addr1`/`D1` thiếu được giữ thành
   giá trị riêng (`"NA"` / `"<NA>"`).
8. **Algorithm 1:** "cửa sổ k giao dịch trước gian lận" = k giao dịch trước và chính giao dịch gian lận (độ dài
   ≤ k+1); thẻ sạch = một cửa sổ ngẫu nhiên dài k+1 (cả chuỗi nếu ngắn hơn), vị trí chọn với seed 42 (không
   ảnh hưởng độ dài). Thử hai cách đọc "for each user with fraud": một cửa sổ mỗi giao dịch gian lận, và một
   cửa sổ mỗi thẻ (kết thúc ở giao dịch gian lận đầu tiên). k ∈ {5, 10, 20, 50, 155}. Không áp dụng
   oversampling CTGAN trước khi dựng cửa sổ (Algorithm 1 làm thế, nhưng §5.1.1 mô tả dữ liệu thật).
9. **Kết luận "không khớp"** dựa trên so sánh với số bài ghi; mọi diễn giải nguyên nhân trong báo cáo được
   đánh dấu *suy đoán*.

## Phần 1b — Truy nguồn "89.432 chuỗi" (notebook `01b_truy_nguon_89432.ipynb`, báo cáo `reports/01b-truy-nguon-89432.md`)

10. **Thước đo độ gần:** trung bình `|ln(đo/bài)|` trên sáu con số (số chuỗi, số chuỗi có gian lận, tỷ lệ, TB, ĐLC,
    max). TB/ĐLC/max được tính theo cả hai cách đọc (mọi nhóm trước lọc, và chuỗi sau lọc ≥ 3), lấy cách gần hơn.
    "Khớp" nghĩa là lệch ≤ 5%. Thước đo này phạt max nặng, nên ứng viên có max = W nhỏ bị xếp sau.
11. **Ràng buộc số học:** coi 12,4 là giá trị đã làm tròn của một số trong [12,35; 12,45). Từ đó, mọi phân hoạch
    cần ≥ 89.432 × 12,35 = 1.104.485 giao dịch. Ràng buộc này đúng cho cả hai cách đọc TB (trước hoặc sau lọc).
12. **Khoá trong 01b** dựng bằng `astype(str)`: NaN thành `"nan"`, tương đương `"NA"` của tác giả về mặt nhóm. Mã
    nhóm được factorize chung trên train + test. uid = card1 + addr1 + (floor(DT/86400) − D1), không làm tròn D1n.
    Số nhóm uid đo được là 217.850, trùng với README của repo công khai elm-as/CRDFX.
13. **Cửa sổ trượt:** `full` = thẻ dài n ≤ W giữ nguyên cả thẻ, thẻ dài hơn lấy các cửa sổ đủ W với bước s; `tail` =
    mọi điểm bắt đầu 0, s, 2s… < n, cửa sổ cuối được ngắn hơn W; `prefix` = mỗi giao dịch một chuỗi gồm k giao dịch
    gần nhất. Nhãn chuỗi = có ít nhất một giao dịch gian lận (hoặc giao dịch cuối là gian lận, nếu ghi rõ).
14. **Lấy mẫu con:** 8.941 chuỗi dương và 80.491 chuỗi âm, chọn ngẫu nhiên với `default_rng(42)` trong các chuỗi
    dài ≥ 3. Ba con số khớp nhờ cách này là do ép, không được tính là bằng chứng.
15. **Trộn CTGAN không huấn luyện GAN:** chỉ mô phỏng khoá và thời điểm theo `CTGANFraud.sample`, vì đặc trưng
    không ảnh hưởng tới số chuỗi hay độ dài. Số dòng tổng hợp theo công thức `n_syn` của tác giả. Bản thật
    `artifacts/ctgan_author_e300/train_balanced.parquet` do phiên phần 2 sinh ra; 01b chỉ đọc ba cột của nó, không sửa.
16. **Test Kaggle** không có nhãn nên được gán `isFraud = 0`. Số chuỗi gian lận trên train + test vì vậy là cận dưới.
    Cột của `test_identity.csv` được đổi `id-xx` thành `id_xx` để gộp.
17. **Phân phối giả định ở mục 9:** âm nhị thức dịch 1 và log-chuẩn, khớp theo moment với TB 12,4 và ĐLC 8,7. Chỉ
    dùng để đánh giá độ hợp lý nội tại của bộ số, không phải mô hình dữ liệu.
18. **Dấu vết file zip:** mtime trong zip là giờ địa phương của máy nén (không rõ múi giờ). Thời điểm quarantine
    `0x69c55a7f` được đổi theo UTC. Diễn giải "code được tạo lúc sửa bài" là suy đoán.

## Phần 2–3 — Chạy thử Stage 1 và Stage 2 (notebook `02a`, `02b`, `03a`, `03b`, `03c`)

1. **CTGAN dùng cho Stage 2:** `CTGANFraud` tự viết của tác giả (đúng code phụ lục), 300 epoch, seed 42, trên MPS.
   Bản thư viện `ctgan` chưa chạy.
2. **Vá tạm trong notebook, không sửa file `.py`:** (a) bỏ tham số `verbose` của `ReduceLROnPlateau` (torch 2.16 đã bỏ);
   (b) gán `plt` cho `experiments.train_transformer` khi import từ notebook. Hai lỗi này chặn chạy, không đổi logic.
3. **Số epoch Stage 2:** trần 90 (config tác giả: 200), dừng sớm patience 10 như bài. Trần 90 không ảnh hưởng vì cả hai
   lần chạy đều dừng sớm (epoch 21 ở `03a`, epoch 11 ở `03c`).
4. **Chấm trên test:** `train_transformer.main` không chấm test; notebook dùng `TATCTGANFramework.predict` và
   `utils.metrics.compute_all_metrics` của tác giả, ngưỡng F1 chọn trên validation như `evaluate.py`. 1 seed (42), chưa 5 seed.
5. **XGBoost trên chuỗi (`03b`, phần B)** là phép chẩn đoán tự viết, không có trong bài: mỗi chuỗi = giao dịch cuối nối
   với trung bình chuỗi; `scale_pos_weight` thay SMOTE; siêu tham số XGB lấy từ `default.yaml`.
6. **`03c` — lệch khỏi code tác giả, chỉ ở đầu vào Transformer:** (a) bỏ `card_key` khỏi đặc trưng (426 → 425), theo
   §5.1.1 "identifier fields … excluded from the model input"; vẫn dùng `card_key` để nhóm chuỗi. (b) Chuẩn hoá z-score
   mọi đặc trưng bằng trung bình/độ lệch chuẩn của train thật (std = 0 → 1), áp cho mẫu CTGAN, val, test. Bài không nhắc
   bước chuẩn hoá. Kiến trúc, siêu tham số, CTGAN và cách dựng chuỗi giữ nguyên. Hai thay đổi được làm cùng lúc nên
   không tách được đóng góp riêng của từng cái.
7. **Môi trường:** trên macOS phải `import xgboost` trước `torch`, nếu không tiến trình segfault (xung đột OpenMP).
8. **`03f` — cắt chuỗi theo Algorithm 1 (§4.4, trang 14), trên nền `03c`:** bài không cho `k`, nên thử k ∈ {5, 10, 20}.
   Đọc "for each user u with fraud" là mỗi thẻ một chuỗi: k giao dịch ngay trước giao dịch gian lận **đầu tiên** của thẻ
   cộng chính nó (dài ≤ k + 1; trong train giao dịch đó có thể là dòng CTGAN). Thẻ sạch: một cửa sổ ngẫu nhiên dài k + 1
   (cả thẻ nếu ngắn hơn), `default_rng(42)` riêng. Vẫn lọc thẻ < 3 giao dịch, nên số chuỗi không đổi (7.850 / 2.336 / 3.635).
   Bài không nói có áp cho val/test hay không: dừng sớm theo validation cắt theo Algorithm 1; mỗi mô hình chấm trên
   (a) test cắt theo Algorithm 1 (cách cắt có dùng nhãn) và (b) test của code tác giả. `DataLoader` dùng `num_workers=0`
   (config tác giả: 2). Cách đọc "mỗi giao dịch gian lận một chuỗi" (train > 265 nghìn chuỗi) chưa chạy. 1 seed (42).
9. **`03g` — chẩn đoán không trộn mẫu CTGAN, trên nền `03c`:** đặt `ctgan.target_fraud_ratio = 0` trong config để
   `train_transformer.main` tính `n_syn = 0` và đi vào nhánh có sẵn của tác giả (dựng chuỗi từ train thật, 7.647 chuỗi).
   Không phải cấu hình của bài. Vì không gọi `ctgan.sample`, trạng thái bộ sinh số ngẫu nhiên lúc khởi tạo mô hình khác
   `03c` dù cùng seed 42. 1 seed.
10. **`02c` — thử thư viện `ctgan` 0.13.0 thay cho `CTGANFraud` tự viết của tác giả (Stage 1):** huấn luyện trên 14.538
    gian lận thật của train, 425 cột (bỏ `card_key`), 28 cột phân loại chọn theo đúng quy tắc của `train_ctgan.py`.
    Siêu tham số của bài: 300 epoch, lr 2e-4, batch 500, generator và discriminator (256, 256); `embedding_dim=128` và
    `pac=10` là mặc định của thư viện (bài không ghi). Chạy trên MPS, 1 seed (42). Chỉ đo chất lượng mẫu giả, chưa
    đưa vào Stage 2. Bài không ghi bộ phân loại dùng để tính "discriminator accuracy" nên dùng hai bộ (gradient boosting,
    hồi quy logistic, chia 70/30); MMD không tính vì bài không cho kernel.
11. **`03h` — Stage 2 với mẫu giả từ thư viện `ctgan`, trên nền `03c`:** chỉ đổi nguồn đặc trưng của dòng gian lận giả,
    từ `CTGANFraud` sang mô hình thư viện `ctgan` 0.13.0 của `02c` (`artifacts/ctgan_lib_e300/ctgan_lib.pkl`, 1 lần huấn
    luyện, seed 42). Cách đưa vào mà không sửa file `.py`: trong notebook, thay tên `CTGANFraud` của
    `experiments.train_transformer` và `models.tat_ctgan` bằng một lớp bọc có cùng `load`/`sample`. (a) Số dòng giả vẫn do
    `main` của tác giả tính: 251.355 (tỷ lệ gian lận theo dòng sau khi trộn 40,0%). (b) `card_key`, `TransactionDT`,
    `isFraud` của dòng giả gán bằng đoạn code chép nguyên văn từ `CTGANFraud.sample` (thẻ và thời điểm của một gian lận
    thật ngẫu nhiên của train, nhiễu ±86.400 giây). (c) Đặc trưng dùng nguyên đầu ra của thư viện: không cắt giá trị âm
    (100% dòng giả có giá trị âm ở cột mà gian lận thật luôn ≥ 0), không làm tròn/cắt cột phân loại như `CTGANFraud.sample`
    (thư viện trả thẳng giá trị phân loại gốc). (d) Sinh theo đợt 25.000 dòng rồi nối lại để đỡ RAM; không đổi phân phối
    nhưng đổi chuỗi số ngẫu nhiên so với gọi một lần. (e) `DataLoader` dùng `num_workers=0` (tác giả ghi cứng 2) vì lúc
    chạy còn tiến trình `experiments.evaluate` nền và RAM trống ~3,8 GB. (f) Trạng thái bộ sinh số ngẫu nhiên khác `03c`
    nên việc gán thẻ cho dòng giả và trọng số khởi tạo không trùng `03c` dù cùng seed 42; số chuỗi thì trùng
    (7.850 / 2.336 / 3.635). (g) Số của `03b`, `03c`, `03g` trong bảng so sánh chép từ output các notebook đó, không chạy
    lại. Giả thuyết "bài thực ra dùng thư viện `ctgan`" là suy đoán. 1 seed (42), không có lượt phụ cắt giá trị âm.

## Phần 4 — Chẩn đoán nguyên nhân chênh lệch (script `diagnostics/t1_*`, `diagnostics/t2a_*`)

Cả hai phép thử là cấu hình đánh giá sai có chủ đích, không phải cấu hình của bài; kết quả ở mục 12 của báo cáo tổng hợp.

1. **T1 — chèn mẫu CTGAN vào val/test:** không huấn luyện lại; dùng `transformer.pt` của `stage2_scaled` (`03c`),
   `stage2_ctgan_lib` (`03h`), `stage2_no_ctgan` (`03g`). Mẫu giả sinh từ `artifacts/ctgan_author_e300/ctgan.pkl` bằng
   `CTGANFraud.sample(reference_df=<val hoặc test>)`, nên thẻ và thời điểm mượn từ gian lận thật của chính phần đó. Số
   dòng theo công thức `n_syn` của tác giả, áp riêng cho từng phần, với tỷ lệ đích 10%, 20%, 40%. Seed sinh mẫu: 42 cho
   val, 43 cho test. Bỏ `card_key` và z-score như `03c`. Ngưỡng F1 chọn trên val đã chèn. Mô hình `03h` được chấm trên
   mẫu giả của `CTGANFraud`, không phải của thư viện (chấm chéo). 1 seed.
2. **T1, luật không mô hình (`t1_check.py`):** "cột không âm" = cột có giá trị nhỏ nhất ≥ 0 trên train thật (409 cột);
   điểm của chuỗi = tỷ lệ dòng có giá trị âm ở các cột đó trong 50 giao dịch cuối.
3. **T2a — cửa sổ trượt:** uid = card1 + addr1 + (floor(DT/86400) − D1) lấy từ file thô (giá trị thiếu là một giá trị
   riêng), như `01b`. Kiểu `full`, W = 20, bước 1; bỏ nhóm dưới 3 giao dịch. Nhãn chuỗi = có ít nhất một gian lận trong
   cửa sổ. Đặc trưng lấy từ dữ liệu đã xử lý của tác giả (425 cột, bỏ `card_key`), không chuẩn hoá: giao dịch cuối,
   trung bình cửa sổ, độ dài, khoảng thời gian đầu–cuối. XGBoost: 500 cây, sâu 6, lr 0,05, subsample và colsample 0,8
   (theo `default.yaml`), `scale_pos_weight` thay SMOTE, `random_state=42`. Không trộn CTGAN.
4. **T2a, bốn cách chia:** (1) hoán vị ngẫu nhiên các chuỗi, 70/10/20; (2) sắp theo thời điểm giao dịch cuối của chuỗi,
   70/10/20; (3) hoán vị ngẫu nhiên các uid, 70/10/20 theo uid; (4) dùng ba phần giao dịch của code tác giả rồi dựng cửa
   sổ riêng trong từng phần. `default_rng(42)`. "Chung giao dịch" = chuỗi test có ít nhất một giao dịch nằm trong một
   chuỗi train. 1 seed, chưa chạy Transformer.

