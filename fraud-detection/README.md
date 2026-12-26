# Fraud Detection System — Đồ án cuối kỳ DDM501

Hệ thống phát hiện gian lận giao dịch theo thời gian thực cho dịch vụ tài chính: pipeline ML có theo dõi thí nghiệm, REST API chấm điểm từng giao dịch, triển khai bằng Docker Compose, giám sát bằng Prometheus/Grafana, có kiểm thử, CI/CD và phân tích Responsible AI.

Dataset chính: **IEEE-CIS Fraud Detection** (Kaggle, 590.540 giao dịch huấn luyện, khoảng 3,5% gian lận).

> **Lưu ý về số liệu.** Repo kèm bộ sinh dữ liệu giả có cùng schema với IEEE-CIS để chạy test và CI. Chỉ số trên dữ liệu giả **không** phản ánh chất lượng thật; mọi con số trong mục [Kết quả](#kết-quả) lấy từ lần huấn luyện trên IEEE-CIS.

## Đối chiếu với yêu cầu đồ án

| Hạng mục | Trọng số | Nằm ở đâu |
|---|---|---|
| A. Problem Definition & Requirements | 10% | [docs/01_problem_definition.md](docs/01_problem_definition.md) |
| B. System Design & Architecture | 15% | [docs/02_system_design.md](docs/02_system_design.md) |
| C. ML Pipeline | 40% | `src/fraud/data`, `src/fraud/features`, `src/fraud/models`, MLflow |
| C. Deployment | | `src/fraud/serving`, `docker/`, `docker-compose.yml` |
| C. Monitoring | | `src/fraud/monitoring`, `monitoring/prometheus`, `monitoring/grafana` |
| D. Testing & CI/CD | 15% | `tests/`, `.github/workflows/ci.yml`, [docs/06_testing_cicd.md](docs/06_testing_cicd.md) |
| E. Responsible AI | 10% | `src/fraud/responsible`, [docs/03_responsible_ai.md](docs/03_responsible_ai.md) |
| F. Documentation | 10% | README này, [docs/05_api.md](docs/05_api.md), [docs/04_user_guide.md](docs/04_user_guide.md), Swagger tại `/docs` |

## Kiến trúc tóm tắt

```mermaid
flowchart LR
    K[(IEEE-CIS CSV)] --> V[Kiểm tra chất lượng dữ liệu]
    V --> F[Feature engineering]
    F --> T[Huấn luyện năm mô hình: LR, Random Forest,<br/>LightGBM, MLP, GRU; giữ mô hình tốt nhất]
    T --> G{Quality gates}
    G -- đạt --> A[(artifacts/model)]
    T --> M[MLflow: tracking + registry]
    A --> API[FastAPI /predict]
    C[Client / simulator] --> API
    API --> P[Prometheus]
    P --> GR[Grafana]
    P --> AL[Alert rules]
    C -- nhãn xác nhận --> API
```

Chi tiết, sơ đồ luồng dữ liệu và phân tích đánh đổi: [docs/02_system_design.md](docs/02_system_design.md).

## Chạy nhanh

### Cách 1 — Docker Compose (khuyến nghị cho demo)

```bash
# 1. Dữ liệu: tải IEEE-CIS (cần ~/.kaggle/kaggle.json và đã chấp nhận điều khoản cuộc thi)
make data-download
#    hoặc dùng dữ liệu giả để thử nhanh:
#    docker compose run --build --rm trainer python -m fraud.data.synthetic --rows 30000

# 2. Dựng stack: API, MLflow, Prometheus, Grafana
docker compose up -d --build

# 3. Huấn luyện trong stack (ghi vào MLflow), rồi nạp model vào API
docker compose run --build --rm trainer
curl -X POST http://localhost:8000/model/reload

# 4. Giả lập luồng giao dịch; thêm --drift để kích hoạt cảnh báo drift
docker compose run --build --rm simulator
docker compose run --build --rm simulator python scripts/simulate_stream.py --url http://api:8000 --rps 20 --limit 3000 --drift
```

| Dịch vụ | Địa chỉ |
|---|---|
| API + Swagger | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus (xem Alerts) | http://localhost:9090/alerts |
| Grafana (admin/admin) | http://localhost:3000 |

### Cách 2 — Chạy trực tiếp bằng Python 3.13

```bash
python -m venv .venv && source .venv/bin/activate
make install
make data-sample        # hoặc make data-download
make train              # huấn luyện + MLflow (sqlite:///mlflow.db)
make report             # báo cáo fairness + SHAP vào reports/
make serve              # API tại :8000
make simulate-drift     # ở terminal khác
make test lint
```

Xem MLflow cục bộ: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Ví dụ gọi API

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "TransactionID": "tx-000123", "TransactionDT": 86400, "TransactionAmt": 117.5,
  "ProductCD": "W", "card1": 1234, "card4": "visa", "card6": "debit",
  "P_emaildomain": "gmail.com", "C1": 2, "D1": 14, "DeviceType": "mobile"}'
```

```json
{"transaction_id": "tx-000123", "fraud_probability": 0.012, "decision": "APPROVE",
 "model_version": "20261213-074216-b6b788", "latency_ms": 31.2}
```

Giá trị trong ví dụ chỉ minh họa định dạng. Ví dụ gửi ít trường cho gọn; muốn đạt chất lượng như bảng kết quả, bên gọi phải gửi đủ cột IEEE-CIS và 19 trường lịch sử thẻ. Tài liệu đầy đủ: [docs/05_api.md](docs/05_api.md).

## Cấu trúc thư mục

```
configs/config.yaml          cấu hình trung tâm (split, model, ngưỡng, quality gates)
src/fraud/
  data/                      ingest.py, validate.py, synthetic.py
  features/builder.py        feature engineering dùng chung cho train và serve (325 đặc trưng)
  features/history.py        19 đặc trưng lịch sử thẻ, chỉ nhìn quá khứ, tính lúc đọc dữ liệu
  models/                    classical.py (LR, Random Forest, LightGBM), deep.py (MLP, GRU),
                             preprocess.py, ensemble.py (FraudModel), evaluate.py, train.py
  serving/                   app.py (FastAPI), schemas.py
  monitoring/                metrics.py (Prometheus), drift.py (PSI)
  responsible/               fairness.py, report.py (fairness + SHAP)
scripts/                     download_data.sh, simulate_stream.py, build_dashboard.py
docker/                      Dockerfile.api, Dockerfile.train
monitoring/                  cấu hình Prometheus, alert rules, dashboard Grafana
tests/                       unit, integration, data_quality, model_validation
.github/workflows/ci.yml     lint, test, smoke train, build image, publish
notebooks/                   fraud_detection_team_end_to_end.ipynb (bản hiện tại, gọi thẳng src/fraud),
                             fraud_detection_combo4_end_to_end.ipynb (model trước), notebook bản cũ
docs/                        tài liệu thiết kế và vận hành
```

## Kết quả

Kết quả trên IEEE-CIS (590.540 giao dịch, 3,50% gian lận), model `20261225-160017-ece4f2` (huấn luyện trong Docker ngày 2026-12-25, LightGBM 2.393 cây). Chia theo thời gian 70/10/20; tập test là 20% cuối (118.109 giao dịch, 4.064 ca gian lận). Chỉ số mô hình, ngưỡng và chi phí validation nằm trong `artifacts/model/metadata.json`; chỉ số vận hành trên test được tính và trình bày lại trong [notebook end-to-end của nhóm](notebooks/fraud_detection_team_end_to_end.ipynb). Quá trình kiểm chứng: [docs/07_verification_log.md](docs/07_verification_log.md). Notebook [combo4](notebooks/fraud_detection_combo4_end_to_end.ipynb) trình bày model trước `20261222-170205-ece4f2`.

| Mô hình (tập test) | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ FPR 1% |
|---|---|---|---|---|---|---|
| Ngẫu nhiên (tỷ lệ gian lận) | 0,0344 | 0,5 | | | | 0,01 |
| Logistic Regression | 0,4456 | 0,8617 | 0,5332 | 0,3772 | 0,4419 | 0,3627 |
| Random Forest | 0,4615 | 0,8880 | 0,3581 | 0,4596 | 0,4025 | 0,3679 |
| **LightGBM (được chọn)** | **0,5668** | **0,9111** | **0,6378** | **0,4761** | **0,5452** | **0,4815** |
| MLP | 0,4696 | 0,8657 | 0,5102 | 0,4427 | 0,4740 | 0,3969 |
| GRU | 0,4335 | 0,8337 | 0,5900 | 0,4112 | 0,4846 | 0,4085 |

Precision, Recall và F1 tính tại ngưỡng cho F1 cao nhất trên validation, riêng cho từng mô hình. Mô hình được chọn theo PR-AUC trên validation, không theo test.

**Model trước** `20261222-170205-ece4f2` (huấn luyện trực tiếp trên Apple M3, LightGBM 3.331 cây): LightGBM test PR-AUC 0,5706, ROC-AUC 0,9095. Hai lần chạy chênh nhau dưới 0,005 (0,0038 PR-AUC, 0,0016 ROC-AUC) vì chạy trên máy khác: Apple M3 trực tiếp so với container Linux trên Apple M5, kèm phiên bản thư viện khác (mục 7 phần Giới hạn); chưa tách được ảnh hưởng của từng yếu tố.

**So với bản trước** (54 đặc trưng, số lấy từ README bản đó): Stacking đạt PR-AUC 0,483 và LightGBM 0,479, cùng ROC-AUC 0,892. Bản đó còn có hai mô hình không giám sát với PR-AUC 0,036 và 0,030; chúng đã được thay bằng năm mô hình có giám sát.

**Độ lặp lại.** LR, Random Forest và LightGBM cho điểm giống hệt nhau khi train lại trên cùng máy; sang máy khác thì LightGBM đổi nhẹ (xem đoạn trên). MLP và GRU thì không lặp lại ngay trên cùng máy. PR-AUC test qua bốn lần train:

| Mô hình | Thí nghiệm pilot | Lần train thứ nhất ở repo này | Lần train sạch (`20261222-170205`) | Train trong Docker, CPU (bảng trên) |
|---|---|---|---|---|
| MLP | 0,4615 | 0,4625 | 0,4687 | 0,4696 |
| GRU | 0,3784 | 0,3866 | 0,4377 | 0,4335 |

Với ba lần đầu, nguyên nhân nghi ngờ là backend GPU của Apple (MPS) không cho kết quả lặp lại; điều này **chưa được kiểm chứng**. GRU đứng cuối ở cả bốn lần nên không ảnh hưởng mô hình được chọn.

| Chỉ số vận hành của LightGBM (test) | Giá trị |
|---|---|
| Ngưỡng REVIEW 0,0011 | precision 17,9%, recall 81,8%, gắn cờ 15,7% giao dịch |
| Ngưỡng BLOCK 0,3489 | precision 81,9%, recall 36,2%, chặn 1,5% giao dịch |
| Chi phí kỳ vọng trên **test** so với không có model | 201.225 USD so với 609.934 USD (giảm 67,0%) |
| Chi phí kỳ vọng trên **validation** so với không có model (`metadata.json`) | 73.319 USD so với 356.582 USD (giảm 79,4%) |
| Độ trễ suy luận p50 / p95 (Docker trên Apple M5, trong tiến trình) | 3,3 ms / 3,7 ms |
| Quality gates (PR-AUC ≥ 0,40, ROC-AUC ≥ 0,85, p95 ≤ 100 ms) | Đạt |

Hai ngưỡng được chọn trên validation; các dòng khác của bảng là số trên test, trừ dòng chi phí validation. Hai mức "không có model" khác nhau vì hai tập khác nhau (10% validation và 20% test cuối).

Năm điều các con số này nói lên:

1. **LightGBM dẫn đầu cả sáu metric**, hơn mô hình thứ hai khoảng 0,10 PR-AUC. Tuy vậy chỉ LightGBM được tinh chỉnh siêu tham số, nên bảng này có lợi cho nó. MLP và Random Forest quá sát nhau để kết luận mô hình nào hơn.
2. **Chất lượng giảm rõ từ validation sang test:** PR-AUC từ 0,7167 xuống 0,5668. Một phần do concept drift, một phần do validation đã dùng cho dừng sớm và chọn mô hình nên lạc quan; chưa tách được hai phần. Precision của BLOCK chọn ở mức 90% trên validation (đạt 90,0%) chỉ còn 81,9% trên test, tức 325 giao dịch hợp lệ bị chặn.
3. **Ngưỡng REVIEW 0,0011 là mốc xếp hạng, không phải xác suất.** Đây là điểm chi phí thấp nhất trên validation trong giới hạn `decision.max_flag_rate: 0.15`. Tỷ lệ gắn cờ trên validation của model này **chưa kiểm chứng**, nên chưa biết giới hạn đó có ràng buộc hay không; trên test tỷ lệ gắn cờ là 15,7%. Trên test, khoảng 4 trong 5 giao dịch bị gắn cờ là hợp lệ.
4. **Thiếu lịch sử thẻ làm giảm chất lượng mà API không báo.** Với model trước `20261222-170205`, khi không gửi 19 trường lịch sử, PR-AUC test giảm từ 0,5706 xuống 0,5072. Với model hiện tại, mức giảm **chưa kiểm chứng**.
5. **Độ trễ thấp hơn nhiều mục tiêu 100 ms** trên máy đã đo. Qua HTTP, script giả lập đo được p50 12,9 ms, p95 14,8 ms (3.000 giao dịch, 20 rps). Chưa đo lại trên máy 2 CPU của bản trước (87,9 ms), nên hai con số không so sánh trực tiếp được.

Phân tích công bằng trên dữ liệu thật: [docs/03_responsible_ai.md](docs/03_responsible_ai.md).

## Giới hạn đã biết

1. **Đặc trưng C\*, D\*, V\* của IEEE-CIS là số liệu tổng hợp do Vesta tính sẵn**, và 19 đặc trưng lịch sử thẻ được tính lúc đọc dữ liệu. API giả định bên gọi gửi kèm các giá trị này và không cảnh báo khi thiếu. Hệ thống thật cần feature store trực tuyến; đồ án không xây phần đó.
2. **Drift của nhóm lịch sử thẻ chưa được giám sát.** `fe_card1_days_since_first` có PSI 5,46 giữa train và test, trong khi nó thuộc nhóm đặc trưng quan trọng nhất. `DriftMonitor` chỉ theo dõi bảy đặc trưng khác và điểm số.
3. **Chênh lệch công bằng:** cả sáu thuộc tính đại diện vượt quy ước của đồ án. Dataset không có thuộc tính nhân khẩu học nên không kết luận được gì hơn.
4. **Chỉ LightGBM được tinh chỉnh**; một tập validation dùng chung cho dừng sớm, chọn mô hình và chọn ngưỡng.
5. **API chỉ phục vụ LR, Random Forest hoặc LightGBM.** Image API không có PyTorch và GRU cần kho lịch sử giao dịch. Nếu MLP hoặc GRU thắng, lệnh train báo lỗi và lưu model vào `artifacts/rejected`. `/explain` chỉ hoạt động với LightGBM, mô hình khác trả 501.
6. **Điểm số chưa được hiệu chỉnh xác suất**, không nên đọc điểm 0,3 là "30% khả năng gian lận".
7. **Phiên bản thư viện.** Bảng kết quả dùng model huấn luyện trong Docker với bản ghim trong `requirements*.txt` (image Python 3.13). Model trước `20261222-170205` được đo bằng phiên bản cũ hơn bản ghim (Python 3.12.6, pandas 2.2.3, numpy 2.0.2, scikit-learn 1.5.2, LightGBM 4.7.0, PyTorch 2.4.1). Với bản ghim, test đạt 95/95 và Docker image đã build và chạy end-to-end (`docs/07_verification_log.md`). `scipy` chưa được ghim: bản 1.18.1 từng làm một test trượt trước khi test được sửa.
8. **Notebook không được lint**: `notebooks/` được loại khỏi ruff vì notebook cũ `fraud_detection_end_to_end.ipynb` có lỗi có sẵn, nên notebook mới `fraud_detection_team_end_to_end.ipynb` cũng không được lint. CI chạy xanh cả bốn job; độ phủ kiểm thử 97%.
9. **Thời gian chạy báo cáo RAI khác nhau nhiều giữa các môi trường.** Trong Docker trên Apple M5 (10 CPU), `python -m fraud.responsible.report` chạy xong trong 141 giây với model hiện tại (2.393 cây), gồm SHAP trên 5.000 giao dịch (`docs/07_verification_log.md`). Chạy trực tiếp trên Apple M3 với model trước (3.331 cây), phần SHAP chưa xong sau hơn 18 phút. Trong notebook của nhóm, SHAP cho 2.000 giao dịch mất 632 giây; môi trường chạy notebook không được ghi lại. Chưa xác định nguyên nhân chênh lệch.
10. **Notebook cũ `fraud_detection_end_to_end.ipynb` không chạy lại được với code hiện tại**; giữ lại để tham khảo.
11. **"Real-time" ở đây là REST đồng bộ cộng script phát lại giao dịch**, không phải streaming (Kafka/Flink).
12. **API chạy một worker**: cửa sổ drift, bộ đệm feedback và counter Prometheus nằm trong bộ nhớ tiến trình. Mở rộng ngang cần chuyển trạng thái ra Redis hoặc tính drift ngoài luồng.
13. **Nhãn feedback trong demo đến ngay lập tức**; thực tế chargeback đến sau nhiều ngày đến nhiều tuần.
14. Chưa có versioning dữ liệu bằng DVC và chưa có retraining tự động; hiện chỉ ghi fingerprint dữ liệu vào từng run MLflow.
