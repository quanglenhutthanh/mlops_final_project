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
    F --> T[Huấn luyện: LightGBM + Isolation Forest + Autoencoder + stacking]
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
#    docker compose run --rm trainer python -m fraud.data.synthetic --rows 30000

# 2. Dựng stack: API, MLflow, Prometheus, Grafana
docker compose up -d --build

# 3. Huấn luyện trong stack (ghi vào MLflow), rồi nạp model vào API
docker compose run --rm trainer
curl -X POST http://localhost:8000/model/reload

# 4. Giả lập luồng giao dịch; thêm --drift để kích hoạt cảnh báo drift
docker compose run --rm simulator
docker compose run --rm simulator python scripts/simulate_stream.py --url http://api:8000 --rps 20 --limit 3000 --drift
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

Giá trị trong ví dụ chỉ minh họa định dạng. Tài liệu đầy đủ: [docs/05_api.md](docs/05_api.md).

## Cấu trúc thư mục

```
configs/config.yaml          cấu hình trung tâm (split, model, ngưỡng, quality gates)
src/fraud/
  data/                      ingest.py, validate.py, synthetic.py
  features/builder.py        feature engineering dùng chung cho train và serve
  models/                    anomaly.py, ensemble.py, evaluate.py, train.py
  serving/                   app.py (FastAPI), schemas.py
  monitoring/                metrics.py (Prometheus), drift.py (PSI)
  responsible/               fairness.py, report.py (fairness + SHAP)
scripts/                     download_data.sh, simulate_stream.py, build_dashboard.py
docker/                      Dockerfile.api, Dockerfile.train
monitoring/                  cấu hình Prometheus, alert rules, dashboard Grafana
tests/                       unit, integration, data_quality, model_validation
.github/workflows/ci.yml     lint, test, smoke train, build image, publish
docs/                        tài liệu thiết kế và vận hành
```

## Kết quả

Kết quả trên IEEE-CIS (590.540 giao dịch, 3,50% gian lận), model `20261213-083558-70c978`. Tập test là 20% cuối theo thời gian (118.108 giao dịch, 4.064 ca gian lận). Mọi con số nằm trong `artifacts/model/metadata.json`.

| Mô hình (tập test theo thời gian) | PR-AUC | ROC-AUC | Recall @ FPR 1% |
|---|---|---|---|
| Ngẫu nhiên (baseline = tỷ lệ gian lận) | 0,034 | 0,500 | 0,010 |
| Isolation Forest | 0,036 | 0,510 | 0,010 |
| Autoencoder | 0,030 | 0,443 | 0,010 |
| LightGBM | 0,479 | 0,892 | 0,397 |
| **Stacking ensemble (được chọn)** | **0,483** | **0,892** | **0,406** |

| Chỉ số vận hành của model được chọn (test) | Giá trị |
|---|---|
| Ngưỡng REVIEW 0,460 | precision 16,6%, recall 75,4%, gắn cờ 15,6% giao dịch |
| Ngưỡng BLOCK 0,994 | precision 85,7%, recall 19,6%, chặn 0,8% giao dịch |
| Chi phí kỳ vọng so với không có model | 246.486 USD so với 609.934 USD (giảm 59,6%) |
| Độ trễ suy luận p50 / p95 (máy 2 CPU) | 47,9 ms / 87,9 ms |
| Quality gates (PR-AUC ≥ 0,40, ROC-AUC ≥ 0,85, p95 ≤ 100 ms) | Đạt |

Bốn điều các con số này nói lên:

1. **Hai mô hình không giám sát gần như không phân biệt được gian lận** trên bộ đặc trưng này (ROC-AUC 0,51 và 0,44; autoencoder còn dưới mức ngẫu nhiên, tức gian lận trông "bình thường" hơn giao dịch hợp lệ theo sai số tái tạo). Stacking chỉ thêm 0,004 PR-AUC so với riêng LightGBM, đổi lại độ trễ cao hơn. Đây là kết quả âm tính có giá trị báo cáo, không phải lỗi cài đặt.
2. **Có concept drift thật.** Cùng model, PR-AUC giảm từ 0,574 trên validation xuống 0,483 trên test (ROC-AUC 0,921 xuống 0,892) chỉ sau vài tuần dữ liệu. Precision của BLOCK chọn ở mức 90% trên validation chỉ còn 85,7% trên test.
3. **Ngưỡng REVIEW bị chặn bởi năng lực kiểm tra.** Tối ưu chi phí thuần túy sẽ gắn cờ khoảng 25% giao dịch; cấu hình `decision.max_flag_rate: 0.15` giới hạn ở 15% với chi phí trên validation tăng khoảng 2–3%. Ở mức này vẫn có 5 trong 6 giao dịch bị gắn cờ là hợp lệ.
4. **Độ trễ p95 sát ngưỡng 100 ms** trên máy 2 CPU. Nếu máy demo chậm hơn, quality gate độ trễ có thể trượt; phương án là phục vụ riêng LightGBM (bỏ qua hai mô hình bất thường) hoặc nới `quality_gates.max_p95_latency_ms`.

Phân tích công bằng trên dữ liệu thật: [docs/03_responsible_ai.md](docs/03_responsible_ai.md).

## Giới hạn đã biết

1. **Đặc trưng C\*, D\* của IEEE-CIS là số liệu tổng hợp do Vesta tính sẵn.** API giả định bên gọi gửi kèm các giá trị này. Hệ thống thật cần feature store trực tuyến để tính chúng theo thời gian thực; đồ án không xây phần đó.
2. **"Real-time" ở đây là REST đồng bộ cộng script phát lại giao dịch**, không phải streaming (Kafka/Flink).
3. **API chạy một worker**: cửa sổ drift, bộ đệm feedback và counter Prometheus nằm trong bộ nhớ tiến trình. Mở rộng ngang cần chuyển trạng thái ra Redis hoặc tính drift ngoài luồng.
4. **Điểm số chưa được hiệu chỉnh xác suất** (do dùng trọng số lớp). Ngưỡng quyết định được chọn trên tập validation, không nên đọc điểm 0,3 là "30% khả năng gian lận".
5. **Autoencoder là MLP bottleneck của scikit-learn**, không phải mạng sâu PyTorch, để image phục vụ nhỏ và suy luận nhanh trên CPU.
6. **Fairness chỉ phân tích trên thuộc tính đại diện** vì dataset không có thuộc tính nhân khẩu học.
7. **Nhãn feedback trong demo đến ngay lập tức**; thực tế chargeback đến sau nhiều ngày đến nhiều tuần.
8. Chưa có versioning dữ liệu bằng DVC và chưa có retraining tự động; hiện chỉ ghi fingerprint dữ liệu vào từng run MLflow.
