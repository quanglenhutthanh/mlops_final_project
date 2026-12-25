# D. Kiểm thử và CI/CD

## 1. Chiến lược kiểm thử

Mọi test dùng dữ liệu giả cùng schema IEEE-CIS (sinh trong `tests/conftest.py`) và **một model thật cỡ nhỏ** huấn luyện một lần cho cả phiên test. Không mock model: test API chạy đúng đường code sẽ chạy khi triển khai.

| Loại (yêu cầu đề) | Thư mục | Kiểm tra điều gì | Ví dụ |
|---|---|---|---|
| Unit test thành phần lõi | `tests/unit` | Feature engineering, lịch sử thẻ không nhìn tương lai và không dùng nhãn, chia dữ liệu, chỉ số, chọn ngưỡng, PSI, chỉ số công bằng, nạp cấu hình | Chấm một dòng đơn lẻ cho đặc trưng bằng chấm trong lô; danh mục chưa gặp không gây lỗi; PSI bằng 0 khi phân phối giống nhau |
| Integration test API | `tests/integration/test_api.py` | Hợp đồng của từng endpoint, mã lỗi, xác thực, metric, drift, trạng thái chưa có model | Sáu loại payload sai đều nhận 422; batch khớp với gọi lẻ; gửi đủ trường thì điểm khớp pipeline offline; `/explain` trả 501 khi mô hình không phải LightGBM; gửi 60 giao dịch lệch phân phối thì gauge PSI vượt 0,2 |
| Integration test pipeline | `tests/integration/test_pipeline.py` | Lệnh train đầu-cuối, ghi MLflow, đăng ký model, sinh báo cáo Responsible AI, quality gate | Gate trượt thì model nằm ở `rejected`, model phục vụ không bị ghi đè |
| Data quality test | `tests/data_quality` | Bộ kiểm tra dữ liệu chấp nhận dữ liệu tốt và gọi tên đúng từng lỗi | Thiếu cột bắt buộc, trùng mã giao dịch, số tiền không dương, nhãn không nhị phân, chỉ một lớp |
| Model validation test | `tests/model_validation` | Hành vi model phải có trước khi triển khai | Tốt hơn baseline ngẫu nhiên ít nhất 5 lần về PR-AUC; đủ sáu metric cho cả năm mô hình; mô hình được chọn có PR-AUC validation cao nhất; MLP/GRU thắng thì bị đưa vào `rejected`; phục vụ không cần PyTorch; bất biến với mã giao dịch và thứ tự dòng; tăng tín hiệu rủi ro thì điểm tăng; chịu được thiếu trường; ngân sách độ trễ; lưu và nạp lại cho cùng kết quả |

Chạy:

```bash
make test                          # toàn bộ, kèm độ phủ, yêu cầu tối thiểu 80%
pytest -m data_quality             # chỉ một nhóm: data_quality, model_validation, integration
make lint
```

Trạng thái hiện tại: **95/95 test đạt, độ phủ 97%** (mức tối thiểu 80%), lint sạch, trên bộ thư viện ghim trong `requirements*.txt`: Python 3.13.18 trên GitHub Actions (độ phủ 97,14%) và Python 3.14.2 trên macOS (97,22%). Chi tiết lần kiểm chứng: `docs/07_verification_log.md`.

Hai tầng kiểm định model, dễ nhầm:

- **Model validation test** (pytest) chạy trên dữ liệu giả, kiểm tra *hành vi* và chạy ở mọi commit.
- **Quality gates** (`configs/config.yaml`, thực thi trong `train.py`) kiểm tra *chỉ số trên dữ liệu thật* ở mỗi lần huấn luyện: PR-AUC, ROC-AUC, độ trễ p95.

Ngoài ra `train.py` luôn chạy kiểm tra chất lượng dữ liệu trên dữ liệu thật trước khi huấn luyện và lưu kết quả vào `metadata.json`.

## 2. Pipeline GitHub Actions

File: `.github/workflows/ci.yml`. Chạy trên mọi pull request và mọi lần push vào `main`.

```mermaid
flowchart LR
    A[lint-and-test<br/>ruff + pytest + độ phủ ≥ 80%] --> B[train-smoke<br/>dữ liệu giả → train → quality gates → báo cáo RAI]
    B --> C[docker<br/>kiểm tra compose + promtool,<br/>build image, smoke test container]
    C --> D[publish<br/>đẩy image API lên GHCR<br/>chỉ trên main]
```

| Job | Việc làm | Chặn merge khi |
|---|---|---|
| `lint-and-test` | `ruff check`, toàn bộ pytest với độ phủ | Lỗi lint, test trượt, độ phủ dưới 80% |
| `train-smoke` | Sinh dữ liệu giả, chạy `fraud.models.train` và `fraud.responsible.report`, lưu model làm artifact | Pipeline lỗi hoặc quality gate trượt |
| `docker` | `docker compose config`, `promtool check config` (gồm cả luật cảnh báo), build và chạy container API với model của job trước, gọi `/ready`, `/predict`, `/metrics` | Cấu hình sai, image không build được, container không phục vụ được |
| `publish` | Build và đẩy `ghcr.io/<owner>/<repo>/fraud-api` với tag `latest` và mã commit | Chỉ chạy khi push vào `main` và ba job trước đều đạt |

Phần "CD" dừng ở việc phát hành image. Triển khai lên máy chủ chưa tự động: người vận hành kéo image và chạy `docker compose up -d`.

## 3. Giới hạn

- Thư mục `notebooks/` được loại khỏi ruff (`extend-exclude` trong `pyproject.toml`) vì notebook cũ `fraud_detection_end_to_end.ipynb` có lỗi lint có sẵn; `src`, `tests`, `scripts` đều được lint.
- Workflow nằm ở gốc repo (`.github/workflows/ci.yml`) và chạy trong thư mục `fraud-detection/`. Cả bốn job đã chạy xanh trên `main`, job `publish` đẩy `ghcr.io/quanglenhutthanh/mlops_final_project/fraud-api` lên GHCR.
- `scipy` không được ghim trực tiếp (đến qua scikit-learn/LightGBM); bản 1.18 từng làm một test trượt, xem `docs/07_verification_log.md`.
- CI huấn luyện trên dữ liệu giả vì dữ liệu Kaggle không được phép phân phối lại và quá lớn cho runner. CI chứng minh pipeline chạy được, không chứng minh model tốt.
- Chưa có test tải (load test) tự động; độ trễ chỉ được đo bằng simulator và histogram Prometheus.
- Chưa có test cho dashboard Grafana ngoài việc file JSON được sinh từ code.
