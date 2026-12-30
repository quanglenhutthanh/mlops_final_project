# Kiến trúc hệ thống phát hiện gian lận

Tài liệu này mô tả kiến trúc của hệ thống trong `fraud-detection/`: các thành phần, luồng dữ liệu, cách triển khai và các đánh đổi chính. Mọi đường dẫn code bên dưới tính từ `fraud-detection/`.

Phần phân tích đầy đủ nằm ở [fraud-detection/docs/02_system_design.md](fraud-detection/docs/02_system_design.md). Bài toán, yêu cầu và chỉ số thành công nằm ở [01_problem_definition.md](fraud-detection/docs/01_problem_definition.md).

## 1. Tổng quan

Hệ thống chấm điểm từng giao dịch thẻ và trả về một trong ba quyết định: `APPROVE`, `REVIEW` (chuyển người kiểm tra) hoặc `BLOCK`. Kiến trúc gồm ba phần:

- **Huấn luyện (offline):** đọc dữ liệu IEEE-CIS, tạo 325 đặc trưng, train năm mô hình, giữ mô hình tốt nhất nếu qua được quality gate.
- **Phục vụ (online):** API FastAPI nạp mô hình từ file và chấm điểm.
- **Giám sát:** Prometheus thu metric và đánh giá luật cảnh báo, Grafana hiển thị.

```mermaid
flowchart TB
    subgraph Offline["Huấn luyện (offline)"]
        RAW[(IEEE-CIS CSV)] --> ING[Ingest]
        ING --> VAL[Kiểm tra dữ liệu]
        VAL --> SPLIT[Chia theo thời gian<br/>70 / 10 / 20]
        SPLIT --> FE[FeatureBuilder<br/>325 đặc trưng]
        FE --> TR[Train LR, Random Forest,<br/>LightGBM, MLP, GRU]
        TR --> SEL[Chọn PR-AUC validation cao nhất,<br/>chọn hai ngưỡng]
        SEL --> GATE{Quality gates}
    end

    GATE -- đạt --> ART[(artifacts/model)]
    GATE -- không đạt --> REJ[(artifacts/rejected)]
    GATE -- mọi lần train --> TRK[MLflow tracking]
    GATE -- chỉ khi đạt --> REG[MLflow registry<br/>alias champion]

    subgraph Online["Phục vụ (online)"]
        CLI[Hệ thống thanh toán<br/>hoặc simulator] -->|POST /predict| API[FastAPI]
        ART --> API
        API -->|điểm + quyết định| CLI
        CLI -->|POST /feedback| API
        API --> DRIFT[DriftMonitor<br/>PSI cửa sổ trượt]
    end

    subgraph Obs["Giám sát"]
        PROM[Prometheus] --> RULES[Luật cảnh báo]
        PROM --> GRAF[Grafana]
    end

    PROM -->|GET /metrics| API
    RULES -.->|kỹ sư ML điều tra, train lại| ING
```

## 2. Thành phần

| Thành phần | Vị trí | Trách nhiệm |
|---|---|---|
| Ingest | `src/fraud/data/ingest.py` | Đọc và nối bảng transaction với identity, sắp theo thời gian, chia tập |
| Kiểm tra dữ liệu | `src/fraud/data/validate.py` | Lỗi schema, khóa trùng, miền giá trị hoặc nhãn thì dừng pipeline; tỷ lệ gian lận bất thường hoặc cột thiếu quá nhiều thì chỉ cảnh báo |
| Lịch sử thẻ | `src/fraud/features/history.py` | 19 đặc trưng về các giao dịch trước đó của cùng khách hoặc cùng mã thẻ, chỉ nhìn quá khứ |
| FeatureBuilder | `src/fraud/features/builder.py` | Biến dữ liệu thô thành 325 đặc trưng, dùng chung cho train và serve |
| Mô hình | `src/fraud/models/classical.py`, `deep.py` | LR, Random Forest, LightGBM; MLP và GRU |
| FraudModel | `src/fraud/models/ensemble.py` | Gói tạo đặc trưng, chấm điểm, quyết định và giải thích trong một đối tượng |
| Train và đánh giá | `src/fraud/models/train.py`, `evaluate.py` | Điều phối pipeline, chọn ngưỡng theo chi phí, quality gate, ghi MLflow |
| API | `src/fraud/serving/` | Kiểm tra đầu vào, chấm điểm, giải thích, nhận phản hồi, xuất metric |
| Drift và metric | `src/fraud/monitoring/` | PSI giữa cửa sổ trượt và phân phối tham chiếu; định nghĩa metric Prometheus |
| Responsible AI | `src/fraud/responsible/` | Chỉ số công bằng theo nhóm, SHAP, sinh báo cáo |
| Cấu hình | `configs/config.yaml` | Cách chia, tham số mô hình, giả định chi phí, quality gate |

## 3. Luồng dữ liệu

### 3.1 Huấn luyện

1. Đọc CSV trong `data/raw`, nối bảng, thêm 19 đặc trưng lịch sử thẻ.
2. Kiểm tra chất lượng dữ liệu. Có lỗi thì dừng; cảnh báo thì ghi log và chạy tiếp.
3. Chia theo thời gian: 70% đầu để train, 10% để dừng sớm, chọn mô hình và chọn ngưỡng, 20% cuối (test) để báo cáo và kiểm tra quality gate. Tập test không dùng để train, chọn mô hình hay chọn ngưỡng. Không chia ngẫu nhiên vì sẽ rò rỉ thông tin tương lai và che mất concept drift.
4. Fit `FeatureBuilder` và năm mô hình trên tập train.
5. Giữ mô hình có PR-AUC validation cao nhất, chọn ngưỡng `REVIEW` và `BLOCK`.
6. Quality gate: PR-AUC từ 0,40 và ROC-AUC từ 0,85 trên tập test, p95 không quá 100 ms, và mô hình thắng phải phục vụ được (MLP hoặc GRU thắng thì trượt, vì image API không có PyTorch và GRU cần lịch sử giao dịch). Đạt thì ghi vào `artifacts/model`; không đạt thì ghi vào `artifacts/rejected`, trả mã lỗi và mô hình đang phục vụ không bị ghi đè.
7. Ghi tham số, chỉ số và mô hình vào MLflow ở mọi lần train, kể cả khi trượt gate. Chỉ mô hình đạt gate mới được đăng ký vào registry với alias `champion`.

### 3.2 Suy luận

```mermaid
sequenceDiagram
    participant C as Bên gọi
    participant A as FastAPI
    participant M as FraudModel
    participant D as DriftMonitor
    participant P as Prometheus
    C->>A: POST /predict
    A->>A: Pydantic kiểm tra đầu vào
    alt không hợp lệ
        A-->>C: 422 + chi tiết lỗi
    else hợp lệ
        A->>M: tạo đặc trưng, chấm điểm
        M-->>A: điểm
        A->>D: ghi nhận giao dịch và điểm
        A-->>C: 200, điểm + quyết định + phiên bản mô hình
    end
    P->>A: GET /metrics mỗi 15 giây
    C->>A: POST /feedback khi có nhãn xác nhận
```

| Endpoint | Việc |
|---|---|
| `POST /predict`, `POST /predict/batch` | Chấm một giao dịch, hoặc tối đa 1000 giao dịch |
| `POST /explain` | Đóng góp của từng đặc trưng (TreeSHAP, chỉ với LightGBM) |
| `POST /feedback` | Nhận nhãn xác nhận để tính recall và precision thực tế |
| `GET /model/info`, `POST /model/reload` | Xem mô hình đang phục vụ, nạp mô hình mới |
| `GET /health`, `GET /ready`, `GET /metrics` | Kiểm tra sống, kiểm tra sẵn sàng, metric |

Khi đặt `API_KEY`, các endpoint `POST` yêu cầu header `X-API-Key`. Chi tiết: [05_api.md](fraud-detection/docs/05_api.md).

### 3.3 Vòng phản hồi

`DriftMonitor` tính PSI cho điểm số và bảy đặc trưng trên 1000 giao dịch gần nhất. PSI trên 0,2 kéo dài 5 phút thì Prometheus bật cảnh báo. Kỹ sư ML điều tra theo runbook trong [04_user_guide.md](fraud-detection/docs/04_user_guide.md), train lại nếu cần rồi gọi `/model/reload`. Việc train lại chưa tự động.

## 4. Triển khai

Toàn bộ chạy bằng Docker Compose (`docker-compose.yml`) trên một máy:

| Dịch vụ | Cổng trên máy | Image | Ghi chú |
|---|---|---|---|
| `api` | 8000 | `docker/Dockerfile.api` | Chỉ có thư viện phục vụ, chạy bằng user không phải root |
| `mlflow` | 5001 | `docker/Dockerfile.train` | Lưu bằng SQLite trên volume |
| `prometheus` | 9090 | `prom/prometheus` | Mười luật cảnh báo |
| `grafana` | 3000 | `grafana/grafana` | Dashboard nạp sẵn từ file |
| `trainer` | | `docker/Dockerfile.train` | Chạy theo lệnh |
| `simulator` | | `docker/Dockerfile.train` | Chạy theo lệnh, phát lại giao dịch để demo |

`trainer` ghi mô hình vào thư mục `artifacts/`, `api` đọc thư mục đó ở chế độ chỉ đọc. API không phụ thuộc MLflow lúc chạy.

**CI/CD** (`.github/workflows/ci.yml` ở gốc repo) có bốn job nối tiếp: lint và test, train thử trên dữ liệu giả, build và thử container, rồi đẩy image API lên GHCR khi push vào `main`. Triển khai lên máy chủ vẫn làm thủ công. Chi tiết: [06_testing_cicd.md](fraud-detection/docs/06_testing_cicd.md).

## 5. Lựa chọn công nghệ

| Lớp | Chọn | Lý do chính |
|---|---|---|
| Mô hình phục vụ | LightGBM | PR-AUC validation cao nhất trong năm mô hình, xử lý giá trị thiếu sẵn, suy luận CPU nhanh, có TreeSHAP |
| Theo dõi thí nghiệm | MLflow | Tracking và registry trong một công cụ, tự host được |
| API | FastAPI + Pydantic | Kiểm tra đầu vào khai báo, tự sinh Swagger tại `/docs` |
| Đóng gói | Docker + Compose | Đủ cho một máy; Kubernetes là quá mức với quy mô này |
| Giám sát | Prometheus + Grafana | Dashboard và luật cảnh báo quản lý bằng file |
| CI/CD | GitHub Actions + GHCR | Nằm cùng nơi với code |

## 6. Đánh đổi chính

| Quyết định | Được | Mất |
|---|---|---|
| Phục vụ một mô hình thay vì kết hợp nhiều mô hình | Suy luận và giải thích đơn giản | Có thể mất một ít PR-AUC so với stacking |
| Một `FraudModel` dùng ở cả train và serve | Không lệch đặc trưng giữa hai phía | Bên gọi phải gửi sẵn lịch sử thẻ |
| API một worker, trạng thái trong bộ nhớ | Metric và drift nhất quán, không cần Redis | Không mở rộng ngang được; khởi động lại thì mất bộ đệm phản hồi |
| Nạp mô hình từ file thay vì từ registry | MLflow sập thì API vẫn chạy | Phải gọi `/model/reload`; file và registry có thể lệch nhau |
| Ba mức quyết định thay vì hai | Chỉ tự động chặn khi precision cao | Cần đội kiểm tra thủ công cho mức `REVIEW` |
| Quality gate cứng | Mô hình kém không vào được phục vụ | Đặt ngưỡng sai sẽ chặn cả mô hình tốt |

## 7. Giới hạn

- API không tự tính 19 đặc trưng lịch sử thẻ và không cảnh báo khi bên gọi không gửi. Hệ thống thật cần feature store trực tuyến.
- Drift của nhóm lịch sử thẻ chưa được giám sát.
- "Thời gian thực" ở đây là REST đồng bộ, không phải streaming.
- Chưa có Alertmanager: cảnh báo chỉ hiện trên trang Alerts của Prometheus.

Danh sách đầy đủ: mục "Giới hạn đã biết" trong [fraud-detection/README.md](fraud-detection/README.md).
