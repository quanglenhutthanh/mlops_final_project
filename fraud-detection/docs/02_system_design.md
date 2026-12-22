# B. Thiết kế hệ thống và kiến trúc

## 1. Kiến trúc tổng thể

```mermaid
flowchart TB
    subgraph Offline["Huấn luyện (offline, theo lô)"]
        RAW[(data/raw<br/>IEEE-CIS CSV)] --> ING[Ingest<br/>ingest.py]
        ING --> VAL[Data validation<br/>validate.py]
        VAL --> SPLIT[Chia theo thời gian<br/>60 / 10 / 10 / 20]
        SPLIT --> FE[FeatureBuilder<br/>builder.py]
        FE --> GBM[LightGBM]
        FE --> IF[Isolation Forest]
        FE --> AE[Autoencoder]
        GBM --> META[Stacking meta-learner]
        IF --> META
        AE --> META
        META --> EVAL[Đánh giá + chọn ngưỡng<br/>evaluate.py]
        EVAL --> GATE{Quality gates}
    end

    GATE -- đạt --> ART[(artifacts/model<br/>model.joblib + metadata.json)]
    GATE -- không đạt --> REJ[(artifacts/rejected)]
    EVAL --> MLF[MLflow server<br/>tracking + model registry]

    subgraph Online["Phục vụ (online)"]
        CLI[Hệ thống thanh toán<br/>hoặc simulator] -->|POST /predict| API[FastAPI<br/>app.py]
        ART --> API
        API -->|quyết định| CLI
        CLI -->|POST /feedback nhãn xác nhận| API
        API --> DRIFT[DriftMonitor<br/>PSI cửa sổ trượt]
    end

    subgraph Obs["Giám sát"]
        API -->|/metrics| PROM[Prometheus]
        PROM --> RULES[Alert rules]
        PROM --> GRAF[Grafana dashboard]
    end

    RULES -. cảnh báo drift / recall thấp .-> OPS[Kỹ sư ML huấn luyện lại]
    OPS -.-> ING
```

## 2. Thành phần và trách nhiệm

| Thành phần | File | Trách nhiệm | Không làm |
|---|---|---|---|
| Ingest | `data/ingest.py` | Đọc đúng các cột cần dùng, nối bảng identity, chia theo thời gian, tính fingerprint dữ liệu | Không sửa giá trị dữ liệu |
| Data validation | `data/validate.py` | Kiểm tra schema, khóa trùng, miền giá trị, tỷ lệ gian lận, tỷ lệ thiếu; lỗi thì dừng pipeline | Không tự sửa dữ liệu xấu |
| FeatureBuilder | `features/builder.py` | Biến dữ liệu thô thành 54 đặc trưng; trạng thái học từ tập train (mã hóa, tần suất, trung bình số tiền theo thẻ) | Không nhìn nhãn |
| AnomalyScorer | `models/anomaly.py` | Isolation Forest và autoencoder học trên giao dịch hợp lệ | Không ra quyết định |
| FraudModel | `models/ensemble.py` | Gói toàn bộ từ dữ liệu thô đến điểm, quyết định và giải thích trong một đối tượng tuần tự hóa được | Không biết gì về HTTP |
| Evaluate | `models/evaluate.py` | PR-AUC, ROC-AUC, recall tại FPR 1%, chi phí kỳ vọng, chọn hai ngưỡng | |
| Train | `models/train.py` | Điều phối pipeline, quality gates, lưu artifact, ghi MLflow, đăng ký model | |
| API | `serving/app.py`, `schemas.py` | Kiểm tra đầu vào, chấm điểm, giải thích, nhận feedback, xuất metrics | Không huấn luyện |
| Metrics | `monitoring/metrics.py` | Định nghĩa metric Prometheus cấp hệ thống và cấp model | |
| Drift | `monitoring/drift.py` | PSI giữa cửa sổ trượt và phân phối tham chiếu | Không tự huấn luyện lại |
| Responsible AI | `responsible/` | Chỉ số công bằng theo nhóm, SHAP toàn cục và cục bộ, sinh báo cáo | |
| MLflow | dịch vụ `mlflow` | Lưu tham số, chỉ số, artifact; registry với alias `champion` | |
| Prometheus, Grafana | `monitoring/` | Thu thập, lưu chuỗi thời gian, đánh giá luật cảnh báo, hiển thị | |

Nguyên tắc thiết kế chính: **một đối tượng `FraudModel` duy nhất được dùng ở cả huấn luyện, đánh giá, API và báo cáo**. Đặc trưng không bao giờ được tính bằng hai đoạn code khác nhau, nên loại bỏ được lệch train/serve; có test khẳng định chấm một dòng đơn lẻ cho kết quả bằng chấm dòng đó trong lô.

## 3. Luồng dữ liệu

### 3.1 Luồng huấn luyện

```mermaid
flowchart LR
    A[train_transaction.csv<br/>train_identity.csv] --> B[Đọc 45 cột thô + nhãn]
    B --> C{Validation đạt?}
    C -- không --> X[Dừng, báo lỗi]
    C -- có --> D[Sắp theo TransactionDT]
    D --> E1[train 60%]
    D --> E2[val_a 10%]
    D --> E3[val_b 10%]
    D --> E4[test 20%]
    E1 --> F[fit FeatureBuilder, LightGBM,<br/>Isolation Forest, Autoencoder]
    E2 --> G[early stopping + fit meta-learner]
    E3 --> H[chọn model, chọn ngưỡng,<br/>phân phối tham chiếu cho drift]
    E4 --> I[báo cáo chỉ số cuối, đo độ trễ]
    F --> G --> H --> I --> J[metadata.json + MLflow]
```

Vì sao chia bốn phần theo thời gian:

- Chia ngẫu nhiên làm rò rỉ thông tin tương lai (cùng thẻ, cùng đợt gian lận xuất hiện ở cả train và test) và che mất concept drift. Chia theo thời gian mô phỏng đúng cách model được dùng: học quá khứ, dự đoán tương lai.
- Meta-learner học trên `val_a`; việc chọn giữa LightGBM và ensemble cùng với chọn ngưỡng làm trên `val_b`, phần dữ liệu meta-learner chưa thấy. Tập `test` chỉ dùng để báo cáo.
- Điểm yếu còn lại: early stopping của LightGBM và meta-learner cùng dùng `val_a`, nên điểm ensemble trên `val_a` hơi lạc quan. Việc chọn model không dùng `val_a` nên không bị ảnh hưởng.

### 3.2 Luồng suy luận

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant M as FraudModel
    participant D as DriftMonitor
    participant P as Prometheus
    C->>A: POST /predict (JSON giao dịch)
    A->>A: Pydantic kiểm tra kiểu, miền giá trị, trường lạ
    alt payload sai
        A-->>C: 422 + chi tiết lỗi
    else hợp lệ
        A->>M: predict_proba(1 dòng)
        M->>M: FeatureBuilder.transform → LightGBM (→ anomaly + meta nếu champion là ensemble)
        M-->>A: điểm
        A->>A: so với ngưỡng REVIEW / BLOCK
        A->>D: observe(giao dịch, điểm)
        A-->>C: 200 {fraud_probability, decision, model_version}
    end
    P->>A: GET /metrics mỗi 15 giây
    C->>A: POST /feedback (nhãn xác nhận, đến sau)
```

### 3.3 Vòng phản hồi cho concept drift

1. `DriftMonitor` giữ 1000 giao dịch gần nhất, cứ 100 giao dịch tính lại PSI cho điểm số và bảy đặc trưng (số tiền, C1, D1, dist1, ProductCD, card6, DeviceType) so với phân phối của `val_b`.
2. Prometheus bắn `FraudFeatureDrift` hoặc `FraudScoreDrift` khi PSI trên 0,2 trong 5 phút; `FraudLiveRecallLow` khi recall từ nhãn phản hồi dưới 0,5.
3. Kỹ sư ML điều tra theo runbook ([04_user_guide.md](04_user_guide.md)), huấn luyện lại trên dữ liệu mới, quality gate quyết định có thay model hay không, rồi gọi `/model/reload`.

PSI chỉ phát hiện thay đổi phân phối đầu vào và điểm số. Concept drift thuần túy (cùng đầu vào nhưng quan hệ với nhãn thay đổi) chỉ lộ ra qua recall/precision từ nhãn phản hồi, vốn đến trễ. Hai tín hiệu bổ sung cho nhau, không thay thế nhau.

## 4. Lựa chọn công nghệ

| Lớp | Chọn | Lý do | Phương án đã cân nhắc |
|---|---|---|---|
| Mô hình giám sát | LightGBM | Xử lý giá trị thiếu sẵn có, mạnh trên dữ liệu bảng, suy luận CPU nhanh, có TreeSHAP tích hợp | XGBoost (tương đương, không khác biệt đáng kể); mạng nơ-ron (kém hơn trên dữ liệu bảng, khó giải thích hơn) |
| Phát hiện bất thường | Isolation Forest | Không cần nhãn, bắt được kiểu gian lận chưa từng thấy | One-Class SVM (không co giãn được tới vài trăm nghìn dòng) |
| Autoencoder | MLP bottleneck của scikit-learn | Không thêm framework nặng vào image, suy luận cỡ mili giây | PyTorch (linh hoạt hơn nhưng image lớn hơn nhiều và thêm bề mặt bảo trì) |
| Kết hợp | Stacking bằng logistic regression | Đơn giản, ít tham số, khó overfit trên tập validation nhỏ | Trung bình có trọng số (phải tự dò trọng số); đưa điểm bất thường làm đặc trưng cho GBM (khó tách đóng góp) |
| Theo dõi thí nghiệm | MLflow | Yêu cầu của đề; tracking và registry trong một công cụ, tự host được | Weights & Biases (dịch vụ ngoài) |
| API | FastAPI + Pydantic | Kiểm tra đầu vào khai báo, tự sinh OpenAPI/Swagger | Flask (phải tự viết validation và tài liệu) |
| Đóng gói | Docker + Compose | Yêu cầu của đề; chạy lại được trên máy người chấm | Kubernetes (quá mức cho một máy) |
| Giám sát | Prometheus + Grafana | Yêu cầu của đề; mô hình pull đơn giản, dashboard và luật cảnh báo quản lý bằng file | |
| Drift | PSI tự cài đặt | Khoảng 60 dòng code, không thêm phụ thuộc, đưa thẳng thành gauge Prometheus | Evidently (đầy đủ hơn nhưng nặng và sinh báo cáo theo lô, không hợp với gauge thời gian thực) |
| Kiểm tra dữ liệu | Hàm kiểm tra tự viết | Mười mấy luật, kết quả là dataclass dễ test | Great Expectations, Pandera (đáng dùng khi số luật và số bảng tăng) |
| CI/CD | GitHub Actions + GHCR | Yêu cầu của đề; miễn phí cho repo công khai | |

## 5. Phân tích đánh đổi

### 5.1 Khả năng mở rộng

| Quyết định | Được | Mất | Khi nào phải đổi |
|---|---|---|---|
| API một worker, trạng thái trong bộ nhớ | Đơn giản, metric và drift nhất quán | Thông lượng giới hạn ở một tiến trình (vài chục request mỗi giây trên máy thử); mất bộ đệm feedback khi khởi động lại | Khi cần nhiều bản sao: chuyển bộ đệm feedback sang Redis, tính drift bằng job riêng đọc log dự đoán |
| Tính đặc trưng bằng pandas cho từng request | Cùng một code với huấn luyện, không lệch train/serve | Chi phí cố định khoảng vài chục mili giây mỗi request, chiếm phần lớn độ trễ | Khi cần p95 dưới 20 ms: viết đường suy luận bằng numpy thuần cho một dòng, giữ test so khớp với đường pandas |
| Model nạp từ file dùng chung | Không phụ thuộc MLflow lúc chạy; MLflow sập thì API vẫn phục vụ | Phải gọi `/model/reload` sau khi train; registry và file có thể lệch nhau | Khi có nhiều môi trường: API tải theo alias `champion` từ registry lúc khởi động |
| SQLite cho MLflow | Không cần thêm container cơ sở dữ liệu | Không chịu được nhiều người ghi đồng thời | Khi cả nhóm dùng chung: PostgreSQL và object storage |

### 5.2 Chi phí

- Toàn bộ stack chạy trên một máy CPU, không GPU, không dịch vụ trả phí.
- Bỏ 339 cột V giảm bộ nhớ và thời gian huấn luyện, giữ payload API ở 45 trường; đổi lại là mất một phần độ chính xác so với các lời giải dùng toàn bộ cột.
- Hai ngưỡng quyết định chuyển chi phí giữa hai bên: hạ ngưỡng REVIEW thì giảm gian lận lọt nhưng tăng chi phí nhân sự kiểm tra. Ngưỡng được chọn bằng cách tối thiểu tổng chi phí trên validation với giả định chi phí khai báo trong cấu hình.

### 5.3 Độ phức tạp

- **Ensemble so với một model.** Stacking thêm hai model và một meta-learner phải bảo trì, và tăng độ trễ. Vì vậy pipeline chỉ chọn ensemble khi PR-AUC trên `val_b` cao hơn LightGBM ít nhất 0,002; nếu không thì phục vụ riêng LightGBM và bỏ qua hai model bất thường trên đường suy luận. Các model không giám sát vẫn được huấn luyện và ghi chỉ số để so sánh. Trên IEEE-CIS, ensemble được chọn vì hơn LightGBM 0,009 PR-AUC trên `val_b` (0,004 trên test), trong khi Isolation Forest và autoencoder đứng riêng gần như ngẫu nhiên (ROC-AUC 0,51 và 0,44). Lợi ích nhỏ so với chi phí độ trễ; nếu ưu tiên độ trễ, nâng ngưỡng chọn ensemble trong `train.py` để phục vụ riêng LightGBM là lựa chọn hợp lý.
- **Ba mức quyết định so với hai.** Thêm mức REVIEW phản ánh quy trình thật (có người kiểm tra) và cho phép chỉ tự động chặn khi precision cao; đổi lại phải vận hành hàng đợi kiểm tra, nằm ngoài phạm vi đồ án.
- **Quality gate cứng.** Model không đạt ngưỡng được lưu sang `artifacts/rejected` và lệnh train trả mã lỗi, nên CI và người vận hành biết ngay. Rủi ro: ngưỡng đặt sai sẽ chặn cả model tốt; có cờ `--no-gate` cho trường hợp cần ghi đè có chủ ý.

### 5.4 Các rủi ro thiết kế chưa giải quyết

1. Phụ thuộc vào đặc trưng tổng hợp do bên gọi cung cấp (C\*, D\*). Nếu bên gọi tính sai hoặc trễ, model nhận dữ liệu khác lúc huấn luyện mà API không tự phát hiện được ngoài tín hiệu drift.
2. Trung bình số tiền theo thẻ được đóng băng tại thời điểm huấn luyện; thẻ mới dùng trung bình toàn cục. Đặc trưng này cũ dần theo thời gian.
3. Kẻ gian có thể dò ngưỡng nếu được gọi `/explain` tự do. Trong triển khai thật, `/explain` chỉ dành cho nội bộ.
