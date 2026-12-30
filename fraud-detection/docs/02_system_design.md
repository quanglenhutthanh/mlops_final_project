# B. Thiết kế hệ thống và kiến trúc

## 1. Kiến trúc tổng thể

```mermaid
flowchart TB
    subgraph Offline["Huấn luyện (offline, theo lô)"]
        RAW[(data/raw<br/>IEEE-CIS CSV)] --> ING[Ingest<br/>ingest.py]
        ING --> VAL[Data validation<br/>validate.py]
        VAL --> SPLIT[Chia theo thời gian<br/>70 / 10 / 20]
        SPLIT --> FE[FeatureBuilder<br/>builder.py]
        FE --> CL[LR, Random Forest, LightGBM<br/>classical.py]
        FE --> DL[MLP, GRU<br/>deep.py]
        CL --> BEST[Chọn PR-AUC validation cao nhất]
        DL --> BEST
        BEST --> EVAL[Đánh giá + chọn ngưỡng<br/>evaluate.py]
        EVAL --> GATE{Quality gates}
    end

    GATE -- đạt --> ART[(artifacts/model<br/>model.joblib + metadata.json)]
    GATE -- không đạt --> REJ[(artifacts/rejected)]
    GATE -- mọi lần train --> TRK[MLflow tracking]
    GATE -- chỉ khi đạt --> REG[MLflow registry<br/>alias champion]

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
| Ingest | `data/ingest.py` | Đọc 431 cột, nối bảng identity, sắp theo thời gian, thêm lịch sử thẻ, chia theo thời gian, tính fingerprint dữ liệu | Không sửa giá trị dữ liệu |
| Lịch sử thẻ | `features/history.py` | 19 đặc trưng về các giao dịch trước đó của cùng khách (`uid`) và cùng mã thẻ (`card1`) | Không nhìn giao dịch cùng thời điểm, tương lai hay nhãn |
| Data validation | `data/validate.py` | Lỗi schema, khóa trùng, miền giá trị hoặc nhãn thì dừng pipeline; tỷ lệ gian lận bất thường hoặc cột thiếu quá nhiều thì chỉ cảnh báo | Không tự sửa dữ liệu xấu |
| FeatureBuilder | `features/builder.py` | Biến dữ liệu thô thành 325 đặc trưng; trạng thái học từ tập train (cột V giữ lại, mã hóa, tần suất) | Không nhìn nhãn |
| Mô hình cổ điển | `models/classical.py` | LR, Random Forest, LightGBM | Không chọn ngưỡng |
| Mô hình nơ-ron | `models/deep.py` | MLP và GRU bằng PyTorch, chỉ nạp khi huấn luyện | Không được API phục vụ |
| Tiền xử lý số | `models/preprocess.py` | Điền thiếu, chuẩn hóa, cờ thiếu cho các mô hình không nhận NaN | |
| FraudModel | `models/ensemble.py` | Gói toàn bộ từ dữ liệu thô đến điểm, quyết định và giải thích trong một đối tượng tuần tự hóa được | Không biết gì về HTTP |
| Evaluate | `models/evaluate.py` | Sáu metric so sánh, chi phí kỳ vọng, chọn hai ngưỡng | |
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
    A[train_transaction.csv<br/>train_identity.csv] --> B[Đọc 431 cột + nhãn]
    B --> C{Validation đạt?}
    C -- không --> X[Dừng, báo lỗi]
    C -- có --> D[Sắp theo TransactionDT,<br/>thêm 19 đặc trưng lịch sử]
    D --> E1[train 70%]
    D --> E2[val 10%]
    D --> E3[test 20%]
    E1 --> F[fit FeatureBuilder và năm mô hình]
    E2 --> G[early stopping, chọn model, chọn ngưỡng,<br/>phân phối tham chiếu cho drift]
    E3 --> I[báo cáo chỉ số cuối, đo độ trễ,<br/>quality gates]
    F --> G --> I --> J[metadata.json + MLflow]
```

Vì sao chia ba phần theo thời gian:

- Chia ngẫu nhiên làm rò rỉ thông tin tương lai (cùng thẻ, cùng đợt gian lận xuất hiện ở cả train và test) và che mất concept drift. Chia theo thời gian mô phỏng đúng cách model được dùng: học quá khứ, dự đoán tương lai.
- Một tập validation dùng chung cho dừng sớm, chọn mô hình và chọn ngưỡng, để dành 70% dữ liệu cho huấn luyện. Tập `test` dùng để báo cáo và kiểm tra quality gate, không dùng để huấn luyện, chọn mô hình hay chọn ngưỡng.
- Điểm yếu: số trên validation lạc quan. PR-AUC của LightGBM là 0,7191 trên validation và 0,5706 trên test; khoảng cách này gồm cả drift lẫn phần lạc quan, chưa tách được.
- Lịch sử thẻ được tính trên cả bảng trước khi chia, nhưng mỗi dòng chỉ nhìn các dòng có thời điểm nhỏ hơn hẳn và không dùng nhãn, nên không rò rỉ (`tests/unit/test_history.py`).
- Các giao dịch trùng thời điểm được sắp bằng thuật toán không ổn định của pandas, để khớp thí nghiệm pilot. Thứ tự trong nhóm trùng có thể khác khi đổi phiên bản thư viện.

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
        M->>M: FeatureBuilder.transform → mô hình được chọn (LightGBM)
        M-->>A: điểm
        A->>A: so với ngưỡng REVIEW / BLOCK
        A->>D: observe(giao dịch, điểm)
        A-->>C: 200 {fraud_probability, decision, model_version}
    end
    P->>A: GET /metrics mỗi 15 giây
    C->>A: POST /feedback (nhãn xác nhận, đến sau)
```

### 3.3 Vòng phản hồi cho concept drift

1. `DriftMonitor` giữ 1000 giao dịch gần nhất, cứ 100 giao dịch tính lại PSI cho điểm số và bảy đặc trưng (số tiền, C1, D1, dist1, ProductCD, card6, DeviceType) so với phân phối của tập validation. Nhóm lịch sử thẻ chưa được giám sát, dù `fe_card1_days_since_first` có PSI 5,46 giữa train và test.
2. Prometheus bắn `FraudFeatureDrift` hoặc `FraudScoreDrift` khi PSI trên 0,2 trong 5 phút; `FraudLiveRecallLow` khi recall từ nhãn phản hồi dưới 0,5.
3. Kỹ sư ML điều tra theo runbook ([04_user_guide.md](04_user_guide.md)), huấn luyện lại trên dữ liệu mới, quality gate quyết định có thay model hay không, rồi gọi `/model/reload`.

PSI chỉ phát hiện thay đổi phân phối đầu vào và điểm số. Concept drift thuần túy (cùng đầu vào nhưng quan hệ với nhãn thay đổi) chỉ lộ ra qua recall/precision từ nhãn phản hồi, vốn đến trễ. Hai tín hiệu bổ sung cho nhau, không thay thế nhau.

## 4. Lựa chọn công nghệ

| Lớp | Chọn | Lý do | Phương án đã cân nhắc |
|---|---|---|---|
| Mô hình được phục vụ | LightGBM | PR-AUC validation cao nhất trong năm mô hình; xử lý giá trị thiếu sẵn có, suy luận CPU nhanh, có TreeSHAP tích hợp | LR, Random Forest, MLP, GRU: đã train và so sánh, xem README |
| Mạng nơ-ron | PyTorch, chỉ trong `requirements-train.txt` | Cần cho MLP và GRU; không đưa vào image API nên image phục vụ vẫn nhỏ | Phục vụ cả MLP/GRU (thêm PyTorch vào image, GRU còn cần kho lịch sử giao dịch) |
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
| Một `FeatureBuilder` cho cả huấn luyện và phục vụ, điền thẳng vào ma trận numpy | Không lệch train/serve; p95 của cả đường suy luận 5,1 ms trên Apple M3 | Không tính được lịch sử thẻ từ một dòng đơn lẻ, bên gọi phải gửi kèm | Khi chạy thật: thêm kho lịch sử thẻ cập nhật theo từng giao dịch |
| Model nạp từ file dùng chung | Không phụ thuộc MLflow lúc chạy; MLflow sập thì API vẫn phục vụ | Phải gọi `/model/reload` sau khi train; registry và file có thể lệch nhau | Khi có nhiều môi trường: API tải theo alias `champion` từ registry lúc khởi động |
| SQLite cho MLflow | Không cần thêm container cơ sở dữ liệu | Không chịu được nhiều người ghi đồng thời | Khi cả nhóm dùng chung: PostgreSQL và object storage |

### 5.2 Chi phí

- Toàn bộ stack phục vụ và giám sát chạy trên một máy CPU, không dịch vụ trả phí. Huấn luyện đủ năm mô hình mất khoảng 22 phút trên Apple M3 (MLP và GRU dùng GPU tích hợp).
- Dùng thêm cột V, identity và lịch sử thẻ thì tốn bộ nhớ và payload hơn: bộ nhớ đỉnh khi train khoảng 10 GB, và API nhận tới 452 trường, trong đó chỉ hai trường bắt buộc. Bộ lọc tương quan giữ 196 trong 339 cột V.
- Hai ngưỡng quyết định chuyển chi phí giữa hai bên: hạ ngưỡng REVIEW thì giảm gian lận lọt nhưng tăng chi phí nhân sự kiểm tra. Ngưỡng được chọn bằng cách tối thiểu tổng chi phí trên validation với giả định chi phí khai báo trong cấu hình.

### 5.3 Độ phức tạp

- **Một mô hình thắng so với kết hợp nhiều mô hình.** Pipeline train năm mô hình nhưng chỉ lưu và phục vụ mô hình có PR-AUC validation cao nhất, nên đường suy luận và phần giải thích đơn giản. Bản trước dùng stacking chỉ hơn LightGBM 0,004 PR-AUC trên test (theo README bản đó) mà phải bảo trì thêm hai mô hình.
- **Mô hình thắng phải phục vụ được.** Nếu MLP hoặc GRU thắng, lệnh train báo lỗi và lưu vào `artifacts/rejected`, vì image API không có PyTorch và GRU cần lịch sử giao dịch. Muốn vẫn có model để phục vụ thì chạy lại với `--set model.candidates=[lr,random_forest,lightgbm]`.
- **Ba mức quyết định so với hai.** Thêm mức REVIEW phản ánh quy trình thật (có người kiểm tra) và cho phép chỉ tự động chặn khi precision cao; đổi lại phải vận hành hàng đợi kiểm tra, nằm ngoài phạm vi đồ án.
- **Quality gate cứng.** Model không đạt ngưỡng được lưu sang `artifacts/rejected` và lệnh train trả mã lỗi, nên CI và người vận hành biết ngay. Rủi ro: ngưỡng đặt sai sẽ chặn cả model tốt; có cờ `--no-gate` cho trường hợp cần ghi đè có chủ ý.

### 5.4 Các rủi ro thiết kế chưa giải quyết

1. Phụ thuộc vào đặc trưng tổng hợp do bên gọi cung cấp (C\*, D\*, V\* và 19 đặc trưng lịch sử thẻ). Nếu bên gọi tính sai, trễ hoặc không gửi, API không báo lỗi. Riêng việc không gửi lịch sử thẻ làm PR-AUC test giảm từ 0,5706 xuống 0,5072.
2. Bảng tần suất được đóng băng tại thời điểm huấn luyện nên cũ dần. Các đặc trưng lịch sử như số ngày từ lần đầu thấy thẻ tự tăng khi dữ liệu dài thêm, nên trôi mạnh theo thời gian và chưa được giám sát.
3. Kẻ gian có thể dò ngưỡng nếu được gọi `/explain` tự do. Trong triển khai thật, `/explain` chỉ dành cho nội bộ.
