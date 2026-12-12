# Kiến trúc hệ thống

Tài liệu này mô tả thiết kế **đề xuất** cho hệ thống phát hiện gian lận giao dịch (IEEE-CIS), theo yêu cầu của đồ án DDM501. Phần lớn các thành phần dưới đây chưa được cài đặt; hiện repo mới có phần thử nghiệm mô hình trong `common/` và `pilot/`.

Các sơ đồ viết bằng Mermaid, GitHub hiển thị trực tiếp.

## Mục lục

1. [Kiến trúc hệ thống](#1-kiến-trúc-hệ-thống)
2. [Tổng quan pipeline](#2-tổng-quan-pipeline)
3. [Chặng dữ liệu](#3-chặng-dữ-liệu)
4. [Chặng huấn luyện](#4-chặng-huấn-luyện)
5. [Chặng triển khai](#5-chặng-triển-khai)
6. [Chặng giám sát](#6-chặng-giám-sát)
7. [Ánh xạ sang công cụ của dự án](#7-ánh-xạ-sang-công-cụ-của-dự-án)

## 1. Kiến trúc hệ thống

Hệ thống chia theo ba nơi chạy: Kaggle lo huấn luyện, GitHub lo kiểm thử và đóng gói, một máy ảo chạy Docker Compose lo phục vụ và giám sát.

```mermaid
flowchart TB
    subgraph KAGGLE["Kaggle: huấn luyện"]
        direction LR
        k1["Dữ liệu IEEE-CIS<br/>Gắn sẵn vào notebook"] --> k2["Notebook train<br/>Clone repo, chạy pipeline"] --> k3["Kết quả train<br/>Mô hình + metrics"]
    end

    subgraph GITHUB["GitHub"]
        direction LR
        g1["Repo + Actions<br/>CI, CD, kích hoạt train"] --> g2["Image trên GHCR<br/>API + mô hình"]
        g3["Release mô hình<br/>Bản đã qua cổng"] --> g2
    end

    subgraph VM["VM production (Docker Compose)"]
        api["API FastAPI<br/>/predict, /feedback"]
        redis["Redis<br/>Lịch sử uid, card1"]
        prom["Prometheus<br/>Metrics + alert rules"]
        graf["Grafana<br/>Dashboard"]
        mlflow["MLflow<br/>Tracking + registry"]
        api <--> redis
        api --> prom --> graf
    end

    client["Client<br/>Script phát lại"] --> api
    g1 -- "kích hoạt" --> k2
    k3 -- "mô hình" --> g3
    k3 -- "tham số, metric, artifact" --> mlflow
    g2 -- "triển khai" --> api
```

- **Repo + Actions → Notebook train:** workflow bấm tay dùng Kaggle API để đẩy và chạy notebook; notebook tự clone repo rồi chạy pipeline.
- **Kết quả train → Release mô hình:** chỉ bản qua cổng chất lượng mới được phát hành.
- **Kết quả train → MLflow:** notebook log qua internet về MLflow trên máy ảo.
- **Repo và Release → Image trên GHCR:** khi merge vào `main`, Actions build image chứa code API cùng mô hình đã phát hành.
- **API ↔ Redis:** mỗi lần `/predict` đọc lịch sử của uid/card1 để tính feature, rồi ghi giao dịch mới vào.
- **Cổng mở ra ngoài:** API, Grafana và MLflow (đều cần xác thực); Redis và Prometheus chỉ nằm trong mạng nội bộ của Compose.

## 2. Tổng quan pipeline

Pipeline là một vòng khép kín gồm bốn chặng; cảnh báo ở chặng giám sát quay lại kích hoạt huấn luyện.

```mermaid
flowchart TB
    subgraph DATA["Dữ liệu"]
        direction LR
        d1["Lưu trữ<br/>Raw, validated"] --> d2["Ingestion<br/>Load, kiểm tra"] --> d3["Tiền xử lý<br/>Fit trên train"] --> d4["Feature<br/>Chung code"]
        eda["EDA<br/>Thủ công, ngoài pipeline tự động"] -.-> d3
        eda -.-> d4
    end

    subgraph TRAIN["Huấn luyện"]
        direction LR
        t1["Trigger<br/>Tay, lịch, drift"] --> t2["Train<br/>Log vào tracker"] --> t3["Đánh giá<br/>Cổng chất lượng"] --> t4["Registry<br/>Có phiên bản"]
    end

    subgraph DEPLOY["Triển khai"]
        direction LR
        p1["Build image<br/>Code + mô hình"] --> p2["Smoke test<br/>Chạy thử image"] --> p3["Deploy<br/>Có rollback"] --> p4["API<br/>Nhận request"]
    end

    subgraph MONITOR["Giám sát"]
        direction LR
        m1["Hệ thống<br/>Độ trễ, lỗi"]
        m2["Dữ liệu<br/>Drift, thiếu"]
        m3["Mô hình<br/>Khi nhãn về"]
        m4["Cảnh báo<br/>Vượt ngưỡng"]
    end

    DATA --> TRAIN --> DEPLOY --> MONITOR
    MONITOR -. "cảnh báo kích hoạt train lại" .-> TRAIN
```

- **EDA** nằm ngoài luồng tự động; kết quả của nó là các quyết định được viết thành code (luật kiểm tra dữ liệu, cách xử lý thiếu, danh sách feature).
- **Ba khối Hệ thống, Dữ liệu, Mô hình** là ba tầng giám sát song song, không phải ba bước nối tiếp.
- Sơ đồ lược bớt một đường: request và nhãn thu được ở API cũng quay về vùng lưu trữ để làm dữ liệu cho lần train sau.

## 3. Chặng dữ liệu

Dữ liệu đi qua ba vùng lưu trữ (raw, validated, feature), với một chốt kiểm tra ở giữa để lô lỗi bị cách ly thay vì đi tiếp.

```mermaid
flowchart TB
    s1["Nguồn dữ liệu<br/>File, database, API, stream"]
    s2["Ingestion<br/>Connector, ghi metadata"]
    s3["Vùng raw<br/>Nguyên bản, không sửa"]
    s4["Kiểm tra hợp đồng dữ liệu<br/>Schema, kiểu, ràng buộc"]
    s5["Chuẩn hoá<br/>Lưu vào vùng validated"]
    s6["Tiền xử lý<br/>Giá trị thiếu, mã hoá"]
    s7["Feature engineering<br/>Cùng code với serving"]
    q["Vùng cách ly<br/>Lô không đạt"]
    eda["EDA<br/>Thủ công, ra quyết định"]
    out1["Sang huấn luyện<br/>Ma trận feature"]
    out2["Feature store<br/>Phục vụ lúc serving"]

    s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> s7
    s4 -- "không đạt" --> q
    s5 --> eda
    eda -.-> s6
    eda -.-> s7
    s7 --> out1
    s7 --> out2
```

- **Vùng raw bất biến:** dữ liệu được lưu nguyên bản trước khi kiểm tra, nên luôn xử lý lại được từ đầu.
- **Kiểm tra hợp đồng dữ liệu:** phân biệt lỗi cứng (dừng pipeline) và cảnh báo (cho qua nhưng ghi nhận).
- **Idempotent:** cùng hash đầu vào và cùng config thì chạy lại không tạo bản ghi trùng.
- **Chia tập train/validation/test** nằm giữa chuẩn hoá và tiền xử lý; bộ tiền xử lý và feature chỉ được fit trên tập train.

## 4. Chặng huấn luyện

Một chuỗi bảy bước thẳng, kết thúc bằng cổng chất lượng quyết định mô hình mới được vào registry hay bị loại.

```mermaid
flowchart TB
    t1["Trigger<br/>Tay, lịch, dữ liệu mới, drift"]
    t2["Lấy dữ liệu và code<br/>Cố định phiên bản cả hai"]
    t3["Chia tập dữ liệu<br/>Train, validation, test"]
    t4["Fit tiền xử lý và feature<br/>Chỉ trên tập train"]
    t5["Train và tinh chỉnh<br/>Chọn bằng validation"]
    t6["Đánh giá cuối<br/>Trên tập test, một lần"]
    t7{"Cổng chất lượng<br/>So ngưỡng và mô hình cũ"}
    tracker["Experiment tracker<br/>Tham số, metric, file"]
    ok["Đăng ký registry<br/>Sang triển khai"]
    stop["Dừng<br/>Giữ mô hình cũ"]

    t1 --> t2 --> t3 --> t4 --> t5 --> t6 --> t7
    t4 --> tracker
    t5 --> tracker
    t6 --> tracker
    t7 -- "đạt" --> ok
    t7 -- "không đạt" --> stop
```

- **Train:** nơi duy nhất được dùng để fit bộ tiền xử lý, feature và mô hình.
- **Validation:** dùng để chọn siêu tham số, số vòng lặp, ngưỡng quyết định.
- **Test:** chỉ dùng một lần ở bước đánh giá cuối.
- **CI không train mô hình thật:** CI kiểm tra code trên dữ liệu giả lập nhỏ; train thật là một workflow riêng.

## 5. Chặng triển khai

Có hai chốt chặn: smoke test trước khi image được đẩy đi, và kiểm tra sau triển khai trước khi phiên bản mới nhận toàn bộ lưu lượng.

```mermaid
flowchart TB
    p1["Trigger<br/>CI đạt hoặc mô hình mới"]
    p2["Kiểm tra thay đổi<br/>Không đổi thì bỏ qua"]
    p3["Build image<br/>Code + mô hình, tag commit"]
    p4["Smoke test<br/>Gọi /health và /predict"]
    p5["Đẩy image<br/>Chỉ khi smoke test đạt"]
    p6["Triển khai<br/>Thay container dần dần"]
    p7{"Kiểm tra sau triển khai<br/>Health check, số đo chính"}
    mreg["Model registry<br/>Mô hình đã duyệt"]
    creg["Container registry<br/>Image theo tag"]
    done["Hoàn tất<br/>Nhận hết lưu lượng"]
    rollback["Rollback<br/>Về tag trước"]

    p1 --> p2 --> p3 --> p4 --> p5 --> p6 --> p7
    mreg --> p3
    p5 --> creg
    creg --> p6
    p7 -- "đạt" --> done
    p7 -- "không đạt" --> rollback
```

- **Không train lại:** bước build chỉ lấy mô hình đã duyệt từ model registry.
- **Tag theo commit:** mỗi image là một phiên bản hoàn chỉnh gồm code và mô hình; rollback là triển khai lại tag trước.
- **Kiểm tra thay đổi:** commit chỉ sửa tài liệu hoặc test thì dừng ở bước hai.

## 6. Chặng giám sát

Số đo từ hai nguồn được gom về một kho, nhìn theo ba tầng, rồi tách thành hai đầu ra: dashboard cho người xem và cảnh báo dẫn đến hành động.

```mermaid
flowchart TB
    api["API phục vụ<br/>Metric và log dự đoán"]
    label["Nhãn thật<br/>Về trễ, qua feedback"]
    store["Thu thập và lưu metric<br/>Kho chuỗi thời gian"]

    subgraph TIERS["Ba tầng số đo"]
        direction LR
        m1["Hệ thống<br/>Độ trễ, lỗi"]
        m2["Dữ liệu<br/>Drift, tỉ lệ thiếu"]
        m3["Mô hình<br/>Precision, recall"]
    end

    dash["Dashboard<br/>Xem xu hướng"]
    alert["Luật cảnh báo<br/>Ngưỡng và thời gian vượt"]
    ops["Người vận hành<br/>Theo dõi, điều tra"]
    fix["Xử lý sự cố<br/>Rollback, sửa lỗi"]
    retrain["Train lại<br/>Sang huấn luyện"]

    api --> store
    label --> store
    store --> TIERS
    TIERS --> dash
    TIERS --> alert
    dash --> ops
    alert --> fix
    alert --> retrain
```

- **Tầng dữ liệu là cảnh báo sớm:** tầng mô hình luôn trễ vì chờ nhãn, nên drift đầu vào và phân phối điểm thường báo hiệu vấn đề trước.
- **Luật cảnh báo gồm ngưỡng và thời gian vượt:** chỉ báo khi số đo vượt ngưỡng đủ lâu, tránh báo nhầm vì dao động ngắn.
- **Hai loại hành động:** cảnh báo tầng hệ thống dẫn đến xử lý sự cố; cảnh báo tầng dữ liệu và mô hình dẫn đến train lại.

## 7. Ánh xạ sang công cụ của dự án

| Thành phần trong sơ đồ | Công cụ dự kiến |
|---|---|
| Nguồn dữ liệu, vùng raw | Dataset IEEE-CIS trên Kaggle |
| Kiểm tra hợp đồng dữ liệu | pandera |
| Tiền xử lý | `BasePreprocessor` trong `common/preprocess.py` |
| Feature engineering | `FEPipeline` trong `pilot/features.py` |
| Feature store | Redis (lịch sử theo uid và card1) |
| Nơi huấn luyện | Notebook Kaggle |
| Trigger huấn luyện | Bấm tay qua GitHub Actions |
| Mô hình | LightGBM, cấu hình `combo_4_all_v_reduce` |
| Experiment tracker, model registry | MLflow; bản đã duyệt phát hành thành GitHub Release |
| CI/CD | GitHub Actions |
| Container registry | GHCR |
| API phục vụ | FastAPI |
| Nơi chạy production | Một máy ảo, Docker Compose |
| Thu thập metric, luật cảnh báo | Prometheus |
| Dashboard | Grafana |
