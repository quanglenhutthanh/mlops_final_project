# Kế hoạch thực hiện pipeline

Kế hoạch này chuyển thiết kế trong [ARCHITECTURE.md](ARCHITECTURE.md) thành các giai đoạn làm việc. Mỗi giai đoạn có đầu ra cụ thể và tiêu chí hoàn thành kiểm tra được.

## 1. Phạm vi

- **Làm:** pipeline dữ liệu → huấn luyện → triển khai → giám sát cho bài toán phát hiện gian lận IEEE-CIS, đủ các mục A–F của đề bài DDM501.
- **Không làm:** train lại tự động theo cảnh báo, streaming (Kafka), Kubernetes, feature store chuyên dụng. Các mục này chỉ nêu trong báo cáo như hướng mở rộng.

## 2. Cấu trúc thư mục đích

```
.
├── config.yaml                  # tham số dữ liệu, feature, mô hình, ngưỡng cổng chất lượng
├── Makefile                     # make data | train | test | up
├── requirements.txt             # production (ghim phiên bản, pandas<3)
├── requirements-dev.txt         # test, lint, notebook
├── src/
│   ├── config.py                # đọc config.yaml
│   ├── pipeline.py              # chạy các bước theo thứ tự: python -m src.pipeline
│   ├── data/
│   │   ├── ingest.py            # đọc nguồn, nối bảng, ghi Parquet + manifest
│   │   ├── schema.py            # hợp đồng dữ liệu (pandera), dùng chung với API
│   │   ├── validate.py          # lỗi cứng / cảnh báo, báo cáo kiểm tra
│   │   └── split.py             # chia train / validation / test theo thời gian
│   ├── features/
│   │   ├── preprocess.py        # từ common/preprocess.py
│   │   ├── build.py             # từ pilot/features.py (FEPipeline)
│   │   └── state.py             # lịch sử uid/card1: bản trong bộ nhớ và bản Redis
│   ├── model/
│   │   ├── train.py             # LightGBM, dừng sớm, log MLflow
│   │   ├── evaluate.py          # metric + cổng chất lượng (thoát mã 1 nếu không đạt)
│   │   ├── explain.py           # SHAP
│   │   └── fairness.py          # so sánh theo nhóm
│   ├── api/
│   │   ├── app.py               # FastAPI: /predict, /feedback, /health, /metrics
│   │   ├── schemas.py           # Pydantic request / response
│   │   ├── service.py           # nạp mô hình, tính feature online, dự đoán
│   │   └── metrics.py           # số đo Prometheus
│   └── monitoring/
│       └── drift.py             # PSI so với mốc từ tập train
├── tests/
│   ├── fixtures/                # dữ liệu giả lập nhỏ, cùng schema
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_api.py
├── scripts/
│   ├── make_fixture.py          # sinh dữ liệu giả lập cho test
│   └── replay.py                # phát lại giao dịch và nhãn để demo
├── notebooks/
│   └── kaggle_train.ipynb       # vỏ mỏng: clone repo, cài thư viện, chạy pipeline
├── docker/
│   └── Dockerfile.api
├── docker-compose.yml           # api, redis, mlflow, prometheus, grafana
├── monitoring/
│   ├── prometheus.yml
│   ├── alert_rules.yml
│   └── grafana/                 # datasource + dashboard dạng file
└── .github/workflows/
    ├── ci.yml
    ├── train.yml
    └── cd.yml
```

`common/`, `pilot/` và các notebook ở gốc repo được giữ nguyên làm hồ sơ thử nghiệm. Code cần dùng được sao chép sang `src/`, để notebook pilot vẫn chạy lại được.

## 3. Các giai đoạn

| # | Giai đoạn | Đầu ra | Tiêu chí hoàn thành |
|---|---|---|---|
| 0 | Khung và cấu hình | Cây thư mục, `config.yaml`, requirements đã ghim, Makefile, ruff, script sinh fixture | `ruff check .` và `pytest` chạy được (test rỗng) |
| 1 | Dữ liệu | `ingest`, `schema`, `validate`, `split`; `test_data.py` | Chạy trên dữ liệu thật ra Parquet + manifest; dữ liệu hỏng cố ý bị chặn |
| 2 | Feature | `preprocess`, `build`, `state`; `test_features.py` | Feature tính từng dòng qua `state` bằng feature tính theo batch; không dùng dữ liệu tương lai |
| 3 | Huấn luyện | `train`, `evaluate`, `pipeline`; `test_model.py`; log MLflow | Tái lập `combo_4` trên validation (PR-AUC ≈ 0,62, lệch ≤ 0,005); cổng chất lượng thoát mã 1 khi hạ ngưỡng thử |
| 4 | API | FastAPI + Redis; `test_api.py`; Dockerfile | Điểm từ API bằng điểm offline trên cùng chuỗi giao dịch; đầu vào sai trả 422 |
| 5 | Compose và giám sát | `docker-compose.yml`, Prometheus, Grafana, luật cảnh báo, `drift.py`, `replay.py` | `docker compose up` dựng đủ 5 dịch vụ; script phát lại làm dashboard có số và kích được ít nhất một cảnh báo |
| 6 | CI/CD | `ci.yml`, `train.yml`, `cd.yml`; máy ảo production | Pull request chạy CI xanh; merge vào `main` tự triển khai; workflow train chạy được notebook Kaggle và tạo Release |
| 7 | Responsible AI | Báo cáo SHAP, fairness theo nhóm, ghi chú quyền riêng tư | Có hình và bảng số từ mô hình đã phát hành |
| 8 | Tài liệu | README, ARCHITECTURE (thêm tech stack và trade-off), CONTRIBUTING, slide | Người ngoài nhóm dựng được hệ thống theo README |

## 4. Thứ tự và phụ thuộc

- Đường chính: 0 → 1 → 2 → 3 → 4 → 5.
- Giai đoạn 6 bắt đầu ngay sau giai đoạn 0 với CI tối thiểu (lint + test), rồi thêm dần mỗi khi một giai đoạn xong.
- Giai đoạn 7 làm song song được ngay khi giai đoạn 3 xong.
- Giai đoạn 8 viết dần, chốt sau cùng.

## 5. Rủi ro chính

| Rủi ro | Cách giảm |
|---|---|
| Feature online (Redis) lệch feature offline | Một lớp `state` dùng chung cho cả hai; test so sánh từng dòng với batch ở giai đoạn 2 và 4 |
| Con số 0,62 lạc quan vì validation đã dùng để chọn cấu hình | Tách thêm tập test cuối ở giai đoạn 1; cổng chất lượng dùng tập test |
| Kích hoạt Kaggle từ Actions phức tạp | Phương án lùi: chạy notebook bằng tay, tải mô hình về và tạo Release thủ công |
| Mô hình ~3.400 cây làm API chậm | Đo độ trễ ở giai đoạn 4; nếu cần thì giảm số cây hoặc dùng cấu hình `combo_1` |
| Lệch phiên bản thư viện giữa Kaggle, CI và image | Một `requirements.txt` ghim phiên bản, cài lại ở cả ba nơi |

## 6. Quyết định cần chốt trước khi dựng khung

1. **Nhánh làm việc:** tạo nhánh mới từ `main` cho phần pipeline, hay làm tiếp trên `pilot-experiments`.
2. **Code cũ:** giữ nguyên `common/` và `pilot/` (sao chép sang `src/`), hay chuyển hẳn sang `src/`.
3. **Nhà cung cấp máy ảo:** cần chốt trước giai đoạn 6.
4. **Phân công:** ai nhận giai đoạn nào, ghi vào CONTRIBUTING.md.

## 7. Bước tiếp theo: dựng khung (giai đoạn 0)

Tạo cây thư mục ở mục 2, mỗi module có docstring và chữ ký hàm nhưng chưa có logic; kèm `config.yaml`, hai file requirements, Makefile, cấu hình ruff, và CI tối thiểu. Chưa di chuyển logic từ `common/` hay `pilot/`.
