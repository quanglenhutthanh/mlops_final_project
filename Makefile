# Lệnh chung của dự án. Đổi Python bằng: make PYTHON=python3 test
PYTHON ?= .venv/bin/python

.PHONY: help install fixture data data-fixture features features-fixture train train-fixture gate serve smoke-api \
	smoke-api-fixture docker-api test test-realdata lint up down

# Chạy thử train + evaluate trên dữ liệu giả lập: ít cây, artifact nằm riêng trong artifacts/fixture, MLflow trong mlruns-fixture
# (backend thư mục của MLflow hỏng nếu đường dẫn có thư mục tên "artifacts"),
# ngưỡng cổng chất lượng đặt 0 (dữ liệu giả lập gần như nhiễu; cổng được kiểm tra trong tests/test_model.py).
FIXTURE_SET = --set paths.artifacts_dir=artifacts/fixture --set paths.reports_dir=artifacts/fixture/reports \
	--set model.params.n_estimators=60 --set model.params.min_child_samples=10 --set model.early_stopping.rounds=10 \
	--set quality_gate.min_pr_auc=0 --set quality_gate.min_roc_auc=0 --set quality_gate.min_recall_at_precision=0

help:
	@echo "make install  cài requirements-dev.txt vào $(PYTHON)"
	@echo "make fixture  sinh dữ liệu giả lập vào tests/fixtures/raw"
	@echo "make data     ingest + validate + split trên dữ liệu thật (FRAUD_RAW_DIR, ieee-fraud-detection/ hoặc .zip)"
	@echo "make data-fixture  như make data nhưng trên dữ liệu giả lập (latest.json sẽ trỏ vào snapshot giả lập)"
	@echo "make features  tính feature không cần fit cho snapshot trong latest.json (giai đoạn 2)"
	@echo "make features-fixture  như make features nhưng trên dữ liệu giả lập"
	@echo "make train    chạy pipeline trên dữ liệu thật: dữ liệu, feature, train, evaluate + cổng chất lượng (~15-20 phút)"
	@echo "make train-fixture  như make train nhưng trên dữ liệu giả lập, ít cây (CI dùng lệnh này)"
	@echo "make gate     chạy lại cổng chất lượng trên báo cáo đánh giá đã có (mã thoát 1 nếu không đạt)"
	@echo "make serve    chạy API cục bộ ở cổng 8000 với artifacts/model (REDIS_URL không đặt -> lịch sử trong bộ nhớ)"
	@echo "make smoke-api  bật API tạm thời với artifacts/model, gọi /health, /predict, /feedback, /metrics"
	@echo "make smoke-api-fixture  như make smoke-api với mô hình giả lập của make train-fixture (CI dùng)"
	@echo "make docker-api  build image API (cần artifacts/model)"
	@echo "make test     pytest (trên dữ liệu giả lập)"
	@echo "make test-realdata  test đọc dữ liệu thật"
	@echo "make lint     ruff check ."
	@echo "make up       docker compose up (giai đoạn 5)"

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

fixture:
	$(PYTHON) scripts/make_fixture.py

data:
	$(PYTHON) -m src.pipeline --steps ingest,validate,split

data-fixture: fixture
	FRAUD_RAW_DIR=tests/fixtures/raw $(PYTHON) -m src.pipeline --steps ingest,validate,split

features:
	$(PYTHON) -m src.pipeline --steps features

features-fixture: data-fixture
	FRAUD_RAW_DIR=tests/fixtures/raw $(PYTHON) -m src.pipeline --steps features

train:
	$(PYTHON) -m src.pipeline --steps ingest,validate,split,features,train,evaluate

train-fixture: features-fixture
	FRAUD_RAW_DIR=tests/fixtures/raw MLFLOW_TRACKING_URI=mlruns-fixture \
		$(PYTHON) -m src.pipeline --steps train,evaluate $(FIXTURE_SET)

gate:
	$(PYTHON) -m src.model.evaluate

serve:
	$(PYTHON) -m uvicorn --factory src.api.app:create_app --host 0.0.0.0 --port 8000

smoke-api:
	$(PYTHON) scripts/smoke_api.py --model-dir artifacts/model

smoke-api-fixture:
	$(PYTHON) scripts/smoke_api.py --model-dir artifacts/fixture/model

docker-api:
	docker build -f docker/Dockerfile.api -t fraud-api .

test:
	$(PYTHON) -m pytest

test-realdata:
	$(PYTHON) -m pytest -m realdata

lint:
	$(PYTHON) -m ruff check .

up:
	docker compose up -d --build

down:
	docker compose down
