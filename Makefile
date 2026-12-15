# Lệnh chung của dự án. Đổi Python bằng: make PYTHON=python3 test
PYTHON ?= .venv/bin/python

.PHONY: help install fixture data data-fixture features features-fixture train train-fixture gate serve smoke-api \
	smoke-api-fixture docker-api test test-realdata lint up down drift-ref replay-demo replay-fixture alerts \
	compose-config check-rules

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
	@echo "make drift-ref  dựng mốc PSI cho artifacts/model (bước drift của pipeline, không train lại)"
	@echo "make up       docker compose up: api, redis, mlflow, prometheus, grafana; chờ đủ năm dịch vụ healthy"
	@echo "make down     dừng Compose (giữ volume)"
	@echo "make replay-demo  phát lại tập test thật vào API (~10 phút): 3.000 bình thường rồi 9.000 lệch"
	@echo "make replay-fixture  phát lại dữ liệu giả lập (make fixture) vào API, không làm lệch"
	@echo "make alerts   cảnh báo đang pending / firing trong Prometheus (qua docker compose exec)"
	@echo "make compose-config  kiểm cú pháp docker-compose.yml (dùng .env.example nếu chưa có .env)"
	@echo "make check-rules  promtool check + unit test luật cảnh báo (chạy promtool trong image Prometheus)"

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
	$(PYTHON) -m src.pipeline --steps ingest,validate,split,features,train,evaluate,drift

train-fixture: features-fixture
	FRAUD_RAW_DIR=tests/fixtures/raw MLFLOW_TRACKING_URI=mlruns-fixture \
		$(PYTHON) -m src.pipeline --steps train,evaluate,drift $(FIXTURE_SET)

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

drift-ref:
	$(PYTHON) -m src.monitoring.drift

# ---- Compose và giám sát (giai đoạn 5) ----
API_URL ?= http://localhost:8000
PROM_IMAGE = prom/prometheus:v3.17.0
COMPOSE_ENV = $(if $(wildcard .env),,--env-file .env.example)

up:
	docker compose $(COMPOSE_ENV) up -d --build --wait

down:
	docker compose $(COMPOSE_ENV) down

# Nhịp 20 gd/s: 3.000 giao dịch khởi động lịch sử (tốc độ tối đa, không gửi nhãn), 3.000 giao dịch bình thường
# (2,5 phút), rồi 9.000 giao dịch lệch (7,5 phút: số tiền x5, bỏ trống mọi cột V). Cảnh báo PSI của
# TransactionAmt bắn ~5 phút sau khi bắt đầu lệch; tỉ lệ ô thiếu cần trung bình 5 phút > 0,65 suốt 5 phút.
replay-demo:
	$(PYTHON) scripts/replay.py --url $(API_URL) --start 3000 --warmup 3000 --limit 12000 --rate 20 \
		--feedback-delay 5 --drift amount,missing --drift-after 3000

replay-fixture:
	$(PYTHON) scripts/replay.py --url $(API_URL) --data tests/fixtures/raw --rate 20 --feedback-delay 2

alerts:
	docker compose $(COMPOSE_ENV) exec prometheus wget -qO- http://127.0.0.1:9090/api/v1/alerts

compose-config:
	docker compose $(COMPOSE_ENV) config --quiet

check-rules:
	docker run --rm -v "$(CURDIR)/monitoring:/monitoring:ro" --entrypoint promtool $(PROM_IMAGE) \
		check rules /monitoring/alert_rules.yml
	docker run --rm -v "$(CURDIR)/monitoring:/monitoring:ro" -w /monitoring/tests --entrypoint promtool $(PROM_IMAGE) \
		test rules alert_rules_test.yml
	docker run --rm -v "$(CURDIR)/monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
		-v "$(CURDIR)/monitoring/alert_rules.yml:/etc/prometheus/alert_rules.yml:ro" --entrypoint promtool $(PROM_IMAGE) \
		check config /etc/prometheus/prometheus.yml
