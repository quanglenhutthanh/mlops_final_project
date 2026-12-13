# Lệnh chung của dự án. Đổi Python bằng: make PYTHON=python3 test
PYTHON ?= .venv/bin/python

.PHONY: help install fixture data data-fixture features features-fixture train test test-realdata lint up down

help:
	@echo "make install  cài requirements-dev.txt vào $(PYTHON)"
	@echo "make fixture  sinh dữ liệu giả lập vào tests/fixtures/raw"
	@echo "make data     ingest + validate + split trên dữ liệu thật (FRAUD_RAW_DIR, ieee-fraud-detection/ hoặc .zip)"
	@echo "make data-fixture  như make data nhưng trên dữ liệu giả lập (latest.json sẽ trỏ vào snapshot giả lập)"
	@echo "make features  tính feature không cần fit cho snapshot trong latest.json (giai đoạn 2)"
	@echo "make features-fixture  như make features nhưng trên dữ liệu giả lập"
	@echo "make train    chạy toàn bộ pipeline (giai đoạn 3)"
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
	$(PYTHON) -m src.pipeline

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
