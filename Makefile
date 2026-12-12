# Lệnh chung của dự án. Đổi Python bằng: make PYTHON=python3 test
PYTHON ?= .venv/bin/python

.PHONY: help install fixture data train test lint up down

help:
	@echo "make install  cài requirements-dev.txt vào $(PYTHON)"
	@echo "make fixture  sinh dữ liệu giả lập vào tests/fixtures/raw"
	@echo "make data     ingest + validate + split (giai đoạn 1)"
	@echo "make train    chạy toàn bộ pipeline (giai đoạn 3)"
	@echo "make test     pytest"
	@echo "make lint     ruff check ."
	@echo "make up       docker compose up (giai đoạn 5)"

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

fixture:
	$(PYTHON) scripts/make_fixture.py

data:
	$(PYTHON) -m src.pipeline --steps ingest,validate,split

train:
	$(PYTHON) -m src.pipeline

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

up:
	docker compose up -d --build

down:
	docker compose down
