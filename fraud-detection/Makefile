.PHONY: help install data-sample data-download train report serve test lint up down train-docker simulate simulate-drift dashboard

PY ?= python
export PYTHONPATH := src

help:  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

install:  ## install dev dependencies
	$(PY) -m pip install -r requirements-dev.txt

data-sample:  ## generate synthetic data with the IEEE-CIS schema (demo/CI only)
	$(PY) -m fraud.data.synthetic --rows 30000 --out data/raw

data-download:  ## download IEEE-CIS from Kaggle (needs ~/.kaggle/kaggle.json and accepted competition rules)
	bash scripts/download_data.sh

train:  ## train, evaluate, gate and log to MLflow
	$(PY) -m fraud.models.train

report:  ## fairness + explainability report into reports/
	$(PY) -m fraud.responsible.report

serve:  ## run the API locally on :8000
	$(PY) -m uvicorn fraud.serving.app:app --host 0.0.0.0 --port 8000

test:  ## run all tests with coverage
	$(PY) -m pytest --cov --cov-report=term-missing --cov-fail-under=80

lint:  ## static checks
	$(PY) -m ruff check .

dashboard:  ## regenerate the Grafana dashboard JSON
	$(PY) scripts/build_dashboard.py

up:  ## start api + mlflow + prometheus + grafana
	docker compose up -d --build

down:  ## stop the stack
	docker compose down

train-docker:  ## train inside the stack (logs to the MLflow service), then hot-reload the API
	docker compose run --build --rm trainer
	curl -fsS -X POST http://localhost:8000/model/reload

simulate:  ## replay test-window transactions against the API
	$(PY) scripts/simulate_stream.py --rps 20 --limit 3000

simulate-drift:  ## same, with data drift injected halfway (triggers drift alerts)
	$(PY) scripts/simulate_stream.py --rps 20 --limit 3000 --drift
