"""Shared fixtures: synthetic data and one small trained model per test session."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from fraud.config import load_config
from fraud.data.synthetic import make_transactions
from fraud.models.train import train


@pytest.fixture(scope="session")
def raw_data(tmp_path_factory):
    raw_dir = tmp_path_factory.mktemp("raw")
    tx, identity = make_transactions(n=8000, seed=7)
    tx.to_csv(raw_dir / "train_transaction.csv", index=False)
    identity.to_csv(raw_dir / "train_identity.csv", index=False)
    return raw_dir


@pytest.fixture(scope="session")
def config(raw_data):
    return load_config("configs/config.yaml", [
        f"data.raw_dir={raw_data}",
        "model.gbm.n_estimators=150", "model.gbm.learning_rate=0.1", "model.gbm.num_leaves=31",
        "model.gbm.min_child_samples=20", "model.gbm.early_stopping_rounds=30",
        "model.autoencoder.max_iter=10", "model.isolation_forest.n_estimators=50",
    ])


@pytest.fixture(scope="session")
def frame(raw_data, config):
    from fraud.data.ingest import load_raw
    d = config["data"]
    return load_raw(d["raw_dir"], d["transaction_file"], d["identity_file"])


@pytest.fixture(scope="session")
def model(config):
    trained, _ = train(config)
    return trained


@pytest.fixture()
def client(model, monkeypatch):
    from fraud.serving import app as app_module
    monkeypatch.delenv("API_KEY", raising=False)
    app_module.state = app_module.State()
    app_module.state.set_model(model, {"drift_window": 300, "drift_min_samples": 50, "drift_update_every": 25})
    with TestClient(app_module.app) as test_client:
        yield test_client


@pytest.fixture()
def valid_tx():
    return {"TransactionID": "tx-1", "TransactionDT": 90000, "TransactionAmt": 120.5, "ProductCD": "W",
            "card1": 1100, "card4": "visa", "card6": "debit", "P_emaildomain": "gmail.com", "C1": 2, "D1": 30}
