"""Fixture dùng chung: cấu hình thật và dữ liệu giả lập sinh mới cho mỗi phiên test."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.make_fixture import write_fixture
from src.config import Config, load_config

FIXTURE_ROWS = 1000
FIXTURE_SEED = 42


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config()


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Thư mục có `train_transaction.csv` và `train_identity.csv` giả lập."""
    out = tmp_path_factory.mktemp("raw")
    write_fixture(out, n_rows=FIXTURE_ROWS, seed=FIXTURE_SEED)
    return out


@pytest.fixture(scope="session")
def raw_transaction(raw_dir: Path) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "train_transaction.csv")


@pytest.fixture(scope="session")
def raw_identity(raw_dir: Path) -> pd.DataFrame:
    return pd.read_csv(raw_dir / "train_identity.csv")


def make_data_cfg(root: Path, raw: Path, **overrides) -> Config:
    """Config thật nhưng mọi đường dẫn nằm trong `root`; nguồn là `raw` (thư mục hoặc zip)."""
    paths = {
        "raw_dir": str(raw),
        "validated_dir": str(root / "data" / "validated"),
        "quarantine_dir": str(root / "data" / "quarantine"),
        "features_dir": str(root / "data" / "features"),
        "artifacts_dir": str(root / "artifacts"),
        "reports_dir": str(root / "artifacts" / "reports"),
    }
    mlflow = {"tracking_uri": str(root / "mlruns")}  # không ghi vào mlruns/ của repo
    return load_config(overrides={"paths": paths, "mlflow": mlflow, **overrides})


@pytest.fixture
def data_cfg(tmp_path: Path, raw_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """Config cho test chặng dữ liệu: đọc fixture, ghi vào `tmp_path`, bỏ qua `FRAUD_RAW_DIR` của máy."""
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    return make_data_cfg(tmp_path, raw_dir)


@pytest.fixture(scope="session")
def joined(raw_dir: Path) -> pd.DataFrame:
    """Bảng đã nối và ép kiểu từ dữ liệu giả lập (như nội dung `data.parquet`). Đừng sửa tại chỗ."""
    from src.data import ingest

    df, _ = ingest.normalize(ingest.read_raw(raw_dir))
    return df
