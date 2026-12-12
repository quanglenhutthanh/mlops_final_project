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
