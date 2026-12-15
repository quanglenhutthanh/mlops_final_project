"""Khung: đọc được config.yaml và import được mọi module trong src/."""
from __future__ import annotations

import importlib
import pkgutil

import pytest

import src
from src.config import ROOT, load_config


def _all_modules() -> list[str]:
    return sorted(m.name for m in pkgutil.walk_packages(src.__path__, prefix="src."))


def test_load_default_config(cfg):
    assert cfg.source == (ROOT / "config.yaml").resolve()
    assert cfg.columns.target == "isFraud"
    assert cfg.columns.time == "TransactionDT"
    assert cfg.paths.raw_dir.is_absolute()


def test_split_fractions_sum_to_one(cfg):
    s = cfg.split
    assert s.train + s.validation + s.test == pytest.approx(1.0)


def test_overrides_reproduce_pilot_split():
    cfg = load_config(overrides={"split": {"train": 0.8, "validation": 0.2, "test": 0.0}})
    assert (cfg.split.train, cfg.split.validation, cfg.split.test) == (0.8, 0.2, 0.0)


def test_validation_section(cfg):
    v = cfg.validation
    assert isinstance(v.strict_columns, bool)
    assert 0 < v.fraud_rate_min < v.fraud_rate_max < 1
    cfg2 = load_config(overrides={"validation": {"strict_columns": True}})
    assert cfg2.validation.strict_columns is True


def test_validation_unknown_key_rejected():
    with pytest.raises(ValueError, match="sai cấu trúc"):
        load_config(overrides={"validation": {"max_gap": 1}})


def test_bad_split_rejected():
    with pytest.raises(ValueError, match="Tổng tỉ lệ"):
        load_config(overrides={"split": {"train": 0.8, "validation": 0.3, "test": 0.0}})


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="sai cấu trúc"):
        load_config(overrides={"quality_gate": {"min_pr_aux": 0.5}})


def test_env_var_selects_config(tmp_path, monkeypatch):
    text = (ROOT / "config.yaml").read_text(encoding="utf-8").replace("seed: 42", "seed: 7")
    path = tmp_path / "other.yaml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("FRAUD_CONFIG", str(path))
    assert load_config().seed == 7


def test_src_has_expected_modules():
    expected = {
        "src.config", "src.pipeline",
        "src.data.ingest", "src.data.schema", "src.data.validate", "src.data.split",
        "src.features.preprocess", "src.features.build", "src.features.state",
        "src.model.train", "src.model.evaluate", "src.model.explain", "src.model.fairness",
        "src.api.app", "src.api.schemas", "src.api.service", "src.api.metrics",
        "src.monitoring.drift",
    }
    assert expected <= set(_all_modules())


@pytest.mark.parametrize("name", _all_modules())
def test_module_imports(name):
    importlib.import_module(name)


def test_pipeline_cli_parses_steps():
    from src.pipeline import parse_args

    args = parse_args(["--steps", "ingest,validate"])
    assert args.steps == ("ingest", "validate")
    with pytest.raises(SystemExit):
        parse_args(["--steps", "ingest,khong_co"])


def test_pipeline_cli_default_steps_skip_unimplemented():
    from src.pipeline import parse_args

    assert parse_args([]).steps == ("ingest", "validate", "split", "features", "train", "evaluate", "drift")


def test_parse_overrides_builds_nested_dict():
    from src.config import parse_overrides

    got = parse_overrides(["split.train=0.8", "split.validation=0.2", "split.test=0.0",
                           "model.params.n_estimators=50", "features.vreduce.enabled=false",
                           "paths.artifacts_dir=artifacts/x"])
    assert got == {"split": {"train": 0.8, "validation": 0.2, "test": 0.0},
                   "model": {"params": {"n_estimators": 50}},
                   "features": {"vreduce": {"enabled": False}},
                   "paths": {"artifacts_dir": "artifacts/x"}}
    cfg = load_config(overrides=got)
    assert cfg.split.test == 0.0 and cfg.model.params["n_estimators"] == 50
    assert cfg.model.params["num_leaves"] == 255  # khoá không ghi đè giữ nguyên
    assert cfg.features.vreduce.enabled is False


@pytest.mark.parametrize("item", ["split.train", "=0.8", "split..train=0.8"])
def test_parse_overrides_rejects_bad_items(item):
    from src.config import parse_overrides

    with pytest.raises(ValueError, match="khoá.con=giá_trị"):
        parse_overrides([item])


def test_mlflow_env_var_takes_priority(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example:5000")
    assert load_config().mlflow.tracking_uri == "http://mlflow.example:5000"
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    assert load_config().mlflow.tracking_uri == "mlruns"
