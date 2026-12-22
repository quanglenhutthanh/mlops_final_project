"""End-to-end pipeline tests: CLI training, quality gates, MLflow logging, Responsible-AI report."""

import json

import pytest
import yaml

from fraud.models import train as train_module
from fraud.responsible import report as report_module

pytestmark = pytest.mark.integration


@pytest.fixture()
def cfg_file(config, tmp_path):
    cfg = json.loads(json.dumps(config))
    cfg["artifacts"] = {"model_dir": str(tmp_path / "artifacts" / "model"), "report_dir": str(tmp_path / "reports")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_training_cli_logs_to_mlflow_and_writes_report(cfg_file, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)
    assert train_module.main(["--config", str(cfg_file)]) == 0
    metadata = json.loads((tmp_path / "artifacts" / "model" / "metadata.json").read_text())
    assert metadata["quality_gates"]["passed"] is True

    import mlflow
    client = mlflow.MlflowClient(f"sqlite:///{tmp_path}/mlflow.db")
    experiment = client.get_experiment_by_name("fraud-detection")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert "test_champion_pr_auc" in runs[0].data.metrics
    assert runs[0].data.tags["quality_gates"] == "passed"
    assert str(client.get_model_version_by_alias("fraud-detector", "champion").version) == "1"

    monkeypatch.setattr("sys.argv", ["report", "--config", str(cfg_file)])
    report_module.main()
    reports = tmp_path / "reports"
    for name in ("responsible_ai_report.md", "fairness_metrics.csv", "fairness_summary.json", "shap_importance.png"):
        assert (reports / name).exists(), name
    summary = json.loads((reports / "fairness_summary.json").read_text())
    assert {s["attribute"] for s in summary} >= {"card6", "DeviceType", "amount_bucket"}


def test_failing_gates_do_not_replace_serving_model(cfg_file, tmp_path):
    code = train_module.main(["--config", str(cfg_file), "--no-mlflow", "--set", "quality_gates.min_pr_auc=0.9999"])
    assert code == 1
    assert not (tmp_path / "artifacts" / "model" / "model.joblib").exists()
    assert (tmp_path / "artifacts" / "rejected" / "model.joblib").exists()
