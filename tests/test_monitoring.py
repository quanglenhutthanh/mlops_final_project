"""Cấu hình Compose và giám sát (giai đoạn 5), kiểm không cần Docker.

- Luật cảnh báo và dashboard chỉ dùng số đo mà API thật sự xuất (lấy từ /metrics của app sau một ít request),
  hoặc luật ghi định nghĩa trong `alert_rules.yml`.
- Đủ ba tầng (hệ thống, dữ liệu, mô hình); mỗi luật có ngưỡng, `for`, mức độ, mô tả.
- Compose: đủ năm dịch vụ, image ghim phiên bản, có healthcheck, Redis / Prometheus không mở cổng, mật khẩu
  lấy từ biến môi trường có trong `.env.example`.
Cú pháp PromQL và hành vi của luật được promtool kiểm (`make check-rules`, chạy trong CI).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client import generate_latest

from src.api import metrics as m
from src.config import ROOT
from src.monitoring import drift

MON = ROOT / "monitoring"
RULES = MON / "alert_rules.yml"
DASHBOARD = MON / "grafana" / "dashboards" / "fraud-monitoring.json"
TIERS = {"system", "data", "model"}


@pytest.fixture(scope="module")
def exported() -> set[str]:
    """Tên chuỗi thời gian API xuất ra (kể cả _bucket, _sum, _count), sau khi mọi số đo có ít nhất một mẫu."""
    mt = m.create_metrics()
    mt.requests.labels(endpoint="/predict", method="POST", status="200").inc()
    mt.latency.labels(endpoint="/predict").observe(0.01)
    mt.errors.labels(endpoint="/predict", kind="invalid_input").inc()
    m.observe_prediction(mt, 0.5, True, 0.4)
    m.observe_feedback(mt, True, True)
    m.set_model_info(mt, "v", "combo", 0.5)
    m.set_drift(mt, {"score": 0.1}, 10)
    text = generate_latest(mt.registry).decode()
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    return {line.split("{")[0].split(" ")[0] for line in lines}


@pytest.fixture(scope="module")
def rules() -> dict:
    return yaml.safe_load(RULES.read_text(encoding="utf-8"))


def _all_rules(doc: dict) -> list[dict]:
    return [r for g in doc["groups"] for r in g["rules"]]


def _metric_names(expr: str) -> set[str]:
    """Tên số đo (không có dấu :) trong một biểu thức PromQL, bỏ nhãn trong {...} và chuỗi."""
    expr = re.sub(r'\{[^}]*\}', "", expr)
    expr = re.sub(r'"[^"]*"', "", expr)
    expr = re.sub(r"\[[^\]]*\]", "", expr)
    names = set(re.findall(r"(?<![\w:])([a-zA-Z_][\w]*)(?![\w:])", expr))
    return {n for n in names if n.startswith("fraud_")}


def _recorded_names(expr: str) -> set[str]:
    return set(re.findall(r"\bfraud:[\w:]+", expr))


def test_rules_have_threshold_for_severity_and_text(rules):
    alerts = [r for r in _all_rules(rules) if "alert" in r]
    assert len(alerts) >= 8
    names = [a["alert"] for a in alerts]
    assert len(names) == len(set(names))
    for a in alerts:
        assert re.search(r"[<>]=?\s*[\d.]+|==\s*0", a["expr"]), a["alert"]
        assert re.fullmatch(r"\d+[smh]", a["for"]), a["alert"]
        assert a["labels"]["severity"] in {"critical", "warning"}
        assert a["labels"]["tier"] in TIERS
        assert a["annotations"]["summary"] and "Hành động" in a["annotations"]["description"]
    assert {a["labels"]["tier"] for a in alerts} == TIERS


def test_rules_use_exported_metrics_only(rules, exported):
    recorded = {r["record"] for r in _all_rules(rules) if "record" in r}
    for r in _all_rules(rules):
        expr = r["expr"]
        unknown = _metric_names(expr) - exported
        assert not unknown, f"{r.get('alert') or r.get('record')}: {unknown}"
        assert _recorded_names(expr) <= recorded, r.get("alert") or r.get("record")


def test_psi_thresholds_match_config(rules, cfg):
    psi_rules = [r for r in _all_rules(rules) if "fraud_drift_psi" in r.get("expr", "") and "alert" in r]
    assert {r["alert"] for r in psi_rules} == {"FraudInputFeatureDrift", "FraudScoreDrift"}
    for r in psi_rules:
        assert float(re.search(r">\s*([\d.]+)", r["expr"]).group(1)) == cfg.monitoring.psi_alert
    # missing_ratio không cảnh báo theo PSI (dao động tự nhiên lớn), score có luật riêng
    feature_rule = next(r for r in psi_rules if r["alert"] == "FraudInputFeatureDrift")
    assert 'feature!~"score|missing_ratio"' in feature_rule["expr"]


def test_promtool_tests_cover_every_alert(rules):
    tests = yaml.safe_load((MON / "tests" / "alert_rules_test.yml").read_text(encoding="utf-8"))
    assert tests["rule_files"] == ["../alert_rules.yml"]
    tested = {t["alertname"] for case in tests["tests"] for t in case["alert_rule_test"]}
    alerts = {r["alert"] for r in _all_rules(rules) if "alert" in r}
    assert tested <= alerts
    assert alerts - tested == set(), f"chưa có unit test promtool: {alerts - tested}"
    fired = {t["alertname"] for case in tests["tests"] for t in case["alert_rule_test"] if t["exp_alerts"]}
    assert fired == alerts  # mỗi luật có ít nhất một trường hợp bắn


def test_dashboard_panels_cover_three_tiers(rules, exported):
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    assert dash["uid"] == "fraud-monitoring"
    rows = [p["title"] for p in dash["panels"] if p["type"] == "row"]
    for word in ("hệ thống", "dữ liệu", "mô hình"):
        assert any(word in t.lower() for t in rows), word
    ds = yaml.safe_load((MON / "grafana" / "provisioning" / "datasources" / "prometheus.yml").read_text())
    uid = ds["datasources"][0]["uid"]
    recorded = {r["record"] for r in _all_rules(rules) if "record" in r}
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))
    for p in dash["panels"]:
        if p["type"] == "row":
            continue
        assert p["datasource"]["uid"] == uid, p["title"]
        assert p["targets"], p["title"]
        for t in p["targets"]:
            assert _metric_names(t["expr"]) <= exported, (p["title"], t["expr"])
            assert _recorded_names(t["expr"]) <= recorded, (p["title"], t["expr"])
    # có panel cho từng loại số đo chính
    exprs = " ".join(t["expr"] for p in dash["panels"] for t in p.get("targets", []))
    for name in (m.DRIFT_PSI, "fraud:precision:1h", "fraud:recall:1h", "fraud:predict_latency_seconds:p95_5m",
                 "fraud:api_error_ratio:rate5m", "fraud:input_missing_ratio:mean5m", "ALERTS"):
        assert name in exprs, name


def test_dashboard_provisioning_points_to_mounted_folder():
    prov = yaml.safe_load((MON / "grafana" / "provisioning" / "dashboards" / "dashboards.yml").read_text())
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    path = prov["providers"][0]["options"]["path"]
    mounts = compose["services"]["grafana"]["volumes"]
    assert f"./monitoring/grafana/dashboards:{path}:ro" in mounts
    home = compose["services"]["grafana"]["environment"]["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"]
    assert home == f"{path}/{DASHBOARD.name}"


# ---- Compose ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def test_compose_has_five_pinned_healthy_services(compose):
    services = compose["services"]
    assert set(services) == {"api", "redis", "mlflow", "prometheus", "grafana"}
    for name, svc in services.items():
        assert "healthcheck" in svc, name
        assert svc.get("restart") == "unless-stopped", name
        image = svc.get("image", "")
        if "build" not in svc:
            tag = image.rsplit(":", 1)[-1]
            assert ":" in image and tag != "latest" and re.search(r"\d+\.\d+\.\d+", tag), image
    for name in ("redis", "prometheus"):
        assert "ports" not in services[name], f"{name} không được mở cổng ra ngoài"
    assert services["api"]["depends_on"]["redis"]["condition"] == "service_healthy"
    assert services["grafana"]["depends_on"]["prometheus"]["condition"] == "service_healthy"


def test_compose_mlflow_matches_client_version(compose):
    req = (ROOT / "requirements.txt").read_text()
    client = re.search(r"mlflow-skinny==([\d.]+)", req).group(1)
    assert compose["services"]["mlflow"]["image"].endswith(f":v{client}")
    # chưa có xác thực: mặc định chỉ nghe localhost
    assert compose["services"]["mlflow"]["ports"] == ["${MLFLOW_BIND:-127.0.0.1}:${MLFLOW_PORT:-5000}:5000"]


def test_compose_prometheus_mounts_rules_where_config_expects(compose):
    prom = yaml.safe_load((MON / "prometheus.yml").read_text())
    mounts = compose["services"]["prometheus"]["volumes"]
    for f in prom["rule_files"]:
        assert any(v.endswith(f"{f}:ro") and v.startswith("./monitoring/alert_rules.yml") for v in mounts), f
    targets = prom["scrape_configs"][0]["static_configs"][0]["targets"]
    assert targets == ["api:8000"] and prom["scrape_configs"][0]["job_name"] == "fraud-api"
    assert any(v.startswith("prometheus-data:") for v in mounts)


def test_compose_volumes_are_persistent(compose):
    assert set(compose["volumes"]) == {"redis-data", "mlflow-data", "prometheus-data", "grafana-data"}


def test_env_example_covers_compose_variables():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    used = set(re.findall(r"\$\{([A-Z_]+)(?::?[-?][^}]*)?\}", text))
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    defined = set(re.findall(r"^([A-Z_]+)=", env_example, flags=re.M))
    assert used <= defined, used - defined
    for line in env_example.splitlines():  # không để comment cùng dòng giá trị
        if "=" in line and not line.startswith("#"):
            assert "#" not in line, line
    assert "GRAFANA_ADMIN_PASSWORD:?" in text  # không có mật khẩu mặc định
    gitignore = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in gitignore


def test_dockerignore_ships_drift_reference_with_model():
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    assert "!artifacts/model/" in lines  # cả thư mục mô hình, gồm drift_reference.json
    assert drift.REFERENCE_FILE.endswith(".json")


def test_monitoring_files_exist():
    for p in (RULES, DASHBOARD, MON / "prometheus.yml", ROOT / ".env.example"):
        assert Path(p).is_file(), p
