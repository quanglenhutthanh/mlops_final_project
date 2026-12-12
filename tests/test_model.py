"""Chặng huấn luyện. Giai đoạn 0 kiểm tra tham số và ngưỡng trong config; logic chờ giai đoạn 3."""
from __future__ import annotations

import pytest

PENDING = pytest.mark.skip(reason="Chờ giai đoạn 3: train / evaluate / cổng chất lượng chưa có logic")

# Tham số tune_big_reg theo pilot/07_report.md
TUNE_BIG_REG = {
    "learning_rate": 0.03,
    "num_leaves": 255,
    "min_child_samples": 100,
    "colsample_bytree": 0.4,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 1.0,
}


def test_model_params_are_tune_big_reg(cfg):
    assert cfg.model.algorithm == "lightgbm"
    assert cfg.model.config_name == "tune_big_reg"
    for key, value in TUNE_BIG_REG.items():
        assert cfg.model.params[key] == value, key
    assert cfg.model.early_stopping.rounds == 100
    assert cfg.model.early_stopping.holdout_frac == 0.2


def test_lightgbm_accepts_params(cfg):
    lightgbm = pytest.importorskip("lightgbm")
    model = lightgbm.LGBMClassifier(**cfg.model.params)
    assert model.get_params()["num_leaves"] == 255


def test_quality_gate_thresholds_are_valid(cfg):
    g = cfg.quality_gate
    for value in (g.min_pr_auc, g.min_roc_auc, g.min_recall_at_precision):
        assert 0.0 < value < 1.0
    assert 0.0 <= g.max_drop_vs_production < 0.05


@PENDING
def test_train_runs_on_fixture(raw_transaction, cfg):
    """Train trên dữ liệu giả lập với ít cây; lưu và nạp lại artifact cho cùng điểm."""


@PENDING
def test_gate_fails_with_raised_threshold(cfg):
    """Đặt min_pr_auc = 0.99 thì check_gate không đạt và main() trả về 1."""


@PENDING
def test_evaluate_matches_common_metrics():
    """evaluate() cho cùng số với common.evaluate.evaluate trên cùng y_true, y_score."""
