"""Chặng feature. Giai đoạn 0 kiểm tra cấu hình feature và dữ liệu đầu vào; logic chờ giai đoạn 2."""
from __future__ import annotations

import pytest

from src.features import build

PENDING = pytest.mark.skip(reason="Chờ giai đoạn 2: preprocess / build / state chưa có logic")


def test_feature_config_matches_combo_4(cfg):
    f = cfg.features
    assert f.set_name == "combo_4_all_v_reduce"
    assert f.past_keys == ("uid", "card1")
    assert f.freq_cols == build.FREQ_COLS
    assert f.vreduce.enabled and f.vreduce.threshold == 0.9


def test_fixture_supports_past_features(raw_transaction):
    """Có card1 lặp lại và D1 đủ để uid có lịch sử; có cột mà FreqEncoder cần."""
    tx = raw_transaction
    assert tx["card1"].duplicated().sum() > len(tx) // 2
    assert tx["D1"].notna().mean() > 0.9
    present = set(tx.columns) | {"DeviceInfo", "id_30", "id_31", "id_33"}  # 4 cột này ở identity
    assert set(build.FREQ_COLS) <= present


@PENDING
def test_batch_features_equal_online_replay(raw_transaction):
    """build.past_features (batch) == state.replay (từng dòng) trên mọi dòng, kể cả trùng giây."""


@PENDING
def test_past_features_ignore_future_rows(raw_transaction):
    """Đổi giá trị các dòng sau dòng i không làm đổi feature của dòng i."""


@PENDING
def test_pipeline_fits_only_on_train(raw_transaction):
    """FEPipeline fit trên train; giá trị chỉ có ở validation thành NaN / tần suất 0."""
