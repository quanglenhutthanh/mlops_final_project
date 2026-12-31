# Nhật ký kiểm chứng

Ngày chạy: 2026-12-25 · máy: macOS 26.6.2, Apple M5, 16 GB RAM (Docker được cấp 11,7 GiB, 10 CPU) · Docker Desktop 4.103.0 (Engine 29.10.2, Compose v5.8.1) · Python cục bộ 3.14.2 (máy không có 3.13; image Docker dùng 3.13)

Code được kiểm chứng: nhánh `ci/verify-fraud-detection`, tách từ `main` tại `8324d5d` (bản năm mô hình có giám sát, model tham chiếu trong README là `20261222-170205-ece4f2`). Dữ liệu IEEE-CIS đầy đủ (590.540 giao dịch) được liên kết cứng vào `data/raw/`, không commit.

| Bước | Kết quả | Bằng chứng |
|---|---|---|
| 1. Makefile, CI kích hoạt | Đạt | `make help` liệt kê 15 target (install, train, test, lint, up, down, train-docker, simulate, simulate-drift...). `_can_kich_hoat/` đã xóa; workflow đặt ở **gốc repo** `.github/workflows/ci.yml` và chỉnh cho thư mục con (xem Thay đổi). |
| 2. Dọn file tạm | Đạt | Bản trên `main` không có `_tx_subset_45cols.csv`; `data/raw` chỉ có `.gitkeep`, `train_transaction.csv`, `train_identity.csv` (hai file CSV bị gitignore). |
| 3. Test cục bộ | **Không đạt: 91/93 test đạt**, độ phủ **97,22%**. Lint đạt | `pip install -r requirements-dev.txt` thành công trên Python 3.14.2 (kể cả `torch==2.16.0` CPU). `make lint`: `All checks passed!` (sau khi exclude `notebooks`). `make test`: `2 failed, 91 passed in 68.55s`, `Total coverage: 97.22%`. Hai test trượt, lặp lại ở mọi lần chạy, chi tiết ở mục Lỗi chưa xử lý: `tests/model_validation/test_candidates.py::test_serving_does_not_need_pytorch`, `tests/unit/test_history.py::test_matches_brute_force`. |
| 4.1 Docker Compose up | Đạt | `docker compose ps`: api running (healthy), mlflow running (healthy, `0.0.0.0:5001->5000`), prometheus running, grafana running. |
| 4.2 API | Đạt | Trước khi train (`artifacts/` trống): `/health` 200, `/ready` **503** `{"detail":"model not loaded"}`, đúng như thiết kế. Sau train + `/model/reload`: `/ready` 200 `model_version 20261225-160017-ece4f2`; `/predict` mẫu 200 → `fraud_probability 0.0045`, `REVIEW`, `latency_ms 38.2`; payload sai → 422. |
| 4.3 Trainer + MLflow | Đạt | `docker compose run --rm trainer` thoát mã 0 sau **947,7 s (15,8 phút)**. Dòng cuối: `model 20261225-160017-ece4f2 saved to artifacts/model`. MLflow: experiment `fraud-detection` (id 1), run `0cbc27dec7a04e98983a2c930c4ce560`; `fraud-detector` **v3** alias `champion`. Champion `lightgbm` (2.393 cây). Quality gates đạt. Bảng so sánh bên dưới. |
| 4.4 Báo cáo RAI | Đạt | In `Report written to reports/responsible_ai_report.md`; `Disparities flagged for: ['card6', 'card4', 'DeviceType', 'ProductCD', 'email_group', 'amount_bucket']`. **Chạy trọn vẹn trong 141 s**, SHAP trên 5.000 giao dịch (mặc định của `global_shap`). |
| 4.5 Simulator + cảnh báo | Đạt (một phần so với "có thể") | Dòng cuối: `done: {'APPROVE': 2608, 'REVIEW': 359, 'BLOCK': 33, 'error': 0} \| p50=12.9ms p95=14.8ms` (3000 giao dịch, 20 rps, `--drift`). Target `fraud-api up`, `prometheus up`. **Firing** sau `for: 5m`: `FraudFeatureDrift` cho `TransactionAmt` (PSI 1,75), `D1` (12,04), `ProductCD` (1,37), `DeviceType` (1,63). `FraudScoreDrift` không bật (PSI score 0,062 < 0,2); `FraudFlagRateSpike` không bật. `fraud_feedback_total`: TP 89, FP 303, FN 46, TN 2562. |
| 4.6 Grafana | Đạt | Cả 15 panel có dữ liệu, không panel nào "No data" (kiểm tra truy vấn từng panel trên Prometheus và trình duyệt headless). Ảnh: `docs/img/grafana_dashboard.png`, `docs/img/prometheus_alerts.png` (Playwright + Chrome headless). Panel "Score distribution" hầu như vô dụng với model này (xem Lỗi chưa xử lý). |
| 4.7 Dừng stack | Đạt | `docker compose down`; volume MLflow, Prometheus, Grafana giữ lại. |
| 5. GitHub Actions | **Đạt (4/4 job)** | PR #6. Lần đầu (run 51815629564, commit `4dd30c1` trở về trước) `lint-and-test` trượt đúng hai test đã trượt cục bộ, ba job sau bị skipped. Sau khi sửa hai test (commit `4e6ad3d`), run [51817048464](https://github.com/quanglenhutthanh/mlops_final_project/actions/runs/51817048464): `lint-and-test` **success** (Python 3.13.18: `All checks passed!`, `93 passed`, độ phủ 97,14%); `train-smoke` **success** (dữ liệu tổng hợp 30.000 dòng, champion lightgbm, test PR-AUC 0,8256, ROC-AUC 0,9762, quality gates đạt, báo cáo RAI ghi xong); `docker` **success** (artifact `smoke-model` tải đúng vào `fraud-detection/`, `/ready` trả `20261225-165547-688909`, `/predict` 200, `fraud_predictions_total` có trên `/metrics`); `publish` **skipped** trên PR (chỉ chạy khi push vào `main`). Sau khi merge PR #6 (`be3ff95`), run [51818655052](https://github.com/quanglenhutthanh/mlops_final_project/actions/runs/51818655052) trên `main`: cả 4 job **success**; `publish` đẩy `ghcr.io/quanglenhutthanh/mlops_final_project/fraud-api:latest` và `:be3ff95ff78def4d8bfee6107740728097faca9c`, digest `sha256:06c58c3ddf8c13f76b65bbbff8c64a087dd6fcb198c2f6c6825d0a09900b43bd` (theo log của job; chưa đối chiếu qua API Packages vì token thiếu `read:packages`). |

### Model mới so với số trong README (`20261222-170205-ece4f2`)

| Chỉ số (test) | README | Chạy lại trong Docker `20261225-160017-ece4f2` | Chênh |
|---|---|---|---|
| LightGBM PR-AUC | 0,5706 | 0,5668 | −0,0038 |
| LightGBM ROC-AUC | 0,9095 | 0,9111 | +0,0016 |
| LightGBM precision / recall / F1 | 0,6305 / 0,4887 / 0,5506 | 0,6378 / 0,4761 / 0,5452 | |
| Recall @ FPR 1% | 0,4845 | 0,4815 | −0,0030 |
| LR PR-AUC / ROC-AUC | 0,4448 / 0,8609 | 0,4456 / 0,8617 | |
| Random Forest PR-AUC / ROC-AUC | 0,4639 / 0,8884 | 0,4615 / 0,8880 | |
| MLP PR-AUC / ROC-AUC | 0,4687 / 0,8625 | 0,4696 / 0,8657 | |
| GRU PR-AUC / ROC-AUC | 0,4377 / 0,8578 | 0,4335 / 0,8337 | |
| Ngưỡng REVIEW | 0,0006 (precision 18,9%, recall 80,3%, gắn cờ 14,6%) | 0,0011 (precision 17,9%, recall 81,8%, gắn cờ 15,7%) | |
| Ngưỡng BLOCK | 0,3003 (precision 81,2%, recall 37,2%, chặn 1,6%) | 0,3489 (precision 81,9%, recall 36,2%, chặn 1,5%) | |
| Chi phí tại ngưỡng REVIEW / không có model | 208.220 / 609.934 USD | 73.319 / 356.582 USD | khác thang đo |
| Độ trễ p50 / p95 trong tiến trình | 4,8 / 5,1 ms (Apple M3) | 3,3 / 3,7 ms (container Linux arm64, M5) | |

PR-AUC và ROC-AUC chênh dưới ngưỡng 0,005. Val PR-AUC: LR 0,5148, RF 0,5988, LightGBM 0,7167 (README 0,7191), MLP 0,5898, GRU 0,5630.

README nói LightGBM "cho điểm giống hệt nhau khi train lại trên cùng máy"; ở đây là máy và hệ điều hành khác (Linux trong Docker) nên số cây (2.393) và PR-AUC khác nhẹ. Chi phí "không có model" khác hẳn (356.582 so với 609.934 USD) dù cùng tập test: cần xem lại số trong README được tính bằng cách nào.

## Thay đổi đã làm ngoài kế hoạch

- `_can_kich_hoat/Makefile.txt` → `fraud-detection/Makefile`; `_can_kich_hoat/github-actions-ci.yml.txt` → **`.github/workflows/ci.yml` ở gốc repo** (GitHub chỉ đọc workflow ở gốc). Chỉnh cho thư mục con: `defaults.run.working-directory: fraud-detection`; `cache-dependency-path`, đường dẫn `upload-artifact` thêm tiền tố `fraud-detection/`; `download-artifact` thêm `path: fraud-detection`; `build-push-action` dùng `context: fraud-detection`, `file: fraud-detection/docker/Dockerfile.api`.
- `pyproject.toml`: thêm `extend-exclude = ["notebooks"]` vào `[tool.ruff]` (đã được đồng ý), vì notebook bản 54 feature lúc đó có 24 lỗi ruff có sẵn (notebook này sau đã bỏ khỏi repo).
- `docker-compose.yml`: cổng MLflow `"5000:5000"` → `"5001:5000"` (AirPlay Receiver chiếm 5000 trên macOS) và thêm `localhost:5001,127.0.0.1:5001` vào `--allowed-hosts`. MLflow UI: http://localhost:5001.
- Tạo `.env` từ `.env.example` và `.venv` (Python 3.14.2), cả hai bị gitignore.

- `tests/model_validation/test_candidates.py::test_serving_does_not_need_pytorch` (được người dùng đồng ý): chặn torch bằng một import hook trên `sys.meta_path` ném `ImportError`, thay cho `sys.modules['torch'] = None`, và kiểm tra thêm `'torch' not in sys.modules` sau khi chấm điểm. Ý nghĩa của test giữ nguyên: nạp và chấm điểm model không được import PyTorch.
- `tests/unit/test_history.py::test_matches_brute_force` (được người dùng đồng ý): với dòng không có `uid` (thiếu `D1`), kiểm tra `fe_uid_cnt_prev` là NaN rồi bỏ qua phép so brute force cho khóa `uid`, khớp với `test_missing_key_means_no_history`.
- Sau hai sửa đổi: `make test` cục bộ **93 passed**, độ phủ 97,22%; `make lint` đạt.

## Lỗi chưa xử lý

- **`test_serving_does_not_need_pytorch` trượt** (`tests/model_validation/test_candidates.py:125`). Test chặn PyTorch bằng `sys.modules['torch'] = None`. Khi nạp model, LightGBM → scikit-learn → `scipy.stats` (scipy 1.18.1, không ghim trong `requirements*.txt`) gọi `array_api_compat.is_torch_array`, hàm này lấy `sys.modules['torch']` và gọi `getattr(None, 'Tensor')` → `AttributeError: 'NoneType' object has no attribute 'Tensor'`. Đây là lỗi của cách test chặn torch, không phải của đường phục vụ: image API không cài torch nên `sys.modules` không có khóa `torch`. Đề xuất (chưa làm): chặn torch bằng một meta-path finder ném `ImportError` thay vì gán `None`, hoặc chạy subprocess rồi kiểm tra `'torch' not in sys.modules`; ngoài ra nên ghim `scipy` để môi trường lặp lại được.
- **`test_matches_brute_force` trượt** (`tests/unit/test_history.py:76`): `assert np.float32(nan) == 0` với `key="uid"`. Với dòng có `D1` rỗng, `make_uid` trả null nên `fe_uid_*` là NaN, đúng như `test_missing_key_means_no_history` yêu cầu; nhưng test brute force không bỏ qua các dòng này. Đề xuất (chưa làm): trong vòng lặp, bỏ qua `key == "uid"` khi `pd.isna(uid.iloc[i])`, hoặc kiểm tra `isna` cho trường hợp đó. Trượt cả khi đổi `PYTHONHASHSEED`, tức là tất định.
- Tài liệu `docs/06_testing_cicd.md` ghi "93/93 test đạt trên Python 3.12.6"; ở môi trường này là 91/93. Nhiều khả năng do phiên bản thư viện không ghim (scipy) và dữ liệu tổng hợp; CI (Python 3.13) sẽ cho biết thêm.
- **Histogram `fraud_score` không hợp với LightGBM mới** (`src/fraud/monitoring/metrics.py:25`): bucket thấp nhất 0,01 trong khi ngưỡng REVIEW là 0,0011, nên ~95% điểm rơi vào bucket đầu và panel "Score distribution" không phân biệt được gì. **Đã sửa (PR fix/monitoring-and-train-docker):** thêm `SCORE_BUCKETS` với 0,0005, 0,001, 0,002, 0,005; kiểm chứng trong Docker: 1.000 giao dịch phân bố 755 / 826 / 879 / 920 / 935 ở các mốc 0,0005 → 0,01; test `test_score_histogram_resolves_scores_near_the_review_threshold`.
- `fraud_model_info` không xóa nhãn cũ khi `/model/reload` (`src/fraud/serving/app.py:60`): sau mỗi lần reload sang phiên bản khác, panel "Loaded model" hiện thêm một dòng (đã thấy ở lần kiểm chứng bản cũ). **Đã sửa (PR fix/monitoring-and-train-docker):** `set_model` gọi `model_info.clear()` trước khi set; test `test_model_info_metric_shows_only_the_served_model`.
- Trùng tên project Compose: `docker-compose.yml` đặt `name: fraud-detection`, và `up --build` không build lại `trainer`/`simulator` (profile riêng). Nếu trên máy đã có image `fraud-detection-trainer` cũ, `docker compose run trainer` / `make train-docker` sẽ chạy **code cũ** mà không báo gì (đã gặp ở lần chạy đầu: run `20261225-154405-70c978`, MLflow `fraud-detector` v2, là model của code cũ, đã bị thay). **Đã sửa (PR fix/monitoring-and-train-docker):** `make train-docker`, README, `docs/04_user_guide.md` và chú thích trong `docker-compose.yml` dùng `docker compose run --build --rm ...` cho trainer và simulator (bản build có cache nên gần như không tốn thêm thời gian).
- Cảnh báo thư viện không chặn: `LGBMDeprecationWarning 'eval_set'`, MLflow `SADeprecationWarning noload`.

## Số liệu cần cập nhật vào báo cáo và slide

- Độ trễ trong Docker: trong tiến trình (quality gate) p50 **3,3 ms**, p95 **3,7 ms**; phía client qua simulator p50 **12,9 ms**, p95 **14,8 ms** (3000 giao dịch, 20 rps, 0 lỗi); panel Grafana "p95 latency /predict" 24,2 ms (ước lượng từ bucket histogram).
- Model mới `20261225-160017-ece4f2` (LightGBM): PR-AUC 0,5668, ROC-AUC 0,9111; chênh với `20261222-170205-ece4f2` dưới 0,005, có thể giữ số trong README nếu ghi rõ phiên bản.
- Thời gian train đầy đủ trong Docker: 15,8 phút (LR 38 s, RF 106 s, LightGBM 186 s, MLP 143 s, GRU 421 s).
- Báo cáo Responsible AI: chạy trọn vẹn trong 2,4 phút trong Docker, SHAP trên 5.000 giao dịch; có thể bỏ ghi chú "chưa chạy trọn vẹn lần nào" trong `docs/03_responsible_ai.md` và README mục 9 sau khi cập nhật số SHAP từ `reports/shap_importance.csv`.
