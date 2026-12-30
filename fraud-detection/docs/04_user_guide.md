# Hướng dẫn triển khai và vận hành

## 1. Yêu cầu

- Docker Desktop (hoặc Docker Engine) có Compose v2, khoảng 10 GB RAM trống khi huấn luyện trên toàn bộ IEEE-CIS (bộ nhớ đỉnh đo được trên macOS). Chưa đo trong Docker.
- Để tải dữ liệu: tài khoản Kaggle, file `~/.kaggle/kaggle.json`, đã bấm chấp nhận điều khoản tại trang cuộc thi IEEE-CIS Fraud Detection.
- Chạy không dùng Docker: Python 3.13 với các phiên bản ghim trong requirements. Bộ phiên bản ghim đã qua toàn bộ test trên GitHub Actions và đã chạy từ đầu đến cuối trong Docker (xem [07_verification_log.md](07_verification_log.md)).

## 2. Triển khai lần đầu

```bash
cp .env.example .env                 # tùy chọn: đặt API_KEY, mật khẩu Grafana
make data-download                   # tạo data/raw/train_transaction.csv và train_identity.csv
docker compose up -d --build         # api, mlflow, prometheus, grafana
docker compose ps                    # mọi dịch vụ ở trạng thái running/healthy
```

Lúc này API đã chạy nhưng **chưa có model**: `/health` trả 200, `/ready` trả 503, và cảnh báo `FraudModelNotLoaded` sẽ bật sau 2 phút. Huấn luyện rồi nạp model:

```bash
docker compose run --build --rm trainer                       # ghi artifacts/model và run trên MLflow
curl -X POST http://localhost:8000/model/reload       # thêm -H "X-API-Key: ..." nếu đã đặt API_KEY
curl http://localhost:8000/ready
```

Lệnh này train đủ năm mô hình, gồm MLP và GRU bằng PyTorch. Trong container không có GPU nên hai mô hình này sẽ chậm hơn; có thể bỏ chúng:

```bash
docker compose run --build --rm trainer python -m fraud.models.train --set 'model.candidates=[lr,random_forest,lightgbm]'
```

Thử nhanh trên một phần dữ liệu:

```bash
docker compose run --build --rm trainer python -m fraud.models.train --set data.sample_rows=100000
```

Nên huấn luyện bằng container `trainer` khi phục vụ bằng container `api`: hai image dùng chung phiên bản thư viện nên file `model.joblib` chắc chắn đọc được. Model huấn luyện bằng Python trên máy với phiên bản scikit-learn hoặc LightGBM khác có thể không nạp được trong container.

## 3. Kiểm tra sau triển khai

| Kiểm tra | Lệnh hoặc địa chỉ | Kỳ vọng |
|---|---|---|
| API sống | `curl localhost:8000/health` | `{"status":"ok",...}` |
| Model đã nạp | `curl localhost:8000/ready` | 200 kèm `model_version` |
| Thông tin model | `curl localhost:8000/model/info` | ngưỡng và chỉ số test |
| Swagger | http://localhost:8000/docs | danh sách endpoint |
| Prometheus thu được metric | http://localhost:9090/targets | `fraud-api` ở trạng thái UP |
| Grafana | http://localhost:3000 (admin/admin) | dashboard "Fraud Detection" mở mặc định |
| MLflow | http://localhost:5001 | experiment `fraud-detection`, model `fraud-detector` có alias `champion` |

## 4. Kịch bản demo

```bash
# Lưu lượng bình thường: phát lại 20% dữ liệu cuối (model chưa thấy), kèm nhãn phản hồi
docker compose run --build --rm simulator

# Tiêm drift ở nửa sau: số tiền gấp ba, dồn sang sản phẩm C trên mobile, mất trường D1
docker compose run --build --rm simulator python scripts/simulate_stream.py \
    --url http://api:8000 --rps 20 --limit 3000 --drift
```

Trên Grafana sẽ thấy: tỷ lệ gắn cờ tăng, đường PSI của `TransactionAmt`, `D1`, `ProductCD`, `DeviceType` và `score` vượt vạch 0,2. Sau khoảng 5 phút, trang Alerts của Prometheus hiện `FraudFeatureDrift` và `FraudScoreDrift` ở trạng thái firing. PSI tính lại sau mỗi 100 giao dịch trên cửa sổ 1000 giao dịch, nên với 20 request mỗi giây cần khoảng một phút để cửa sổ phản ánh dữ liệu mới.

## 5. Vận hành thường ngày

### Cấu hình

| Thứ cần đổi | Ở đâu |
|---|---|
| Tham số model, tỷ lệ chia, giả định chi phí, quality gates | `configs/config.yaml`, hoặc `--set khóa.con=giá_trị` khi train |
| API key, tài khoản Grafana | `.env` |
| Luật cảnh báo | `monitoring/prometheus/alert_rules.yml`, rồi `docker compose restart prometheus` |
| Dashboard | sửa `scripts/build_dashboard.py`, chạy `make dashboard`; Grafana tự nạp lại sau 30 giây |

### Huấn luyện lại và phát hành model

1. Cập nhật dữ liệu trong `data/raw`.
2. `docker compose run --build --rm trainer`. Nếu quality gate không đạt, lệnh trả mã lỗi, model nằm ở `artifacts/rejected` và model đang phục vụ không bị ghi đè.
3. So sánh run mới với run cũ trên MLflow (PR-AUC test, recall tại ngưỡng, chi phí).
4. `docker compose run --build --rm trainer python -m fraud.responsible.report` và đọc `reports/responsible_ai_report.md`.
5. `curl -X POST localhost:8000/model/reload`. Panel "Loaded model" trên Grafana hiện phiên bản mới.

### Quay lui

Mỗi run MLflow lưu trọn thư mục model. Tải thư mục `model` của run trước (trang Artifacts) vào `artifacts/model`, rồi gọi `/model/reload`.

### Sao lưu

Dữ liệu MLflow, Prometheus và Grafana nằm trong các volume `fraud-detection_mlflow-data`, `_prometheus-data`, `_grafana-data`. `docker compose down` giữ volume; `docker compose down -v` xóa hết.

## 6. Runbook xử lý cảnh báo

| Cảnh báo | Ý nghĩa | Việc cần làm |
|---|---|---|
| `FraudApiDown` | Prometheus không gọi được API | `docker compose ps`, `docker compose logs api`; khởi động lại bằng `docker compose up -d api` |
| `FraudModelNotLoaded` | API chạy nhưng không có model | Kiểm tra `artifacts/model/model.joblib` tồn tại, gọi `/model/reload`; nếu chưa có thì huấn luyện |
| `FraudApiHighErrorRate` | Trên 5% request lỗi 5xx | Xem log API; nguyên nhân hay gặp: model không tương thích phiên bản thư viện, hết bộ nhớ |
| `FraudApiHighLatency` | p95 `/predict` trên 100 ms | Xem panel độ trễ: nếu "p95 model only" thấp mà tổng cao thì nghẽn ở tầng HTTP hoặc máy quá tải; cân nhắc dùng `/predict/batch` |
| `FraudApiInvalidRequests` | Trên 10% request bị 422 | Bên gọi đổi schema hoặc gửi sai kiểu; xem chi tiết lỗi trả về, phối hợp với đội nguồn dữ liệu |
| `FraudFeatureDrift` | PSI một đặc trưng đầu vào trên 0,2 | Xác định đặc trưng từ nhãn cảnh báo. Kiểm tra nguồn dữ liệu trước (trường bị thiếu, đổi đơn vị); nếu là thay đổi thật của hành vi thì lên kế hoạch huấn luyện lại |
| `FraudScoreDrift` | Phân phối điểm số lệch | Xem cùng `FraudFeatureDrift` và tỷ lệ gắn cờ; nếu đầu vào ổn mà điểm lệch thì nghi lỗi nạp model |
| `FraudFlagRateSpike` | Trên 20% giao dịch bị gắn cờ | Có thể là đợt tấn công thật hoặc drift; báo đội kiểm tra thủ công, xem xét tạm nâng ngưỡng |
| `FraudLiveRecallLow` | Dưới một nửa ca gian lận đã xác nhận được gắn cờ | Tín hiệu concept drift rõ nhất. Huấn luyện lại trên dữ liệu mới nhất, xem lại ngưỡng |
| `FraudNoTraffic` | 15 phút không có giao dịch | Kiểm tra hệ thống phía trước; ngoài giờ demo có thể bỏ qua |

Đồ án chưa kèm Alertmanager, nên cảnh báo hiển thị ở trang Alerts của Prometheus chứ chưa gửi email hay Slack.

## 7. Sự cố thường gặp

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| `FileNotFoundError: data/raw/train_transaction.csv` | Chưa tải dữ liệu: `make data-download` hoặc `make data-sample` |
| Kaggle trả 403 khi tải | Chưa chấp nhận điều khoản cuộc thi trên trang Kaggle |
| Trainer báo `quality gates failed` | Đọc dòng log nêu gate nào trượt. Nếu là "the winner ... cannot be served", MLP hoặc GRU đã thắng: bỏ chúng khỏi `model.candidates`. Trên mẫu dữ liệu nhỏ các chỉ số dao động mạnh; chạy toàn bộ dữ liệu trước khi kết luận |
| MLflow trả 403 "Invalid Host header" | Gọi MLflow bằng tên máy không nằm trong `--allowed-hosts` ở `docker-compose.yml`; thêm tên đó vào |
| Không mở được MLflow ở cổng 5000 | Docker Compose mở MLflow ở cổng 5001 (`"5001:5000"`), vì AirPlay Receiver trên macOS chiếm cổng 5000. Dùng http://localhost:5001 |
| Grafana không có dữ liệu | Kiểm tra http://localhost:9090/targets; cần có lưu lượng (chạy simulator) thì các panel theo tốc độ mới có số |
| `/explain` trả 501 | Mô hình đang phục vụ không phải LightGBM nên không có TreeSHAP |
| Điểm thấp bất thường dù giao dịch rủi ro | Kiểm tra bên gọi có gửi đủ 19 trường lịch sử thẻ (`fe_uid_*`, `fe_card1_*`) không; API không báo khi thiếu |
| `/feedback` trả 404 | Mã giao dịch chưa từng được chấm, đã được phản hồi rồi, hoặc API vừa khởi động lại |
