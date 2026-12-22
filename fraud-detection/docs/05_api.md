# Tài liệu API

Tài liệu tương tác (Swagger UI) tự sinh tại `http://localhost:8000/docs`, ReDoc tại `/redoc`, đặc tả OpenAPI tại `/openapi.json`. File này tóm tắt cho người đọc không chạy hệ thống.

## Xác thực

Mặc định không yêu cầu. Khi biến môi trường `API_KEY` được đặt, các endpoint chấm điểm, feedback và reload yêu cầu header `X-API-Key`; thiếu hoặc sai trả `401`. Các endpoint `/health`, `/ready`, `/metrics`, `/model/info` luôn mở.

## Danh sách endpoint

| Phương thức | Đường dẫn | Mục đích | Mã trả về |
|---|---|---|---|
| GET | `/health` | Liveness: tiến trình còn sống | 200 |
| GET | `/ready` | Readiness: đã nạp model | 200, 503 |
| GET | `/metrics` | Metric cho Prometheus | 200 |
| GET | `/model/info` | Phiên bản, ngưỡng, chỉ số test, danh sách đặc trưng | 200, 503 |
| POST | `/model/reload` | Nạp lại `model.joblib` từ đĩa | 200, 401, 503 |
| POST | `/predict` | Chấm một giao dịch | 200, 401, 422, 503 |
| POST | `/predict/batch` | Chấm 1 đến 1000 giao dịch | 200, 401, 422, 503 |
| POST | `/explain` | Chấm và trả top-k đóng góp đặc trưng (chỉ khi mô hình là LightGBM) | 200, 401, 422, 501, 503 |
| POST | `/feedback` | Gửi nhãn xác nhận của giao dịch đã chấm | 200, 401, 404, 422 |

## Đối tượng Transaction

Chỉ `TransactionDT` và `TransactionAmt` là bắt buộc. Trường không có trong danh sách bị từ chối (422). Trường thiếu được model xử lý như giá trị thiếu. Tổng cộng 452 trường; danh sách đầy đủ ở Swagger.

| Trường | Kiểu | Ràng buộc | Mô tả |
|---|---|---|---|
| `TransactionID` | chuỗi hoặc số | tùy chọn | Mã của bên gọi, được trả lại; cần có để gửi feedback |
| `TransactionDT` | số | bắt buộc, ≥ 0 | Số giây tính từ mốc tham chiếu (quy ước IEEE-CIS) |
| `TransactionAmt` | số | bắt buộc, > 0 và ≤ 1.000.000 | Số tiền (USD) |
| `ProductCD` | chuỗi | tùy chọn | Mã sản phẩm: W, C, R, H, S |
| `card1`, `card2`, `card3`, `card5` | số | tùy chọn | Mã thẻ ẩn danh |
| `card4`, `card6` | chuỗi | tùy chọn | Tổ chức thẻ; loại thẻ (debit, credit) |
| `addr1`, `addr2`, `dist1`, `dist2` | số | tùy chọn | Mã địa chỉ, khoảng cách |
| `P_emaildomain`, `R_emaildomain` | chuỗi | tùy chọn | Tên miền email người mua, người nhận |
| `C1` … `C14` | số | tùy chọn | Các bộ đếm do hệ thống thanh toán tính sẵn |
| `D1` … `D15` | số | tùy chọn | Các khoảng thời gian tính sẵn |
| `V1` … `V339` | số | tùy chọn | Đặc trưng do Vesta tính sẵn; model dùng 196 cột, các cột còn lại được nhận nhưng bỏ qua |
| `M1` … `M9` | chuỗi | tùy chọn | Kết quả khớp thông tin (T/F; riêng M4 là M0/M1/M2) |
| `DeviceType`, `DeviceInfo` | chuỗi | tùy chọn | mobile hoặc desktop; tên thiết bị |
| `id_01` … `id_38` | số hoặc chuỗi | tùy chọn | Thông tin định danh từ bảng identity |
| `fe_uid_*` (9 trường), `fe_card1_*` (10 trường) | số | tùy chọn, **nên gửi** | Lịch sử của khách và của thẻ tính đến ngay trước giao dịch này |

Trường chuỗi dài tối đa 64 ký tự.

**Lịch sử thẻ.** API không lưu và không tự tính 19 trường `fe_*`; định nghĩa nằm trong `src/fraud/features/history.py`. Thiếu chúng, API vẫn trả kết quả bình thường và không cảnh báo, nhưng PR-AUC trên tập test giảm từ 0,5706 xuống 0,5072.

## POST /predict

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"TransactionID": "tx-000123", "TransactionDT": 86400, "TransactionAmt": 117.5,
       "ProductCD": "W", "card1": 1234, "card4": "visa", "card6": "debit",
       "addr1": 315, "P_emaildomain": "gmail.com", "C1": 2, "D1": 14, "DeviceType": "mobile"}'
```

Phản hồi 200:

| Trường | Mô tả |
|---|---|
| `transaction_id` | Mã đã gửi, hoặc `null` |
| `fraud_probability` | Điểm rủi ro trong [0, 1]. Là điểm xếp hạng, chưa hiệu chỉnh thành xác suất |
| `decision` | `APPROVE` (dưới ngưỡng review), `REVIEW` (chuyển kiểm tra thủ công), `BLOCK` (từ ngưỡng block trở lên) |
| `model_version` | Phiên bản model đã ra quyết định |
| `latency_ms` | Thời gian suy luận của model cho giao dịch này |

Phản hồi 422 (ví dụ số tiền âm) theo định dạng chuẩn của FastAPI:

```json
{"detail": [{"type": "greater_than", "loc": ["body", "TransactionAmt"],
             "msg": "Input should be greater than 0", "input": -5, "ctx": {"gt": 0.0}}]}
```

## POST /predict/batch

Thân request: `{"transactions": [Transaction, ...]}` với 1 đến 1000 phần tử. Phản hồi: `{"predictions": [...]}` theo đúng thứ tự gửi. Kết quả từng giao dịch giống hệt khi gọi `/predict` riêng lẻ.

## POST /explain

Tham số truy vấn `top_k` (mặc định 5, tối đa 20). Thân request là một Transaction. Phản hồi gồm mọi trường của `/predict` và:

```json
"top_contributions": [
  {"feature": "C1", "value": 9.0, "contribution": 2.68},
  {"feature": "D1", "value": 1.0, "contribution": 2.54}
]
```

`contribution` là giá trị TreeSHAP theo log-odds của LightGBM: dương đẩy về phía gian lận, âm đẩy về phía hợp lệ. `value` là giá trị đặc trưng sau biến đổi (đặc trưng phân loại hiện mã số). Số trong ví dụ chỉ minh họa định dạng. Mô hình khác LightGBM trả 501. Giải thích chậm hơn chấm điểm nhiều: khoảng 0,57 giây mỗi giao dịch trên Apple M3.

## POST /feedback

```bash
curl -X POST http://localhost:8000/feedback -H 'Content-Type: application/json' \
  -d '{"transaction_id": "tx-000123", "is_fraud": false}'
```

Trả `{"status": "recorded"}`. Trả 404 nếu mã chưa từng được chấm, đã nhận feedback, hoặc đã bị đẩy khỏi bộ đệm (giữ 50.000 giao dịch gần nhất, mất khi API khởi động lại). Feedback cập nhật counter `fraud_feedback_total{flagged, actual}` dùng để tính precision/recall trực tuyến.

## Metric tại /metrics

| Metric | Loại | Nhãn | Ý nghĩa |
|---|---|---|---|
| `fraud_http_requests_total` | counter | `endpoint`, `status` | Số request |
| `fraud_http_request_duration_seconds` | histogram | `endpoint` | Độ trễ toàn request |
| `fraud_inference_duration_seconds` | histogram | | Độ trễ riêng phần model |
| `fraud_predictions_total` | counter | `decision` | Số giao dịch theo quyết định |
| `fraud_score` | histogram | | Phân phối điểm rủi ro |
| `fraud_transaction_amount` | histogram | | Phân phối số tiền |
| `fraud_drift_psi` | gauge | `feature` | PSI so với phân phối tham chiếu |
| `fraud_feedback_total` | counter | `flagged`, `actual` | Nhãn xác nhận ghép với quyết định |
| `fraud_feedback_unmatched_total` | counter | | Feedback không khớp giao dịch nào |
| `fraud_model_loaded` | gauge | | 1 khi đã nạp model |
| `fraud_model_info` | gauge | `version`, `champion` | Phiên bản đang phục vụ |
