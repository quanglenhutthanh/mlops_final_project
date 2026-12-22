# A. Định nghĩa bài toán và yêu cầu

## 1. Bối cảnh kinh doanh

Một đơn vị xử lý thanh toán thẻ trực tuyến phải quyết định cho từng giao dịch trong lúc khách còn chờ ở trang thanh toán: cho qua, chuyển cho nhân viên kiểm tra, hay chặn. Hai loại sai đều tốn tiền nhưng không đối xứng:

- **Bỏ lọt gian lận (false negative):** đơn vị chịu khoản chargeback bằng giá trị giao dịch, cộng phí và rủi ro bị tổ chức thẻ phạt khi tỷ lệ gian lận vượt ngưỡng.
- **Chặn nhầm khách thật (false positive):** mất doanh thu giao dịch đó, tốn công kiểm tra thủ công, và khách có thể bỏ sang dịch vụ khác.

Dữ liệu IEEE-CIS (do Vesta cung cấp) có khoảng 3,5% giao dịch gian lận, nên một mô hình luôn trả lời "hợp lệ" đạt accuracy 96,5% mà vô dụng. Bài toán vì thế là xếp hạng rủi ro và chọn ngưỡng theo chi phí, không phải tối đa accuracy.

## 2. Phát biểu bài toán

> Với mỗi giao dịch thẻ, trong vòng 100 ms, ước lượng điểm rủi ro gian lận và trả về một trong ba quyết định APPROVE / REVIEW / BLOCK, sao cho tổng chi phí (gian lận bỏ lọt + chi phí kiểm tra thủ công) thấp hơn rõ rệt so với không dùng mô hình, đồng thời phát hiện được khi dữ liệu hoặc hành vi gian lận thay đổi.

Đây là bài toán phân loại nhị phân mất cân bằng nặng, kèm ba thách thức của đề tài:

| Thách thức | Cách hệ thống xử lý |
|---|---|
| Mất cân bằng lớp cực đoan | Trọng số lớp trong LightGBM, đánh giá bằng PR-AUC và recall tại FPR cố định, ngưỡng chọn theo chi phí; thêm mô hình không giám sát học trên giao dịch hợp lệ |
| Xử lý thời gian thực | REST API đồng bộ, một đối tượng model duy nhất từ dữ liệu thô đến quyết định, đo độ trễ p95 trong quality gate và trên Prometheus |
| Concept drift | Chia dữ liệu theo thời gian, giám sát PSI của đầu vào và điểm số, theo dõi precision/recall trực tuyến qua nhãn phản hồi, cảnh báo tự động |

## 3. Người dùng và use case

| Người dùng | Nhu cầu | Use case | Thành phần đáp ứng |
|---|---|---|---|
| Hệ thống thanh toán (máy) | Quyết định tức thời cho từng giao dịch | UC1: gửi giao dịch, nhận quyết định trong 100 ms | `POST /predict` |
| Hệ thống đối soát (máy) | Chấm điểm lại theo lô | UC2: chấm tối đa 1000 giao dịch một lần | `POST /predict/batch` |
| Chuyên viên điều tra gian lận | Hiểu vì sao giao dịch bị gắn cờ | UC3: xem các yếu tố đóng góp lớn nhất | `POST /explain` |
| Bộ phận xử lý chargeback | Trả kết quả điều tra về hệ thống | UC4: gửi nhãn xác nhận | `POST /feedback` |
| Kỹ sư ML | Huấn luyện lại, so sánh thí nghiệm, triển khai model mới | UC5: train, xem MLflow, nạp model | `fraud.models.train`, MLflow, `POST /model/reload` |
| Kỹ sư vận hành | Biết hệ thống và model có khỏe không | UC6: xem dashboard, nhận cảnh báo | Prometheus, Grafana, alert rules |
| Bộ phận tuân thủ | Bằng chứng về công bằng và minh bạch | UC7: đọc báo cáo fairness và giải thích | `fraud.responsible.report` |

### Yêu cầu chức năng

- FR1. Chấm điểm một giao dịch và trả quyết định ba mức kèm phiên bản model.
- FR2. Chấp nhận giao dịch thiếu trường tùy chọn; từ chối dữ liệu sai kiểu hoặc sai miền giá trị với mã 422.
- FR3. Giải thích từng quyết định bằng đóng góp của đặc trưng.
- FR4. Ghi nhận nhãn xác nhận để đo chất lượng trực tuyến.
- FR5. Huấn luyện tái lập được, có theo dõi tham số, chỉ số, artifact và phiên bản dữ liệu.
- FR6. Không đưa model kém hơn ngưỡng chất lượng vào thư mục phục vụ.
- FR7. Phát hiện và cảnh báo drift dữ liệu, drift điểm số, sụt giảm recall.

### Yêu cầu phi chức năng

- NFR1. Độ trễ p95 của `/predict` dưới 100 ms trên một máy CPU.
- NFR2. Triển khai toàn bộ bằng một lệnh `docker compose up`.
- NFR3. Không ghi payload giao dịch vào log; hỗ trợ xác thực bằng API key.
- NFR4. Độ phủ kiểm thử tối thiểu 80%, CI chạy trên mọi pull request.

## 4. Chỉ số thành công

| Cấp | Chỉ số | Mục tiêu | Đo ở đâu |
|---|---|---|---|
| Kinh doanh | Chi phí kỳ vọng (gian lận lọt + kiểm tra thủ công) so với không có model | Giảm ít nhất 30% trên tập test | `thresholds.cost_*` trong metadata, MLflow |
| Kinh doanh | Tỷ lệ giao dịch bị gắn cờ (REVIEW + BLOCK) | Dưới 20% để hàng đợi kiểm tra không quá tải | Grafana "Flag rate", alert `FraudFlagRateSpike` |
| Kinh doanh | Precision của quyết định BLOCK tự động | Từ 90% trên validation | `decision.block_min_precision` |
| Hệ thống | Độ trễ p95 `/predict` | Dưới 100 ms | Histogram Prometheus, alert `FraudApiHighLatency` |
| Hệ thống | Tỷ lệ lỗi 5xx | Dưới 1% (cảnh báo ở 5%) | alert `FraudApiHighErrorRate` |
| Hệ thống | Tính sẵn sàng | 99,5% trong thời gian demo | `up{job="fraud-api"}` |
| Mô hình | PR-AUC trên test theo thời gian | Từ 0,40 (baseline ngẫu nhiên khoảng 0,035) | quality gate, MLflow |
| Mô hình | ROC-AUC | Từ 0,85 | quality gate |
| Mô hình | PSI của đầu vào và điểm số | Dưới 0,2 | Gauge `fraud_drift_psi` |
| Mô hình | Recall trực tuyến từ nhãn phản hồi | Từ 0,5 | alert `FraudLiveRecallLow` |

**Kết quả đối chiếu trên IEEE-CIS** (tập test theo thời gian; chi tiết trong README):

| Mục tiêu | Kết quả | Đạt? |
|---|---|---|
| Giảm chi phí ít nhất 30% | Giảm 59,6% | Đạt |
| Tỷ lệ gắn cờ dưới 20% | 15,6% | Đạt (nhờ ràng buộc `max_flag_rate`) |
| Precision BLOCK từ 90% | 90% trên validation, 85,7% trên test | **Không đạt trên test** do drift |
| p95 dưới 100 ms | 87,9 ms trên máy 2 CPU | Đạt, sát ngưỡng |
| PR-AUC từ 0,40 | 0,483 | Đạt |
| ROC-AUC từ 0,85 | 0,892 | Đạt |

Các ngưỡng PR-AUC 0,40 và ROC-AUC 0,85 được đặt trước khi có kết quả thật và model vượt chúng với biên vừa phải, nên được giữ nguyên. Mục tiêu precision BLOCK không giữ được ngoài tập validation; cách xử lý là chọn ngưỡng BLOCK với biên an toàn (ví dụ yêu cầu 95% trên validation) hoặc chọn lại ngưỡng định kỳ trên dữ liệu mới nhất.

Các giả định chi phí (5 USD cho một lần kiểm tra thủ công, gian lận lọt mất đúng giá trị giao dịch) là giả định của nhóm, đặt trong `configs/config.yaml` mục `decision`. Ngưỡng REVIEW phụ thuộc trực tiếp vào hai con số này. Với hai giả định đó, tối ưu chi phí thuần túy sẽ gắn cờ khoảng một phần tư số giao dịch, vượt năng lực kiểm tra thủ công thực tế; vì vậy có thêm ràng buộc `max_flag_rate: 0.15`. Đường chi phí gần như phẳng trong khoảng 15–25% nên ràng buộc này làm chi phí trên validation chỉ tăng khoảng 2–3%.

## 5. Phạm vi và ràng buộc

**Trong phạm vi**

- Giao dịch thẻ trực tuyến theo schema IEEE-CIS; dùng 45 cột thô (số tiền, mã thẻ, địa chỉ, email, C1 đến C14, bảy cột D, M1 đến M9, loại thiết bị).
- Huấn luyện theo lô, phục vụ trực tuyến, giám sát, cảnh báo, phân tích Responsible AI.

**Ngoài phạm vi**

- Tính đặc trưng tổng hợp theo thời gian thực (feature store), streaming bằng Kafka.
- Tự động huấn luyện lại khi có cảnh báo drift (hiện là quy trình thủ công trong hướng dẫn vận hành).
- 339 cột V của Vesta: bỏ để payload API ở mức hợp lý; đánh đổi là mất một phần độ chính xác.
- Quản lý hàng đợi kiểm tra thủ công, giao diện cho chuyên viên.

**Ràng buộc**

- Dữ liệu đã ẩn danh, không có thuộc tính nhân khẩu học, nên phân tích công bằng chỉ làm được trên thuộc tính đại diện.
- Nhãn gian lận ngoài đời đến trễ (chargeback), nên chỉ số trực tuyến luôn chậm hơn thực tế.
- Chạy trên máy cá nhân, CPU, không GPU.
