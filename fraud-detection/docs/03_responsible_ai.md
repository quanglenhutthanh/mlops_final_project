# E. Responsible AI

Phần này mô tả phương pháp, kết quả trên IEEE-CIS (model `20261222-170205-ece4f2`, tập test 118.109 giao dịch) và cách đọc chúng. Bảng đầy đủ nằm trong `reports/responsible_ai_report.md`, sinh lại bằng `python -m fraud.responsible.report`. Trên Apple M3 (chạy trực tiếp), phần SHAP trên 5.000 giao dịch chưa xong sau hơn 18 phút nên số SHAP dưới đây được tính trên 1.000 giao dịch. Trong Docker (Apple M5, 10 CPU) lệnh `docker compose run --build --rm trainer python -m fraud.responsible.report` **chạy trọn vẹn trong 141 giây**, SHAP trên đủ 5.000 giao dịch, với model huấn luyện lại `20261225-160017-ece4f2` (xem `docs/07_verification_log.md`).

## 1. Phân tích công bằng và phát hiện thiên lệch

### 1.1 Hạn chế cần nói trước

IEEE-CIS đã ẩn danh và **không có thuộc tính được bảo vệ** (tuổi, giới tính, dân tộc, nơi cư trú). Vì vậy không thể kết luận hệ thống công bằng hay không theo nghĩa pháp lý. Thứ làm được là kiểm tra chênh lệch trên các **thuộc tính đại diện** có thể tương quan với thu nhập hoặc nhân khẩu học:

| Thuộc tính | Vì sao đáng xem |
|---|---|
| `card6` (debit / credit) | Thẻ ghi nợ phổ biến hơn ở nhóm thu nhập thấp và người trẻ |
| `card4` (tổ chức thẻ) | Một số tổ chức thẻ gắn với phân khúc khách hàng nhất định |
| `DeviceType` (mobile / desktop / thiếu) | Người chỉ dùng điện thoại thường thuộc nhóm thu nhập thấp hơn |
| `email_group` (nhà cung cấp email) | Email miễn phí hoặc ẩn danh so với email trả phí |
| `ProductCD` | Loại sản phẩm, liên quan đến kênh mua |
| `amount_bucket` | Giao dịch nhỏ so với giao dịch lớn |

### 1.2 Tác hại cần đo

Trong phát hiện gian lận, tác hại trực tiếp với người dùng là **bị gắn cờ oan**: khách hợp lệ bị chặn hoặc bị giữ giao dịch để kiểm tra. Do đó chỉ số chính là chênh lệch **tỷ lệ dương tính giả (FPR)** giữa các nhóm (predictive equality). Ngoài ra còn báo cáo:

| Chỉ số | Ý nghĩa | Tiêu chí công bằng tương ứng |
|---|---|---|
| FPR theo nhóm | Khách hợp lệ của nhóm bị gắn cờ oan bao nhiêu | Predictive equality |
| TPR theo nhóm | Gian lận trong nhóm được bắt bao nhiêu (nhóm bị bảo vệ kém hơn chịu thiệt) | Equal opportunity |
| Tỷ lệ gắn cờ theo nhóm | Nhóm bị gắn cờ nhiều hơn bất kể nhãn | Demographic parity |
| Precision theo nhóm | Cờ của nhóm đáng tin đến đâu | Predictive parity |

Quy ước của đồ án (không phải chuẩn pháp lý): đánh dấu **có chênh lệch** khi tỷ số FPR lớn nhất trên nhỏ nhất vượt 2,0 hoặc chênh lệch TPR vượt 0,15, chỉ so các nhóm có từ 200 giao dịch và từ 10 ca gian lận trong tập test.

### 1.3 Cách đọc kết quả

- Tỷ lệ gian lận nền khác nhau giữa các nhóm là bình thường (ví dụ thẻ credit thường bị gian lận nhiều hơn debit). Khi tỷ lệ nền khác nhau, **không thể đồng thời thỏa** demographic parity, equal opportunity và predictive parity. Đồ án ưu tiên cân bằng FPR vì đó là tác hại trực tiếp với khách hợp lệ.
- Chênh lệch tỷ lệ gắn cờ tự nó chưa phải thiên lệch nếu FPR tương đương: nhóm có nhiều gian lận hơn thì bị gắn cờ nhiều hơn là đúng.
- Nhóm nhỏ cho ước lượng nhiễu; các dòng `reliable=False` chỉ để tham khảo.

### 1.4 Kết quả trên IEEE-CIS

Quyết định được phân tích: bị gắn cờ khi điểm từ ngưỡng REVIEW (0,0006) trở lên. Toàn tập test: FPR 12,3%, TPR 80,3%.

| Thuộc tính | Nhóm FPR thấp nhất | Nhóm FPR cao nhất | Tỷ số FPR | Chênh lệch TPR | Vượt quy ước? |
|---|---|---|---|---|---|
| `card4` | mastercard: 11,5% | discover: 36,3% | 3,16 | 0,20 | Có |
| `ProductCD` | W: 9,7% | H: 27,4% (C: 25,9%) | 2,82 | 0,28 | Có |
| `DeviceType` | thiếu: 9,8% | mobile: 25,9% | 2,64 | 0,23 | Có |
| `card6` | debit: 9,2% | credit: 23,0% | 2,50 | 0,25 | Có |
| `amount_bucket` | đến 50 USD: 10,4% | trên 500 USD: 25,7% | 2,47 | 0,06 | Có |
| `email_group` | aol: 7,3% | microsoft: 15,2% | 2,07 | 0,18 | Có |

Nhận xét:

1. **Chênh lệch là thật và lớn, ở cả sáu thuộc tính.** Khách hợp lệ dùng thẻ discover bị gắn cờ oan gấp 3,2 lần thẻ mastercard; khách mua sản phẩm H gấp 2,8 lần sản phẩm W; khách dùng điện thoại gấp 2,6 lần khách không có thông tin thiết bị.
2. **Tỷ lệ gian lận nền giải thích được một phần, không phải tất cả.** Discover, mobile và credit đều có tỷ lệ nền cao hơn nhóm đối chứng (9,0%, 11,4%, 6,5%). Nhưng sản phẩm H chỉ có 5,9% gian lận mà FPR cao hơn cả sản phẩm C có 13,4%.
3. **Nhóm rủi ro thấp lại được bảo vệ kém hơn.** TPR ở sản phẩm W là 67,9% và ở nhóm thiếu thông tin thiết bị 68,7%, so với 90,9% ở sản phẩm C và 89,1% ở mobile.
4. **"Thiếu dữ liệu" là một nhóm.** 80% giao dịch test không có `DeviceType`. Nhóm thiếu `card6` chỉ có 743 giao dịch với 15 ca gian lận nhưng đạt TPR 100%, nên phần lớn chênh lệch TPR của `card6` và `card4` đến từ một ước lượng nhiễu.
5. **Chiều ngược với giả thuyết ban đầu ở mục 1.1.** Thẻ debit, vốn được coi là đại diện cho nhóm thu nhập thấp, lại có FPR thấp hơn credit. Mobile thì đúng như lo ngại.
6. **So với bản 54 đặc trưng** (số theo tài liệu bản đó, ngưỡng REVIEW khác nhau): FPR của sản phẩm C và mobile thấp hơn (36,0% và 31,6% trước đây), nhưng discover cao hơn (29,0% trước đây) và mức tiền nay cũng vượt quy ước.

Giới hạn của kết luận: các nhóm trên không phải thuộc tính được bảo vệ; không có khoảng tin cậy; và chỉ đo ở ngưỡng REVIEW, chưa đo ở ngưỡng BLOCK.

### 1.5 Biện pháp giảm thiểu khi phát hiện chênh lệch

1. Kiểm tra xem chênh lệch đến từ dữ liệu (nhóm thiếu nhiều trường hơn, ví dụ `DeviceType` thiếu) hay từ model.
2. Thử bỏ đặc trưng đại diện gây chênh lệch và đo lại cả hiệu năng lẫn công bằng; ghi rõ đánh đổi.
3. Dùng ngưỡng REVIEW riêng theo nhóm để cân bằng FPR. Cần cân nhắc pháp lý vì đây là đối xử khác nhau có chủ ý.
4. Với nhóm có FPR cao, chuyển BLOCK tự động thành REVIEW để luôn có người xem.
5. Theo dõi các chỉ số này định kỳ sau mỗi lần huấn luyện lại; `make report` nằm trong CI nên báo cáo được sinh ở mọi lần build.

## 2. Khả năng giải thích

Hệ thống dùng **TreeSHAP** do LightGBM tính trực tiếp (`pred_contrib=True`): giá trị SHAP chính xác cho mô hình cây, không cần thư viện `shap` trong image phục vụ.

| Mức | Công cụ | Dùng cho ai |
|---|---|---|
| Toàn cục | `reports/shap_importance.png` và `.csv`: trung bình trị tuyệt đối SHAP trên mẫu test | Kỹ sư ML, bộ phận tuân thủ: model dựa vào đâu, có dựa quá nhiều vào thuộc tính đại diện không |
| Cục bộ | `POST /explain`: top-k đặc trưng đóng góp cho một giao dịch | Chuyên viên điều tra: vì sao giao dịch này bị gắn cờ |

Kết quả toàn cục trên IEEE-CIS (trung bình trị tuyệt đối SHAP, mẫu 1.000 giao dịch test): `C13` (0,48), `fe_card1_days_since_first` (0,32), `C1` (0,27), `C14` (0,22), `C5` (0,19), `fe_card1_amt_mean_prev` (0,17), `TransactionAmt` (0,17), `card1` (0,16), `C2` (0,16), `V70` (0,14). Model dựa chủ yếu vào các bộ đếm hành vi (C\*), lịch sử thẻ và số tiền; 19 đặc trưng lịch sử thẻ chiếm 17% tổng |SHAP|.

Chạy lại trên 5.000 giao dịch test với model `20261225-160017-ece4f2` cho cùng thứ tự ở năm vị trí đầu: `C13` (0,44), `fe_card1_days_since_first` (0,26), `C1` (0,24), `C14` (0,20), `C5` (0,18), tiếp theo `TransactionAmt` (0,16), `fe_card1_amt_mean_prev` (0,16), `card1` (0,15), `V70` (0,14), `card6` (0,14); lịch sử thẻ chiếm 16,6% tổng |SHAP|. Kết luận ở trên không đổi khi tăng cỡ mẫu.

Trong các thuộc tính dùng để phân tích công bằng, `card6` đứng thứ 11 và `ProductCD` thứ 29, còn `card4` (90) và `DeviceType` (142) gần như không đóng góp. Dù vậy `card4` lại có tỷ số FPR lớn nhất, nên chênh lệch nhiều khả năng đến gián tiếp qua các đặc trưng tương quan với nhóm. Hệ quả: bỏ các cột đại diện khỏi model chưa chắc giảm được chênh lệch.

Ví dụ cục bộ: giao dịch có điểm cao nhất tập test (là gian lận thật) được giải thích chủ yếu bởi `C1 = 86`, đóng góp 2,95 log-odds.

Giới hạn của phần giải thích:

- Đóng góp tính theo log-odds và chỉ có khi mô hình được phục vụ là LightGBM. Mô hình khác thì `/explain` trả 501 và báo cáo bỏ phần SHAP.
- Đặc trưng ẩn danh (C1, D1...) khiến giải thích khó chuyển thành ngôn ngữ cho khách hàng. "C1 cao" không nói được gì với người ngoài; cần bảng diễn giải nghiệp vụ nếu dùng để thông báo cho khách.
- SHAP mô tả model, không mô tả quan hệ nhân quả ngoài đời.
- Đặc trưng mã hóa thứ tự (ví dụ `ProductCD = 0.0`) hiển thị mã, không phải nhãn gốc.

## 3. Quyền riêng tư dữ liệu

| Khía cạnh | Thực hiện trong đồ án | Cần thêm khi triển khai thật |
|---|---|---|
| Dữ liệu huấn luyện | IEEE-CIS đã ẩn danh; dữ liệu thô không đưa vào git (`.gitignore`), không đưa vào image (`.dockerignore`) | Mã hóa khi lưu, phân quyền truy cập, thời hạn lưu trữ |
| Tối thiểu dữ liệu | API chỉ nhận các trường trong schema và từ chối trường lạ (`extra="forbid"`). Tuy vậy schema rộng hơn bản trước nhiều: 452 trường, gồm thông tin thiết bị, định danh và lịch sử thẻ; 143 cột V được nhận nhưng model không dùng | Bỏ các cột V không dùng khỏi schema, rà soát định kỳ các trường còn lại |
| Log | Không ghi payload; chỉ ghi mã băm của mã giao dịch và quyết định ở mức debug | Chính sách lưu log, ẩn danh hóa trước khi chuyển sang hệ thống phân tích |
| Metric | Chỉ có số tổng hợp (histogram, counter); nhãn Prometheus không chứa mã giao dịch hay giá trị thô | |
| Bộ đệm feedback | Giữ trong bộ nhớ ánh xạ mã giao dịch sang "đã gắn cờ hay chưa", tối đa 50.000 mục, mất khi khởi động lại | Lưu có thời hạn, mã hóa |
| Truy cập | API key tùy chọn qua header `X-API-Key` | TLS, xác thực hai chiều giữa dịch vụ, giới hạn tần suất, tách quyền cho `/explain` và `/model/reload` |
| Artifact model | Chứa bảng tần suất theo mã thẻ ẩn danh (`card1`), địa chỉ và thiết bị | Với dữ liệu thật đây là thông tin dẫn xuất từ dữ liệu cá nhân, phải bảo vệ như dữ liệu gốc |

Về pháp lý, hệ thống thật xử lý dữ liệu thanh toán phải tuân thủ PCI DSS và luật bảo vệ dữ liệu cá nhân nơi vận hành (ví dụ GDPR ở châu Âu, các quy định về bảo vệ dữ liệu cá nhân ở Việt Nam). GDPR còn quy định quyền của cá nhân đối với quyết định hoàn toàn tự động có ảnh hưởng đáng kể; mức REVIEW có người tham gia và endpoint giải thích là hai thành phần phục vụ yêu cầu này. Đồ án chưa được rà soát pháp lý.

## 4. Hệ quả đạo đức

**Ai chịu thiệt khi hệ thống sai**

- Khách hợp lệ bị chặn: mất giao dịch có thể quan trọng (vé, thuốc, hóa đơn), bị coi như nghi phạm, và thường không biết vì sao. Người ít lựa chọn thanh toán thay thế chịu thiệt nặng hơn.
- Nạn nhân gian lận bị bỏ lọt: mất tiền và thời gian khiếu nại.
- Nhân viên kiểm tra: hàng đợi quá tải làm giảm chất lượng xem xét, dễ duyệt theo gợi ý của máy (automation bias).

**Các vấn đề cụ thể**

1. **Vòng lặp phản hồi.** Giao dịch bị chặn không bao giờ có nhãn thật. Model huấn luyện lại trên dữ liệu đã bị chính nó lọc sẽ tự củng cố định kiến. Biện pháp: cho qua ngẫu nhiên một tỷ lệ nhỏ giao dịch bị gắn cờ có giá trị thấp để thu nhãn không thiên lệch; chưa cài trong đồ án.
2. **Nhãn không hoàn hảo.** Nhãn gian lận đến từ chargeback: gian lận không ai khiếu nại bị ghi là hợp lệ, và có cả khiếu nại gian dối. Model học đúng những sai lệch này.
3. **Thiếu minh bạch với khách hàng.** Giải thích quá chi tiết giúp kẻ gian né model; giải thích quá ít thì khách không có cơ sở khiếu nại. Cần quy trình khiếu nại do con người xử lý, độc lập với model.
4. **Đối kháng.** Kẻ gian thích nghi với model; đó chính là nguồn concept drift. Giám sát drift là điều kiện tối thiểu, không phải giải pháp.
5. **Tự động hóa quá mức.** Mức BLOCK tự động chỉ bật khi precision trên validation từ 90%; nếu không ngưỡng nào đạt, hệ thống không bao giờ tự chặn mà chỉ chuyển REVIEW. Trên test, precision của BLOCK chỉ còn 81,2%, tức gần một trong năm giao dịch bị chặn tự động là oan.
6. **Giả định chi phí mang giá trị.** Hàm chi phí hiện chỉ tính tiền của doanh nghiệp (chargeback và công kiểm tra), không tính thiệt hại của khách bị chặn oan. Thêm một khoản chi phí cho mỗi false positive sẽ đẩy ngưỡng lên; đây là lựa chọn về giá trị, cần người chịu trách nhiệm kinh doanh quyết định, không phải lựa chọn kỹ thuật.

**Trách nhiệm giải trình**

Mỗi phản hồi của API kèm `model_version`; mỗi phiên bản có bản ghi trên MLflow gồm tham số, chỉ số, fingerprint dữ liệu và commit git. Từ một quyết định bất kỳ có thể truy ngược model, dữ liệu và code đã tạo ra nó.
