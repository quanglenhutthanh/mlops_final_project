# E. Responsible AI

Phần này mô tả phương pháp, kết quả trên IEEE-CIS (model `20261213-083558-70c978`, tập test 118.108 giao dịch) và cách đọc chúng. Bảng đầy đủ nằm trong `reports/responsible_ai_report.md`, sinh lại bằng `make report`.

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

Quyết định được phân tích: bị gắn cờ khi điểm từ ngưỡng REVIEW (0,460) trở lên. Toàn tập test: FPR 13,5%, TPR 75,4%.

| Thuộc tính | Nhóm FPR thấp nhất | Nhóm FPR cao nhất | Tỷ số FPR | Chênh lệch TPR | Vượt quy ước? |
|---|---|---|---|---|---|
| `ProductCD` | W: 10,3% | C: 36,0% | 3,49 | 0,36 | Có |
| `DeviceType` | thiếu: 10,6% | mobile: 31,6% | 2,99 | 0,33 | Có |
| `card6` | debit: 10,4% | thiếu: 24,9% (credit: 23,9%) | 2,40 | 0,25 | Có |
| `email_group` | aol: 8,3% | microsoft: 19,4% | 2,34 | 0,55 | Có |
| `card4` | visa: 13,0% | discover: 29,0% | 2,23 | 0,21 | Có |
| `amount_bucket` | 50–150 USD: 11,5% | trên 500 USD: 20,4% | 1,78 | 0,12 | Không |

Nhận xét:

1. **Chênh lệch là thật và lớn.** Khách hợp lệ dùng điện thoại bị gắn cờ oan gấp ba lần khách không có thông tin thiết bị (31,6% so với 10,6%); khách hợp lệ mua sản phẩm C bị gắn cờ oan gấp 3,5 lần sản phẩm W; thẻ credit gấp 2,3 lần thẻ debit.
2. **Chênh lệch đi theo tỷ lệ gian lận nền.** Các nhóm FPR cao cũng là nhóm gian lận nhiều: mobile 11,4%, sản phẩm C 13,4%, credit 6,5%, so với 2,0%, 1,9% và 2,5% ở nhóm đối chứng. Model học đúng rằng các nhóm này rủi ro hơn, và khách hợp lệ trong nhóm gánh hậu quả. Đây là dạng thiên lệch thống kê điển hình: đúng về trung bình, bất công với cá nhân.
3. **Nhóm rủi ro thấp lại được bảo vệ kém hơn.** TPR ở sản phẩm W chỉ 57,2% và ở nhóm thiếu thông tin thiết bị 58,3%, so với trên 90% ở sản phẩm C và mobile; người dùng email aol chỉ 33,6%. Một ngưỡng chung cho mọi nhóm bỏ lọt nhiều gian lận ở nơi gian lận hiếm.
4. **"Thiếu dữ liệu" là một nhóm.** 80% giao dịch test không có `DeviceType`; nhóm thiếu `card6` có FPR cao nhất của thuộc tính đó (743 giao dịch, ước lượng còn nhiễu). Việc thiếu thông tin tự nó ảnh hưởng đến cách khách được đối xử.
5. **Chiều ngược với giả thuyết ban đầu ở mục 1.1.** Thẻ debit, vốn được coi là đại diện cho nhóm thu nhập thấp, lại có FPR thấp hơn credit. Mobile thì đúng như lo ngại. Giả thuyết về nhóm chịu thiệt cần được kiểm tra bằng số liệu, không suy từ trực giác.
6. Mức tiền giao dịch không vượt quy ước, dù giao dịch trên 500 USD bị gắn cờ oan nhiều hơn.

Giới hạn của kết luận: các nhóm trên không phải thuộc tính được bảo vệ; không có khoảng tin cậy; và chỉ đo ở ngưỡng REVIEW. Ở ngưỡng BLOCK (chặn 0,8% giao dịch) số ca trong từng nhóm quá ít để so sánh.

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

Kết quả toàn cục trên IEEE-CIS (trung bình trị tuyệt đối SHAP, mẫu 5.000 giao dịch test): `C13` (0,39), `freq_card1` (0,26), `TransactionAmt` (0,23), `C1` (0,22), `M4` (0,20), `C5`, `D4`, `D1`, `card1`, `amt_cents`. Model dựa chủ yếu vào các bộ đếm hành vi (C\*), khoảng thời gian (D\*), danh tính thẻ và số tiền. Các thuộc tính đại diện dùng trong phân tích công bằng (`ProductCD`, `card6`, `DeviceType`) không nằm trong 12 đặc trưng mạnh nhất, nên chênh lệch FPR giữa các nhóm nhiều khả năng đến gián tiếp qua các đặc trưng hành vi tương quan với nhóm, chứ không chỉ từ chính cột đó. Hệ quả: bỏ các cột đại diện khỏi model chưa chắc giảm được chênh lệch.

Ví dụ cục bộ: giao dịch có điểm cao nhất tập test (0,99995, là gian lận thật) được giải thích chủ yếu bởi `C1 = 103`, tức bộ đếm gắn với thẻ cao bất thường.

Giới hạn của phần giải thích:

- Đóng góp tính theo log-odds của thành phần LightGBM. Khi model được chọn là ensemble, phần của Isolation Forest và autoencoder không được giải thích; API ghi rõ điều này trong trường `note`.
- Đặc trưng ẩn danh (C1, D1...) khiến giải thích khó chuyển thành ngôn ngữ cho khách hàng. "C1 cao" không nói được gì với người ngoài; cần bảng diễn giải nghiệp vụ nếu dùng để thông báo cho khách.
- SHAP mô tả model, không mô tả quan hệ nhân quả ngoài đời.
- Đặc trưng mã hóa thứ tự (ví dụ `ProductCD = 0.0`) hiển thị mã, không phải nhãn gốc.

## 3. Quyền riêng tư dữ liệu

| Khía cạnh | Thực hiện trong đồ án | Cần thêm khi triển khai thật |
|---|---|---|
| Dữ liệu huấn luyện | IEEE-CIS đã ẩn danh; dữ liệu thô không đưa vào git (`.gitignore`), không đưa vào image (`.dockerignore`) | Mã hóa khi lưu, phân quyền truy cập, thời hạn lưu trữ |
| Tối thiểu dữ liệu | API chỉ nhận 45 trường model cần; từ chối trường lạ (`extra="forbid"`), nên không vô tình thu thêm dữ liệu cá nhân | Rà soát định kỳ từng trường còn cần hay không |
| Log | Không ghi payload; chỉ ghi mã băm của mã giao dịch và quyết định ở mức debug | Chính sách lưu log, ẩn danh hóa trước khi chuyển sang hệ thống phân tích |
| Metric | Chỉ có số tổng hợp (histogram, counter); nhãn Prometheus không chứa mã giao dịch hay giá trị thô | |
| Bộ đệm feedback | Giữ trong bộ nhớ ánh xạ mã giao dịch sang "đã gắn cờ hay chưa", tối đa 50.000 mục, mất khi khởi động lại | Lưu có thời hạn, mã hóa |
| Truy cập | API key tùy chọn qua header `X-API-Key` | TLS, xác thực hai chiều giữa dịch vụ, giới hạn tần suất, tách quyền cho `/explain` và `/model/reload` |
| Artifact model | Chứa bảng tần suất và trung bình số tiền theo mã thẻ ẩn danh (`card1`) | Với dữ liệu thật đây là thông tin dẫn xuất từ dữ liệu cá nhân, phải bảo vệ như dữ liệu gốc |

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
5. **Tự động hóa quá mức.** Mức BLOCK tự động chỉ bật khi precision trên validation từ 90%; nếu không ngưỡng nào đạt, hệ thống không bao giờ tự chặn mà chỉ chuyển REVIEW. Ngưỡng 90% vẫn có nghĩa là khoảng một trong mười giao dịch bị chặn tự động là oan.
6. **Giả định chi phí mang giá trị.** Hàm chi phí hiện chỉ tính tiền của doanh nghiệp (chargeback và công kiểm tra), không tính thiệt hại của khách bị chặn oan. Thêm một khoản chi phí cho mỗi false positive sẽ đẩy ngưỡng lên; đây là lựa chọn về giá trị, cần người chịu trách nhiệm kinh doanh quyết định, không phải lựa chọn kỹ thuật.

**Trách nhiệm giải trình**

Mỗi phản hồi của API kèm `model_version`; mỗi phiên bản có bản ghi trên MLflow gồm tham số, chỉ số, fingerprint dữ liệu và commit git. Từ một quyết định bất kỳ có thể truy ngược model, dữ liệu và code đã tạo ra nó.
