# archive

Các phần của `submission/` không còn slide nào dùng (slide: `slides/slides-thuc-nghiem.tex`, bản 18 frame, 22/12/2026).
Đây vẫn là thực nghiệm đã chạy thật và vẫn được mô tả trong `BAO-CAO.md` (phụ lục A, B, C và một phần mục 3).
Đường dẫn bên trong giữ nguyên như trước khi chuyển: `archive/<thư mục cũ>/...`.

| Thư mục | Nội dung | Vì sao không còn trên slide |
|---|---|---|
| `1-lightgbm/` | 7 notebook `00`–`07`, `07_report.md`, 5 file kết quả | Giai đoạn chia 80/20 đã bỏ khỏi slide |
| `2-kaggle-top1/` | Notebook `08`, `10`, notebook gốc của Kaggle; báo cáo `08`, `09`, `10`; code và kết quả pilot 08b, 09, 10, 10b | Kết quả chạy theo Kaggle hạng nhất trên chia 80/20 đã bỏ khỏi slide |
| `3-feature-bai-bao-theo-chuoi/` | Toàn bộ pilot 12 và 12b: notebook, code, kết quả, báo cáo | Bảng hai cách chấm đã bỏ khỏi slide |
| `4-tai-lap-tung-stage/` (nay là `3-dieu-chinh-sau-full-pipeline/`) | Notebook `02a`, `03d` (chưa có output), `03f`, `04`; `ket-qua/stage2_alg1/`; `diagnostics/t2a_subset.*`; `reports/04-ra-chuoi-va-don-vi-cham.md` | Các lượt này không có trên bảng điều chỉnh của slide |

Phần slide vẫn dùng đã được gom về `1-ma-tran-mo-hinh/code/dung-feature/` (log ở `1-ma-tran-mo-hinh/ket-qua/`):
- `features.py` (trước ở `1-lightgbm/code/`): feature tự làm của bộ 325 cột.
- `kaggle.py`, `kaggle_state.py`, `10a_build_causal.py` (trước ở `2-kaggle-top1/code/`): bộ Kaggle tính đến hiện tại và cách chia 70/10/20.
- `08_kaggle_pipeline.py` và log của nó: số cột 216, 263.
- `10_ml_vs_dl_tabular.py`: tham số LightGBM đã tinh chỉnh, cấu hình MLP.

Hai thư mục `1-lightgbm/` và `2-kaggle-top1/` ở thư mục gốc vì vậy không còn.
