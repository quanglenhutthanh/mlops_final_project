# submission

Thư mục nộp bài phần thực nghiệm của đồ án DDM501 (phát hiện gian lận trên IEEE-CIS).
Ba thư mục thực nghiệm đánh số theo thứ tự trình bày trên slide và theo mục của `BAO-CAO.md`.

| Thư mục | Thực nghiệm | Mục báo cáo |
|---|---|---|
| `1-ma-tran-mo-hinh/` | Ma trận ba bộ feature × năm mô hình, chấm từng giao dịch | 1 |
| `2-full-pipeline/` | Chạy full pipeline của tác giả TAT-CTGAN | 2 |
| `3-dieu-chinh-sau-full-pipeline/` | Chạy lại từng stage, các điều chỉnh để cải thiện mô hình | 3 |
| `archive/` | Thực nghiệm giai đoạn đầu, không còn trên slide | Phụ lục A, B, C |
| `common/` | Code dùng chung | |
| `slides/` | Slide thuyết trình (`slides-thuc-nghiem.tex`) | |
| `latex/` | Bản LaTeX của báo cáo | |

## Slide nào chạy bằng notebook nào

| Slide | Notebook hoặc script | File kết quả |
|---|---|---|
| 431 cột gốc: LightGBM 0,544 | `1-ma-tran-mo-hinh/notebooks/13_matrix_cpu.ipynb` (LR, Random Forest, LightGBM), `13_matrix_dl.ipynb` (MLP, GRU) | `1-ma-tran-mo-hinh/ket-qua/results_13_cpu.csv` (LR, Random Forest, LightGBM), `results_13_dl_rerun.csv` (MLP, GRU), các dòng `raw431` |
| Bộ tự làm: LightGBM 0,571 | Hai notebook trên | Cùng hai file, các dòng `combo4_330` |
| Bộ Kaggle: LightGBM 0,575 | Hai notebook trên | Cùng hai file, các dòng `kaggle263` |
| Full pipeline: TAT-CTGAN 0,658 | Không có notebook; `2-full-pipeline/code-da-va/scripts/run_full_pipeline.sh` | `2-full-pipeline/ket-qua/per_seed_results_seed42.json`, log trong `2-full-pipeline/logs/` |
| Điều chỉnh sau full pipeline | Năm notebook trong `3-dieu-chinh-sau-full-pipeline/notebooks/`, bảng dưới | `3-dieu-chinh-sau-full-pipeline/ket-qua/` |

Các lượt trên slide điều chỉnh:

| Lượt | ROC-AUC | Notebook |
|---|---:|---|
| `03a`, code tác giả nguyên trạng | 0,679 | `03a_stage2_thu.ipynb` |
| `03c`, bỏ khóa thẻ và chuẩn hóa | 0,846 | `03c_stage2_chuan_hoa.ipynb` |
| `03h`, CTGAN của thư viện | 0,850 | `03h_stage2_ctgan_thu_vien.ipynb` |
| `03g`, không trộn mẫu CTGAN | 0,899 | `03g_stage2_khong_ctgan.ipynb` |
| `03b`, XGBoost đối chứng | 0,912 | `03b_xgb_chan_doan.ipynb` |

Dữ liệu đầu vào của các lượt trên:

- Ma trận: `1-ma-tran-mo-hinh/notebooks/13a_build_matrix_cache.ipynb` dựng bộ 431 cột gốc và bộ tự làm; bộ Kaggle do `1-ma-tran-mo-hinh/code/dung-feature/10a_build_causal.py` dựng (không có notebook, log ở `1-ma-tran-mo-hinh/ket-qua/10a_build_causal.log`).
- Stage 1 (mẫu giả của CTGAN): `3-dieu-chinh-sau-full-pipeline/notebooks/02b_ctgan_can_bang.ipynb`, `02c_ctgan_thu_vien.ipynb`.
- Kiểm tra dữ liệu và số chuỗi: `01_data_check.ipynb`, `01b_truy_nguon_89432.ipynb`.
- Hai phép chẩn đoán ở phụ lục slide: `3-dieu-chinh-sau-full-pipeline/diagnostics/t1_inject_test.py`, `t2a_sliding_split.py`.

Ba slide ma trận dùng đúng số in trong output của hai notebook `13_matrix_cpu.ipynb` và `13_matrix_dl.ipynb`. MLP và GRU còn một lượt chạy trước bằng script (`results_13_dl.csv`), lệch tới 0,010 PR-AUC và 0,025 ROC-AUC so với lượt trong notebook; xem `1-ma-tran-mo-hinh/13_report.md`.
