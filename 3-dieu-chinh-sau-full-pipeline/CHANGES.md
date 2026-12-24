# Thay đổi trong bản làm việc `replication/tat-ctgan/`

Bản gốc `CTGAN/tat-ctgan/` (giải nén từ phụ lục `mathematics-14-01183-s001.zip`) giữ nguyên để đối chiếu.
Bản làm việc là bản chép nguyên văn, chỉ sửa đúng ba lỗi chặn dưới đây. Không sửa logic mô hình,
không thêm chuẩn hoá, không đụng baseline, không sửa test.

Kiểm tra lại bất cứ lúc nào bằng:

```bash
diff -ru "tat-ctgan" "replication/tat-ctgan" -x raw -x __pycache__ -x .pytest_cache
```

## 1. `data/preprocessing.py`: CLI nhận `--config`

- **Lỗi:** `scripts/run_full_pipeline.sh` gọi `python -m data.preprocessing --config "$CONFIG"`, nhưng
  argparse của `preprocessing.py` chỉ có `--raw_dir`, `--out_dir`, `--train_ratio`, `--val_ratio`, nên
  pipeline dừng ngay bước đầu với lỗi `unrecognized arguments: --config`.
- **Sửa:** thêm tham số `--config` (mặc định `None`). Khi có, đọc YAML và lấy
  `paths.raw_dir`, `paths.processed_dir`, `data.train_ratio`, `data.val_ratio`, ghi đè lên các tham số
  tương ứng. Khi không có `--config`, hành vi giữ nguyên như cũ. Hàm `preprocess()` không đổi.

## 2. `requirements.txt`: thêm `pyarrow`

- **Lỗi:** `preprocessing.py` lưu/đọc `.parquet` (`to_parquet`, `read_parquet`) nhưng `requirements.txt`
  không có engine parquet nào, nên bước lưu dữ liệu đã xử lý báo lỗi `ImportError` trên môi trường sạch.
- **Sửa:** thêm một dòng `pyarrow>=14.0.0` vào cuối tệp.

## 3. Chọn thiết bị: thêm `mps`

- **Lỗi:** mọi chỗ chọn thiết bị chỉ có `cuda`/`cpu`; máy chạy là macOS (Apple Silicon/không CUDA)
  nên sẽ luôn chạy CPU.
- **Sửa:** thay đúng biểu thức
  `torch.device("cuda" if torch.cuda.is_available() else "cpu")` bằng
  `torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))`
  ở 8 chỗ:
  - `experiments/ablation.py:219`
  - `experiments/evaluate.py:201`, `:232`, `:400`
  - `experiments/sequence_length_experiment.py:85`
  - `experiments/synthetic_ratio_experiment.py:66`
  - `models/ctgan.py:248`
  - `models/tat_ctgan.py:43`
- Thứ tự ưu tiên vẫn là `cuda` trước, nên trên máy có CUDA hành vi không đổi.
- Không đụng `tests/test_ctgan.py:107` (test cố định `cpu`), và không đụng các dòng
  `torch.cuda.manual_seed_all` (chỉ chạy khi có CUDA, vô hại).
- **Lưu ý cho các phần sau (chưa kiểm):** MPS không hỗ trợ `float64` và một số phép toán; nếu mô hình
  gặp lỗi trên MPS ở phần 2–3 thì cần ghi nhận, không tự ý sửa logic.
