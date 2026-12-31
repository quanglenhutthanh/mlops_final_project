# Thành viên và cách đóng góp

Đồ án cuối kỳ môn DDM501. Giảng viên hướng dẫn: TS. Huỳnh Công Việt Ngữ.

## Vai trò và trách nhiệm

| Thành viên | GitHub | Vai trò | Phần phụ trách |
|---|---|---|---|
| Lê Nhựt Thanh Quang | [@quanglenhutthanh](https://github.com/quanglenhutthanh) | Dữ liệu, mô hình, thực nghiệm | Khởi tạo repo và module `experiments/common/`; EDA; bộ 325 đặc trưng và lịch sử thẻ; train và so sánh năm mô hình; các thực nghiệm trong `experiments/`, gồm tái lập TAT-CTGAN; slide |
| Nguyễn Xuân Trường | [@truong0204](https://github.com/truong0204) | MLOps | Khung `fraud-detection/`: pipeline, API, Docker Compose, Prometheus và Grafana, bộ test ban đầu; kích hoạt CI/CD; kiểm chứng Docker từ đầu đến cuối; cập nhật báo cáo Responsible AI; notebook chung của nhóm |
| Bùi Đặng Minh Quân | [@quanminhdangbui1](https://github.com/quanminhdangbui1) | Thực nghiệm xử lý mất cân bằng | Hướng resampling trong `experiments/0-kham-pha/04_smote.ipynb`: under-sampling, over-sampling, SMOTE, Borderline-SMOTE, kết hợp feature engineering và XGBoost (nhánh `exp/smote-v2`) |
| Đỗ Hoàng Tỷ Phú | [@dofu18](https://github.com/dofu18) | Thực nghiệm xử lý mất cân bằng | So sánh class weight và `scale_pos_weight` trong `fraud-detection/notebooks/combo4_end_to_end_with_CW_SPW.ipynb`; autoencoder và denoising autoencoder trong `experiments/0-kham-pha/02_reconstruction.ipynb` (nhánh `rescontruction`) |

## Quy trình làm việc

1. Tách nhánh từ `main`, không commit thẳng vào `main`.
2. Commit từng thay đổi nhỏ, thông điệp nói rõ đã làm gì.
3. Mở pull request vào `main`, mô tả thay đổi và cách kiểm tra.
4. Merge khi CI đạt.

| Tiền tố nhánh | Dùng cho |
|---|---|
| `feature/` | Tính năng mới |
| `exp/` | Thí nghiệm mô hình |
| `fix/` | Sửa lỗi |
| `docs/` | Tài liệu |
| `ci/` | CI/CD |

## Kiểm tra trước khi mở pull request

Với thay đổi trong `fraud-detection/` (cần Python 3.13):

```bash
cd fraud-detection
make install
make lint
make test
```

CI chạy lại lint và test, yêu cầu độ phủ từ 80%, sau đó train thử trên dữ liệu giả và build container. Chi tiết: [06_testing_cicd.md](fraud-detection/docs/06_testing_cicd.md).

## Quy ước chung

- Chia dữ liệu theo thời gian, không chia ngẫu nhiên. Mọi bước cần `fit` chỉ fit trên tập train.
- Metric chính là PR-AUC. Dùng seed 42.
- Không commit dữ liệu Kaggle, file `.env`, API key hay mô hình đã train.
- Sửa `experiments/common/` thì báo cả nhóm, vì ảnh hưởng tới kết quả của mọi người.
- Đổi cổng, lệnh hoặc cấu hình thì sửa tài liệu liên quan trong cùng pull request.
