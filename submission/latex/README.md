# Báo cáo theo format MDPI (source LaTeX)

File chính: `bao-cao-mdpi.tex`. Tài liệu tham khảo viết sẵn trong file (`thebibliography`), không cần file `.bib`.

**Source này chưa được biên dịch thử**: máy soạn không có LaTeX và không có template MDPI. Mới chỉ rà bằng script: ngoặc và môi trường đóng mở khớp, nhãn và trích dẫn đủ, số cột của mọi bảng khớp.

## Cách biên dịch

Trên Overleaf:

1. Vào Templates, tìm "MDPI Article Template", bấm Open as Template.
2. Tải `bao-cao-mdpi.tex` lên project đó (thư mục `Definitions/` của template phải nằm cạnh file).
3. Đặt `bao-cao-mdpi.tex` làm Main document, compiler pdfLaTeX, rồi Recompile.

Trên máy: tải template từ trang "LaTeX Template" của MDPI, giải nén, chép thư mục `Definitions/` vào đây, rồi chạy `pdflatex bao-cao-mdpi.tex` hai lần.

## Nếu gặp lỗi

- **Lỗi font hoặc dấu tiếng Việt:** template MDPI không thiết kế cho tiếng Việt. File dùng gói `vietnam` (vntex) để bật mã T5. Nếu chữ có dấu bị lỗi, thử thay dòng `\usepackage[utf8]{vietnam}` bằng `\usepackage[T5]{fontenc}`.
- **Option clash for package inputenc:** đổi `\usepackage[utf8]{vietnam}` thành `\usepackage{vietnam}`.
- **Journal `mathematics` không nhận:** đổi `mathematics` ở dòng `\documentclass` thành `journal`.

## Chỗ cần điền

Tìm chữ `TODO` trong file: tên đầy đủ (có dấu) của các thành viên, đơn vị, địa chỉ liên hệ, đóng góp của từng người.
