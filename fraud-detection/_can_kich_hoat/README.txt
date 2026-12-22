Hai file trong thư mục này không ghi được vào đúng vị trí từ xa (ứng dụng chặn ghi Makefile và .github/workflows).
Chạy hai lệnh sau tại thư mục gốc fraud-detection để đặt chúng vào đúng chỗ:

    mv _can_kich_hoat/Makefile.txt Makefile
    mkdir -p .github/workflows && mv _can_kich_hoat/github-actions-ci.yml.txt .github/workflows/ci.yml

Sau đó có thể xóa thư mục _can_kich_hoat.
