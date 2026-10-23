# src/data — TV1

## Nhiệm vụ
- `gaussian.py`: tính hàm mật độ Gaussian 2 chiều đúng công thức.
- `generate_data.py`: lấy mẫu x1, x2 trong miền đề bài, tính y, chia train/validation/test độc lập và lưu CSV.
- CSV thống nhất các cột `x1,x2,y`; metadata lưu seed, miền, μ, C và kích thước split.

## Quy tắc
- Train pool có tối đa 2000 mẫu để chạy thực nghiệm A.
- Validation độc lập; test luôn 100 mẫu.
- Không dùng test để chọn cấu hình.
