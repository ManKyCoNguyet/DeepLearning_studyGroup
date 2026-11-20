# 02 – PYTORCH

## Mục đích
Chứa toàn bộ mã nguồn PyTorch sau khi chuyển đổi từ các notebook Keras gốc.

## Quy tắc chung cho mỗi module
- Tách phần dữ liệu, mô hình, huấn luyện và đánh giá khi phù hợp; không cần tạo cấu trúc quá phức tạp.
- Có file chạy chính hoặc notebook PyTorch rõ ràng.
- Có README riêng ghi notebook Keras nguồn, cách cài đặt dữ liệu, lệnh chạy, đầu ra kỳ vọng và các điểm khác biệt khi chuyển đổi.
- Không commit checkpoint hoặc dataset lớn nếu không cần thiết; ghi hướng dẫn tạo/tải lại.
- Kiểm tra thiết bị CPU/GPU và đường dẫn tương đối.

Các nhóm module được tổ chức trong các thư mục con bên dưới.
