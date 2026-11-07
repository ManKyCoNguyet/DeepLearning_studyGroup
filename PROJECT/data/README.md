# data
- `raw/`: dữ liệu tải nguyên trạng, chỉ đọc; không commit dữ liệu lớn.
- `processed/`: ảnh/annotation đã chuẩn hóa.
- `splits/`: manifest CSV/JSON chứa `image_id`, `file_name`, `video_id`, `partition`, `fold`, `source_video`.
- `samples/`: vài mẫu nhỏ để kiểm thử pipeline, không đại diện cho phân bố toàn bộ dữ liệu.

**Bắt buộc:** split theo `video_id`. Cùng video không được xuất hiện ở nhiều partition/fold. Test được tách theo video trước khi tạo 3 folds trên Development. Lưu seed, thuật toán, timestamp, phiên bản manifest và checksum.