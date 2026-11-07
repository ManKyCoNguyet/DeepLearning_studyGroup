# EDA Specification – Bắt buộc thực hiện

## A. Audit nguồn và cấu trúc dữ liệu
1. Tổng số ảnh, số video nguồn, số ảnh/video (min, median, mean, max).
2. Tỷ lệ ảnh không đọc được, annotation thiếu, ảnh không có bbox.
3. Tỷ lệ ảnh có 1, 2, 3+ bbox.
4. Bảng mapping `image_id -> file_name -> video_id -> source_video -> source_reference`.
5. Không xác minh được video_id thì dừng bước chia dữ liệu và báo cáo vấn đề.

## B. Phân bố lớp và annotation
- Bar chart: số bbox theo class (Swimming/Drowning).
- Bar chart: số ảnh có từng class; ảnh có đồng thời hai class.
- Histogram/boxplot: số bbox mỗi ảnh.
- Stacked bar: số ảnh và bbox theo class cho từng video (top N + phần còn lại).
- Bảng class imbalance ratio và tỷ lệ ảnh không có đối tượng.

## C. Hình học bounding box
Tính `width`, `height`, `area`, `aspect_ratio`, `center_x`, `center_y`, chuẩn hóa theo kích thước ảnh.
- Histogram: bbox area fraction.
- Histogram: width/height normalized.
- Scatter/hexbin: center_x vs center_y theo class.
- Boxplot: area fraction theo class.
- Bar chart: small/medium/large object counts theo ngưỡng đã công bố trước và dùng nhất quán.
- Contact sheet: bbox overlay trên ảnh mẫu; chọn cả trường hợp thường gặp và khó.

## D. Chất lượng và leakage
- Kiểm tra bbox có tọa độ âm, vượt biên, width/height <= 0, area <= 0.
- Kiểm tra annotation trùng, image_id/file_name trùng, ảnh hỏng.
- Exact duplicate bằng hash; near-duplicate bằng perceptual hash/embedding nếu đủ tài nguyên.
- Kiểm tra frame gần nhau trong cùng video; thống kê khoảng cách frame nếu metadata có.
- Kiểm tra video_id giao nhau giữa Test và Development, và giữa các fold validation.
- Bảng số video/ảnh/class mỗi partition; báo cáo độ lệch phân bố.

## E. Split diagnostics
- Bar chart số video và số ảnh ở Test/Development và từng fold.
- Stacked bar class counts/box counts theo partition.
- Bảng tỷ lệ class, số video, số ảnh, số bbox mỗi split.
- Nếu có video chỉ chứa một class, ghi nhận nguy cơ group split làm lệch phân bố. Ưu tiên thuật toán group-aware có cân bằng nhãn (ví dụ StratifiedGroupKFold nếu nhãn nhóm phù hợp); không phá vỡ nguyên tắc video-group để đạt tỷ lệ ảnh chính xác.

## F. Lưu sản phẩm
- `reports/figures/eda/`: PNG/PDF, tên có số thứ tự.
- `reports/tables/eda/`: CSV.
- `reports/eda_summary.md`: nhận xét, vấn đề phát hiện, quyết định xử lý.
- `data/splits/video_group_manifest.csv`: manifest có video_id và partition/fold.
