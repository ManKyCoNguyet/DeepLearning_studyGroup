# Data

FER2013 là dữ liệu đầu vào của bài tập. Nhóm không đưa dữ liệu gốc vào ZIP để tránh phân phối lại dữ liệu không thuộc quyền sở hữu của nhóm.

## Cấu trúc
- `raw/fer2013.csv`: file CSV tải từ Kaggle.
- `processed/fer2013_manifest.csv`: manifest do script tạo, gồm index, usage, label, image_shape và pixel_count.

## Kiểm tra
CSV cần có các cột `emotion`, `pixels`, `Usage`. Mỗi ảnh có 48*48=2304 pixel. Nhãn hợp lệ 0..6.
