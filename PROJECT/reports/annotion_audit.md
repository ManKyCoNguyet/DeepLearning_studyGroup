# Annotation Audit
- Task: N03 – Chuẩn hóa annotation sang COCO JSON và validate bbox
- Người phụ trách: Nghi

## 1. Mục đích và phạm vi
- Mục đích: chuyển chú thích YOLO sang COCO JSON và kiểm tra tính hợp lệ của khung bao (*bounding box*, bbox), nhằm cung cấp bộ chú thích thống nhất cho bốn mô hình, phân tích khám phá dữ liệu (EDA) và bộ đánh giá (*evaluator*).
- Đầu ra: `data/processed/annotations_coco.json`, `reports/annotation_audit.md`.
- Hàm thực hiện: `convert_to_coco()`, `validate_coco()`, `validate_bbox()`.
- Người nhận: cả bốn nhóm phụ trách mô hình (*model owners*).
- Nguyên tắc: không sửa hoặc xóa dữ liệu gốc; ghép ảnh với nhãn theo tên tệp (không kèm phần mở rộng); mọi ảnh hoặc bbox bị loại hay bị chỉnh đều được ghi vào báo cáo, không loại bỏ âm thầm.

## 2. Quy ước chuyển đổi

### 2.1. Định dạng tọa độ
- YOLO (gốc): `class_id x_center y_center width height`, giá trị chuẩn hóa trong [0, 1].
- COCO (đầu ra): `bbox = [x, y, w, h]`, tính bằng pixel tuyệt đối, gốc tại góc trên trái của ảnh.
- Công thức với ảnh kích thước `W × H`: `x = (x_center − width/2)·W`, `y = (y_center − height/2)·H`, `w = width·W`, `h = height·H`.
- Các mô hình cần định dạng `xyxy` tự quy đổi từ COCO bằng `x2 = x + w`, `y2 = y + h`.

### 2.2. Ánh xạ lớp
Mã lớp của YOLO được giữ nguyên làm `category_id` trong COCO (`category_id_offset = 0`), không thay đổi ý nghĩa lớp. Ánh xạ được xác nhận:
- `0` → Drowning
- `1` → Swimming

Mô hình yêu cầu chừa mã 0 cho nền (*background*), ví dụ Faster R-CNN của torchvision, tự cộng 1 ở phía mô hình hoặc gọi lại hàm với `category_id_offset = 1`.

## 3. Quy tắc kiểm tra và xử lý

### 3.1. Kiểm tra từng bbox (`validate_bbox()`)
- Bbox bị **loại** (ghi nhận là `rejected`) khi: dòng nhãn không đủ 5 giá trị hoặc chứa giá trị không hữu hạn; `class_id` ngoài ánh xạ lớp; giá trị YOLO ngoài khoảng hợp lệ; tọa độ âm; chiều rộng hoặc chiều cao ≤ 0; vượt khỏi kích thước ảnh.
- Bbox bị **cắt biên** (ghi nhận là `clipped`) khi vượt biên không quá `tol_px` = 0,5 pixel do sai số làm tròn.

### 3.2. Kiểm tra cấu trúc COCO (`validate_coco()`)
- Có đủ ba khóa `images`, `categories`, `annotations`; không trùng `id` của ảnh, lớp, annotation và không trùng `file_name`.
- Kích thước ảnh hợp lệ; `image_id` và `category_id` của mỗi annotation đều tồn tại.
- Mỗi bbox hợp lệ với `tol_px = 0`; `area` khớp `w·h`; có trường `iscrowd`; tên và mã lớp khớp ánh xạ ở mục 2.2.
- Ảnh không có annotation chỉ bị đánh dấu cảnh báo. Ảnh không có dòng ánh xạ hoặc chưa được xác minh trong `video_mapping.csv` bị loại khỏi COCO khi `require_verified = True` và được ghi vào báo cáo (`image_skipped`).

## 4. Kết quả

### 4.1. Tổng quan
Sau khi loại bỏ ảnh `unresolved`, dữ liệu khi đưa vào COCO còn 1355 đối tượng.

| Chỉ tiêu | Kết quả |
|---|---|
| Ảnh trong inventory | 2000 |
| Ảnh đưa vào COCO | 1355 (kích thước 640 × 640) |
| Ảnh không có trong COCO | 645 |
| Tổng số bbox trong tệp nhãn | 2650 |
| Annotation trong COCO | 1461 |
| Bbox bị loại (`rejected`) | 0 |
| Bbox bị cắt biên (`clipped`) | 0 |
| Ảnh không có annotation | 0 |



### 4.2. Phân bố lớp trong COCO

| Lớp | `category_id` | Số bbox | Tỷ lệ (%) |
|---|---|---|---|
| Drowning | 0 | 715 | 48,9 |
| Swimming | 1 | 746 | 51,1 |


### 4.3. Kết quả `validate_coco()`
- Không có bbox trùng lặp trong cùng một ảnh. Có 105 bbox chạm biên ảnh nhưng không vượt biên nên hợp lệ.
- Kích thước bbox: chiều rộng nhỏ nhất 24,5 px, chiều cao nhỏ nhất 31 px; diện tích từ 1134 đến 345600 px² (trung vị 29570 px²).


## 5. Đối chiếu tiêu chí nghiệm thu
- Mã lớp cố định: đạt (0 = Drowning, 1 = Swimming; `validate_coco()` kiểm tra khớp ánh xạ).
- Bbox hợp lệ: đạt (0 lỗi trên 1461 annotation trong COCO).
- Ảnh và annotation lỗi được báo cáo, không loại âm thầm: 0