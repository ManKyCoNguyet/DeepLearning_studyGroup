# Data Audit 
- Task: N01 – Data audit
- Người phụ trách: Nghi
- Ngày audit: 07/11/2026 – 09/11/2026

## 1. Mục đích và phạm vi
- Mục đích: kiểm kê dataset raw và phát hiện thiếu sót về metadata/annotation để nhóm quyết định cách xử lý dữ liệu.
- Phạm vi: toàn bộ `data/raw/**`.
- Người dùng báo cáo: cả nhóm.
- Nguyên tắc: báo cáo chỉ ghi nhận những nội dung quan sát được; các phần dữ liệu chưa rõ hoặc còn thiếu được nêu cụ thể và không được suy đoán.

## 2. Nguồn dữ liệu

### 2.1. Nguồn gốc
Bộ dữ liệu được sử dụng trong nghiên cứu này là bộ dữ liệu phát hiện đuối nước (*Drowning Detection*) do tác giả của công trình gốc công bố, gồm:
- Bài báo gốc: https://www.mdpi.com/1424-8220/25/17/5552
- Kho lưu trữ dữ liệu: https://github.com/Mibugi/Drowning-detection

### 2.2. Đặc điểm dữ liệu
Dữ liệu thuộc loại ảnh tĩnh, được gán nhãn theo định dạng YOLO11 (mỗi ảnh tương ứng một tệp nhãn `.txt` chứa lớp đối tượng và tọa độ bounding box đã chuẩn hóa).

### 2.3. Cấu trúc dữ liệu gốc
Bộ dữ liệu do tác giả công bố đã được phân chia sẵn thành ba tập con như sau:

```text
├──Drowning Detect.v6-2000.yolov11/
│   ├── Train/
│   │   ├── images/
│   │   └── labels/
│   ├── Test/
│   │   ├── images/
│   │   └── labels/
│   ├── Valid/
│   │   ├── images/
│   │   └── labels/
```

### 2.4. Điều chỉnh cách phân chia dữ liệu
Công trình gốc không nêu rõ cơ sở và tiêu chí của việc phân chia dữ liệu thành các tập Train, Valid và Test. Do đó, để bảo đảm tính minh bạch và khả năng tái lập của thực nghiệm, nhóm nghiên cứu gộp hai tập Train và Valid thành một tập thống nhất, sau đó phân chia lại bằng phương pháp kiểm định chéo 3-fold (*3-fold cross-validation*). Tập Test được giữ nguyên nhằm kiểm tra mô hình.

Cấu trúc dữ liệu sau khi gộp:

```text
data
├── raw/
│   ├── images/
│   ├── labels/
├── Test/
│   ├── images/
│   └── labels/
```

Số lượng mẫu sau khi gộp: Train + Valid = 1800, Test = 200
## 3. Tệp kiểm kê `raw_inventory.csv`

Tệp `data/raw_inventory.csv` lưu một bản ghi cho mỗi ảnh, tổng hợp kết quả của ba hàm kiểm tra (`inspect_dataset()`, `inspect_annotations()`, `inspect_video_metadata()`). Tệp gồm 14 cột, chia thành ba nhóm:

| Nhóm | Cột | Chức năng | Ví dụ |
|---|---|---|---|
| Thông tin ảnh | `image_id` | Mã định danh duy nhất của ảnh | `IMG_0001` |
| | `file_name` | Tên tệp ảnh; khóa ghép với tệp nhãn và metadata | `frame_001.jpg` |
| | `image_path` | Đường dẫn đến tệp ảnh | `data/raw/images/frame_001.jpg` |
| | `width` | Chiều rộng ảnh (pixel) | `1920` |
| | `height` | Chiều cao ảnh (pixel) | `1080` |
| | `file_size_bytes` | Dung lượng tệp ảnh (byte) | `245678` |
| | `image_readable` | Ảnh có đọc được hay không | `True` |
| Chú thích | `label_path` | Đường dẫn tệp nhãn YOLO tương ứng | `labels/frame_001.txt` |
| | `label_exists` | Ảnh có tệp nhãn hay không | `True` |
| | `num_boxes` | Số khung bao trong ảnh | `2` |
| | `class_distribution` | Số đối tượng theo từng lớp (`class_id:số lượng`) | `0:2` |
| Nguồn ảnh | `source_type` | Loại nguồn: video hoặc unknown | `video` `unknown`|
| | `source_group_id` | Mã nhóm nguồn đã được xác minh | `VID_001` |
| | `mapping_verified` | Ánh xạ nguồn đã được xác minh hay chưa | `True` |

## 4. Tổng quan dữ liệu

| Chỉ tiêu | Kết quả |
|---|---|
| Tổng số ảnh | 2000 (Train: 1800, Test: 200) |
| Ảnh không đọc được | 0 |
| Nhóm ảnh trùng nội dung (SHA256) | 14 nhóm |
| Kích thước ảnh phổ biến | 640x640 |


## 5. Chú thích (*annotation*)

**Cấu trúc.** Chú thích theo định dạng YOLO11; mỗi ảnh có một tệp `.txt` cùng tên (không kèm phần mở rộng), mỗi dòng gồm `class_id x_center y_center width height`. Việc ghép ảnh với nhãn dựa trên tên tệp, không dựa trên thứ tự tệp hay `image_id`.

| Chỉ tiêu | Kết quả |
|---|---|
| Số lớp / tên lớp | `0` `1` |
| Ảnh có tệp nhãn | 2000 |
| Ảnh thiếu tệp nhãn | 0 |
| Tệp nhãn rỗng | 0 |
| Tên nhãn trùng ở nhiều đường dẫn | 0 |
| Dòng annotation lỗi (sai định dạng, `class_id` hoặc tọa độ không hợp lệ) | 0 |
| Tổng số khung bao | 2393+257=2650 |

**Phân bố lớp cảu tập Train:**

| Lớp | Số khung bao |
|---|---|
| 0 | 867 |
| 1 | 1526 |

## 6. Ánh xạ nguồn video (metadata)

Tệp `data/metadata/video_mapping_template.csv` gồm các cột `image_id`, `file_name`, `video_id`, `source_video`, `source_reference`, `verification_status`. Hàm `inspect_video_metadata()` chỉ gán `source_type = "video"` và `source_group_id` khi ánh xạ có `video_id` và đã được xác minh, đồng thời không tự suy đoán `video_id`.

**Kết quả.** Không ảnh nào được ánh xạ tới video nguồn (0/... ảnh), do bộ dữ liệu gốc không cung cấp `video_id`; tệp mẫu hiện chỉ chứa hàng tiêu đề. Toàn bộ ảnh vì vậy được ghi nhận là chưa xác định nguồn.
