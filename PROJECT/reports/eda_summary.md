# EDA Summary
- Task: N04 – EDA tổng quan ảnh / video / class / bbox
- Người phụ trách: Nghi

## 1. Mục đích và phạm vi
- Mục đích: tóm tắt đặc điểm dữ liệu sau khi chuẩn hóa COCO, làm rõ phân bố lớp, hình học bounding box, chất lượng dữ liệu và tình trạng mapping video, để hỗ trợ thiết kế preprocessing và chia split chống leakage.
- Phạm vi: `data/processed/annotations_coco.json`, `data/metadata/video_mapping.csv` và `data/raw_inventory.csv`
- Đầu ra: các CSV/PNG trong `reports/tables/eda/` và `reports/figures/eda/`, `reports/eda_summary.md`.
- Người nhận: cả nhóm; số liệu dùng cho chương dữ liệu của báo cáo và cho model owners khi thiết kế huấn luyện.
- Nguyên tắc: chỉ ghi nhận số liệu đã tính được; hạng mục chưa có số liệu được đánh dấu rõ là chưa thực hiện, không suy đoán; không dùng phân bố tập Test để tinh chỉnh mô hình; không dump lại toàn bộ mapping.

## 2. Nguồn số liệu đầu vào

| Nguồn | Vai trò trong EDA |
|---|---|
| `data/processed/annotations_coco.json` | Ảnh, annotation, category sau N03 |
| `data/metadata/video_mapping.csv` | `video_id`, trạng thái xác minh |
| `data/raw_inventory.csv` | Kiểm kê raw, đối chiếu số ảnh / nhãn |
| `reports/annotation_audit.md` | Kết quả validate bbox và class mapping  |

Theo N03, sau khi loại các ảnh không đủ điều kiện mapping/verified (`require_verified = True`), COCO còn **1355 ảnh** và **1461 annotation**. Inventory raw là **2000 ảnh**, tức **645 ảnh** không vào COCO. Số liệu EDA tính trên bộ COCO.

## 3. Audit nguồn và cấu trúc dữ liệu

### 3.1. Quy mô

| Chỉ tiêu | Kết quả |
|---|---|
| Ảnh trong inventory (raw) | 2000 |
| Ảnh trong COCO | 1355 |
| Annotation (bbox) trong COCO | 1461 |
| Số video nguồn (candidate, theo mapping) | ~90 |
| Số ảnh / video (min / median / mean / max) | 1 / 5 / ~15,1 / 142 |
| Kích thước ảnh phổ biến | 640 × 640 |

### 3.2. Tỷ lệ ảnh lỗi, thiếu nhãn, không có bbox

| Chỉ tiêu | Số ảnh | Tỷ lệ (%) |
|---|---|---|
| Ảnh không đọc được | 0 | 0,0 |
| Ảnh thiếu tệp nhãn | 0 | 0,0 |
| Ảnh không có bbox | 0 | 0,0 |

### 3.3. Số bbox trên mỗi ảnh

| Nhóm | Số ảnh (COCO) | Tỷ lệ (%) |
|---|---|---|
| 1 bbox | 1279 | 94,4 |
| 2 bbox | 61 | 4,5 |
| 3+ bbox | 15 | 1,1 |
| Tổng | 1355 | 100,0 |

**Nhận xét:** Phần lớn ảnh chỉ có một đối tượng. Ảnh nhiều bbox rất ít (15 ảnh), nên kết quả đánh giá trên cảnh đông đối tượng có độ tin cậy thấp.

### 3.4. Mapping video
- Bảng mapping `image_id → file_name → video_id → source_video → source_reference` nằm ở `data/metadata/video_mapping.csv`.
- Trạng thái xác minh: 1355 ảnh verified (vào COCO); 645 ảnh unresolved (không vào COCO).
- **Điều kiện dừng:** Ảnh không xác minh được `video_id` không được đưa vào bước chia dữ liệu. 645 ảnh unresolved vì vậy bị loại khỏi split cho tới khi xác minh, 1355 ảnh verified đủ điều kiện để chia ở N05.
- Số ảnh/video lệch mạnh (median 5, max 142): có video chỉ 1 frame và có video rất dài.

File: `01_overview_and_class.csv`, `03_issues_and_mapping_flags.csv`, `03b_images_per_video.csv`.

## 4. Phân bố lớp và annotation

| Lớp | `category_id` | Số bbox | Tỷ lệ (%) |
|---|---|---|---|
| Drowning | 0 | 715 | 48,9 |
| Swimming | 1 | 746 | 51,1 |

| Chỉ tiêu | Kết quả |
|---|---|
| Imbalance ratio (max / min) | ≈ 1,04 |
| Ảnh có đồng thời cả hai class | 29 |
| Ảnh không có đối tượng | 0 (0%) |

Biểu đồ: `01_bbox_count_by_class.png`, `02_image_count_by_class.png`, `03_boxes_per_image_histogram.png`. 
Bảng: `01b_class_counts.csv`.

**Nhận xét:** Tỷ lệ Drowning / Swimming gần 1:1 nên chưa cần cân bằng lớp mạnh. Chỉ 29/1355 ảnh có cả hai lớp, tức hầu hết ảnh đơn lớp.

## 5. Bounding box

### 5.1. Quy ước và ngưỡng
Tọa độ COCO `[x, y, w, h]` pixel; area fraction = `(w · h) / (W · H)`. 

| Nhóm | Điều kiện |
|---|---|
| small | area_fraction ≤ 0,01 |
| medium | 0,01 < area_fraction ≤ 0,10 |
| large | area_fraction > 0,10 |

### 5.2. Số liệu 

| Chỉ tiêu | Kết quả |
|---|---|
| Chiều rộng bbox nhỏ nhất | 24,5 px |
| Chiều cao bbox nhỏ nhất | 31 px |
| Diện tích bbox (min – max) | 1134 – 345600 px² |
| Diện tích trung vị | 29570 px² (≈ 7,2% diện tích ảnh) |
| Bbox chạm biên (không vượt biên) | 105 |

Biểu đồ: `04_bbox_area_fraction_histogram.png`, `05_bbox_size_by_class.png`, `06_bbox_center_by_class.png`, `07_bbox_contact_sheet.png`. 
Bảng: `02_bbox_geometry_summary.csv`, `02b_bbox_size_by_class.csv`.

**Nhận xét:** Trung vị ≈ 7,2% diện tích ảnh nên một nửa số bbox ở mức medium trở lên; vẫn có bbox nhỏ (cạnh ~25–30 px, diện tích nhỏ nhất ≈ 0,28% ảnh) dễ gây khó cho detector nhẹ như SSD300. Biểu đồ tâm bbox dùng để kiểm tra thiên lệch vị trí trước khi chọn augmentation hình học.

## 6. Chất lượng và leakage

| Hạng mục | Kết quả / trạng thái |
|---|---|
| Bbox tọa độ âm, vượt biên, w/h/area ≤ 0 | 0 |
| Bbox reject / clip khi convert | 0 / 0 |
| Annotation trùng, `image_id` / `file_name` trùng | 0  |
| Ảnh hỏng | 0 |
| Exact duplicate (SHA256) | 8 |

File: `03_issues_and_mapping_flags.csv`, `04_exact_duplicate_groups_coco.csv` .

**Nhận xét:** Chất lượng nhãn sau N03 đủ sạch để huấn luyện. Có 8 nhóm ảnh trùng nội dung (4 cặp cùng video, 4 cặp khác video), dù tỉ lệ leakage chiếm không quá nhiều so với toàn bộ dataset (khoảng 4%) nhưng để đảm bảo thì ta sẽ xử lí bằng cách 4 cặp khác video_id thì mỗi cặp giữ 1 ảnh. 

## 7. Sản phẩm đã lưu

### 7.1. Figures (`reports/figures/eda/`)

| STT | File | Nội dung |
|---|---|---|
| 1 | `01_bbox_count_by_class.png` | Số bbox theo class |
| 2 | `02_image_count_by_class.png` | Số ảnh theo class + both |
| 3 | `03_boxes_per_image_histogram.png` | Phân bố số bbox mỗi ảnh |
| 4 | `04_bbox_area_fraction_histogram.png` | Phân bố area fraction |
| 5 | `05_bbox_size_by_class.png` | Small / medium / large theo class |
| 6 | `06_bbox_center_by_class.png` | Tâm bbox theo class |
| 7 | `07_bbox_contact_sheet.png` | Ảnh mẫu + bbox |

### 7.2. Tables (`reports/tables/eda/`)

| STT | File | Nội dung |
|---|---|---|
| 1 | `01_overview_and_class.csv` | Metric tổng quan, imbalance, ảnh không object |
| 2 | `01b_class_counts.csv` | Số bbox / ảnh theo class |
| 3 | `02_bbox_geometry_summary.csv` | min / median / mean / max của geometry |
| 4 | `02b_bbox_size_by_class.csv` | Đếm small / medium / large theo class |
| 5 | `03_issues_and_mapping_flags.csv` | Cờ chất lượng + cờ mapping |
| 6 | `03b_images_per_video.csv` | Số ảnh theo từng video candidate |
| 7 | `04_exact_duplicate_groups_coco.csv` | Nhóm ảnh trùng theo SHA256 |



