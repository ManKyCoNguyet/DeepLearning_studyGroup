# Giao thức thực nghiệm RQ2 — Nghiên cứu Ablation trên SSD300 (P05)

## 1. Quyết định lựa chọn kiến trúc từ RQ1 (Development Only)
- **Mô hình được chọn:** `SSD300` (backbone VGG-16, độ phân giải đầu vào $300 \times 300$).
- **Nguyên tắc chống rò rỉ dữ liệu:** Quá trình so sánh và chốt kiến trúc được thực hiện **100% trên phân vùng Development (3-fold Group-aware Cross-Validation)**. Toàn bộ chỉ số và nhãn của tập Test bị khóa tuyệt đối, không sử dụng để xếp hạng hay điều chỉnh cấu hình.
- **Căn cứ định lượng trên tập Development Validation:**
  - **Độ chính xác định vị:** Đạt `mAP@50:95 = 0.2994 ± 0.0232` và `mAP@50 = 0.5888 ± 0.0580` (cao nhất trong các kiến trúc đối chiếu và ổn định nhất qua 3 fold).
  - **Cân bằng phát hiện (F1-Score):** Đạt `F1 = 0.5799 ± 0.0292` (`Precision = 0.5202 ± 0.0389`, `Recall = 0.6591 ± 0.0561`), dung hòa tốt giữa khả năng giảm bỏ sót nạn nhân và hạn chế báo động giả.
  - **Hiệu năng thời gian thực & Chi phí huấn luyện:** Gọn nhẹ nhất (`23.88M` tham số), tốc độ suy luận đạt `49.38 ± 0.32 FPS` (`20.25 ms/ảnh` trên GPU Tesla T4, nhanh gấp `3.64x` so với YOLOv3 và `4.15x` so với Faster R-CNN), thời gian huấn luyện trung bình `~11.8 phút/fold` cho phép chạy đầy đủ ma trận 3 biến thể $\times$ 3 folds trong ngân sách GPU.

## 2. Giả thuyết nghiên cứu RQ2 (OBJ-02)
1. **H1 — Đóng góp của Pretrained Weights (`Full` vs. `Scratch`):** Khởi tạo trọng số tiền huấn luyện từ COCO (`SSD300_VGG16_Weights.COCO_V1`) giúp mô hình hội tụ nhanh hơn và đạt `mAP@50:95` cao hơn rõ rệt so với huấn luyện từ đầu với trọng số ngẫu nhiên (`pretrained=null`) trên tập dữ liệu hồ bơi quy mô vừa.
2. **H2 — Đóng góp của Data Augmentation (`Full` vs. `No Augmentation`):** Các phép tăng cường dữ liệu hình học và quang học giúp cải thiện khả năng tổng quát hóa, giảm hiện tượng quá khớp (*overfitting*) và nâng cao `Recall` trước biến thiên ánh sáng/góc quay mặt nước.

## 3. Ma trận 3 biến thể Ablation (Kiểm soát biến độc lập)
Mỗi biến thể chỉ thay đổi **duy nhất 1 yếu tố** kiểm chứng so với cấu hình chuẩn `Full`:

| Biến thể | File cấu hình khóa | Pretrained Weights | Data Augmentation | Mục tiêu kiểm chứng |
| :--- | :--- | :---: | :---: | :--- |
| **Full** | `configs/ablation/ssd300_full.yaml` | `coco` | Bật (`true`) | Mốc đối chứng đầy đủ từ cấu hình tốt nhất RQ1 |
| **No Augmentation** | `configs/ablation/ssd300_no_augmentation.yaml` | `coco` | Tắt (`false`) | Cô lập tác động của tăng cường dữ liệu |
| **Scratch** | `configs/ablation/ssd300_scratch.yaml` | `null` | Bật (`true`) | Cô lập tác động của học chuyển giao (*Transfer Learning*) |

## 4. Các thiết lập đóng băng cố định (Frozen Protocol)
Toàn bộ các tham số còn lại được cố định đồng nhất từ `configs/selected/ssd300_best.yaml` across cả 3 biến thể và 3 folds:
- **Seed & Phân chia dữ liệu:** `seed = 42`, tập Development 3-fold Group-aware (`folds = [1, 2, 3]`, manifest `data/splits/video_group_manifest.csv`).
- **Tối ưu hóa & Lịch trình học:** `optimizer = SGD`, `learning_rate = 0.000684792009557478`, `weight_decay = 0.001`, `batch_size = 8`, `epochs = 15`, `early_stopping` theo dõi `val_map50_95` (`mode = max`, `patience = 4`).
- **Hậu xử lý & Đánh giá:** `score_thresh = 0.001`, `nms_thresh = 0.45`, `detections_per_img = 100`, đánh giá thuần túy trên phân vùng `val` từng fold và tổng hợp `Mean ± Std`.

## 5. Quy ước đầu ra cho bước thực thi P06
- **Thư mục lưu kết quả từng biến thể:**
  - `experiments/ablation/full/`
  - `experiments/ablation/no_augmentation/`
  - `experiments/ablation/scratch/`
- **Bảng tổng hợp bàn giao:** `reports/tables/rq2_ablation.csv`
