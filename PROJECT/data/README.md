## Dataset

Vì data vượt mức giới hạn của github, để dễ dàng nhóm sử dụng Kaggle nhằm lưu trữ dữ liệu.

**Link tải:** https://www.kaggle.com/datasets/monika125/deep-learning-based-drowning-detection

### 1. Hướng dẫn tải

Cài đặt Kaggle API:

```bash
pip install kaggle
```

Tải và giải nén dataset vào thư mục `data/`:

```bash
kaggle datasets download -d monika125/deep-learning-based-drowning-detection --unzip -p data
```

### 2. Cấu trúc thư mục data

```text
data/
├── metadata/
│   ├── README.md
│   ├── video_mapping.csv
│   └── video_mapping_template.csv
│
├── processed/
│   ├── README.md
│   └── annotations_coco.json
│
├── raw/
│   ├── images/
│   ├── labels/
│   └── README.md
│
├── splits/
│   ├── folds/
│   │   ├── fold_1/
│   │   ├── fold_2/
│   │   └── fold_3/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   ├── README.md
│   ├── split_config.yaml
│   └── video_group_manifest.csv
│
├── README.md
├── raw_inventory.csv
└── raw_inventory_original.csv
```

### 3. Mô tả các thư mục và tập tin

#### 3.1. `metadata/` – Metadata và thông tin nguồn dữ liệu

Lưu trữ các thông tin metadata phục vụ việc quản lý và truy xuất nguồn gốc dữ liệu.

- `video_mapping.csv`: Lưu thông tin mapping giữa từng ảnh/frame với video nguồn tương ứng.
- `video_mapping_template.csv`: File mẫu quy định cấu trúc và các trường thông tin cần thiết cho việc xây dựng video mapping.

#### 3.2. `processed/` – Dữ liệu đã qua xử lý

Chứa các dữ liệu được chuyển đổi hoặc xử lý từ dữ liệu ban đầu để phục vụ những bước tiếp theo của dự án.
- `annotations_coco.json`: File annotation theo định dạng COCO, lưu thông tin hình ảnh, danh mục lớp và các đối tượng được gán nhãn.

#### 3.3. `raw/` – Dữ liệu gốc

Lưu trữ dữ liệu ban đầu trước khi thực hiện các bước xử lý và phân chia dữ liệu.
- `images/`: Chứa các hình ảnh/frame được trích xuất từ video, sử dụng làm đầu vào cho mô hình.
- `labels/`: Chứa các file nhãn tương ứng với hình ảnh, sử dụng định dạng YOLO.

#### 3.4. `splits/` – Dữ liệu đã phân chia

Chứa dữ liệu được tổ chức thành các tập phục vụ quá trình huấn luyện và đánh giá mô hình.

- `folds/`: Chứa các tập dữ liệu được phân chia theo từng fold.
  - `fold_1/`: Dữ liệu thuộc fold thứ nhất.
  - `fold_2/`: Dữ liệu thuộc fold thứ hai.
  - `fold_3/`: Dữ liệu thuộc fold thứ ba.

  Các fold hỗ trợ tổ chức dữ liệu cho quá trình đánh giá chéo (Cross-Validation).
  
- `test/`: Chứa tập dữ liệu kiểm thử, được sử dụng để đánh giá hiệu quả mô hình.
- `split_config.yaml`: Lưu cấu hình và các thông số liên quan đến quá trình phân chia dữ liệu.
- `video_group_manifest.csv`: Lưu thông tin nhóm video, hỗ trợ quản lý dữ liệu theo nguồn video và kiểm soát việc phân chia dữ liệu nhằm hạn chế hiện tượng data leakage.

#### 3.5. Các file kiểm kê dữ liệu tại thư mục gốc

- `raw_inventory.csv`: File kiểm kê dữ liệu sau khi loại bỏ ảnh trùng SHA256, ảnh unresolved
- `raw_inventory_original.csv`: Bản kiểm kê ban đầu, được giữ lại để đối chiếu với dữ liệu sau các bước kiểm tra và xử lý.

### 4. Lưu ý khi sử dụng dataset

- Giữ nguyên cấu trúc thư mục và tên file để đảm bảo các đường dẫn trong source code hoạt động chính xác.
- Không tự ý thay đổi nhãn, xóa ảnh hoặc di chuyển dữ liệu giữa các tập.
- Không tự ý gộp hoặc chia lại các tập train, validation và test khi chưa có sự thống nhất của nhóm.
- Sử dụng metadata và thông tin nhóm video khi thực hiện kiểm tra dữ liệu, phân chia tập dữ liệu và đánh giá nguy cơ data leakage.
- Khi có thay đổi về dữ liệu, cần cập nhật tài liệu và thông báo phiên bản dataset được sử dụng để đảm bảo tính nhất quán giữa các thành viên.
