# Raw Dataset – Drowning Detection

## 1. Mục đích

Thư mục `data/raw/` quản lý thông tin và hướng dẫn truy cập dữ liệu gốc phục vụ đề tài **Deep Learning-Based Drowning Detection**.

Do giới hạn về dung lượng lưu trữ và số lượng tệp trên GitHub, nhóm không commit trực tiếp dữ liệu ảnh và nhãn dung lượng lớn vào repository của dự án. Thay vào đó, README này cung cấp thông tin về nguồn dữ liệu, tác giả, cấu trúc, cách tải xuống và cách tổ chức dữ liệu.

**Nguyên tắc:** Dữ liệu gốc là read-only, không chỉnh sửa, ghi đè hoặc xóa trong quá trình tiền xử lý.

## 2. Nguồn dữ liệu gốc

| Thông tin | Nội dung |
|---|---|
| Tên bộ dữ liệu | Drowning Detection |
| Tác giả / Chủ sở hữu nguồn | Mibugi |
| Nền tảng nguồn | GitHub |
| Repository gốc | [Mibugi/Drowning-detection](https://github.com/Mibugi/Drowning-detection/tree/main) |
| Thư mục dữ liệu | [Xem repository của tác giả](https://github.com/Mibugi/Drowning-detection/tree/main) |
| Giấy phép sử dụng | Kiểm tra giấy phép được công bố trong repository gốc trước khi sử dụng hoặc phân phối lại |
| Mục đích sử dụng | Nghiên cứu và thực nghiệm bài toán phát hiện đuối nước |

**Lưu ý về nguồn dữ liệu:**

- Repository GitHub của Mibugi là nguồn tham chiếu gốc mà nhóm sử dụng.
- Dữ liệu được tải xuống từ nguồn trên và sử dụng trong phạm vi đề tài.
- Nếu nhóm tải dữ liệu lên Kaggle, đó là bản sao phục vụ việc chia sẻ và tải xuống thuận tiện, không phải nguồn dữ liệu gốc.
- Nhóm cần tuân thủ điều kiện giấy phép và quyền sử dụng do tác giả quy định.

## 3. Mô tả dữ liệu

Bộ dữ liệu phục vụ bài toán phát hiện đối tượng liên quan đến đuối nước thông qua hình ảnh.

Thông tin chi tiết cần được xác minh và thống kê từ dữ liệu thực tế:

| Thuộc tính | Mô tả |
|---|---|
| Loại dữ liệu | Hình ảnh |
| Định dạng ảnh | Theo dữ liệu nguồn |
| Định dạng nhãn gốc | YOLO (`.txt`) |
| Nội dung nhãn | Class ID và Bounding Box |
| Số lượng ảnh | Cập nhật sau khi thống kê |
| Số lượng lớp | Theo cấu hình dữ liệu gốc |
| Độ phân giải ảnh | Cập nhật sau khi thống kê |

### 3.1. Định dạng nhãn gốc YOLO

Mỗi tệp `.txt` chứa các dòng annotation, mỗi dòng tương ứng với một bounding box:

```text
<class_id> <x_center> <y_center> <width> <height>
```

Trong đó:

- `class_id`: Mã lớp đối tượng.
- `x_center`, `y_center`: Tọa độ tâm bounding box đã chuẩn hóa về khoảng `[0, 1]`.
- `width`, `height`: Chiều rộng và chiều cao bounding box đã chuẩn hóa về khoảng `[0, 1]`.

**Lưu ý:** Ý nghĩa của từng `class_id` phải được xác định theo cấu hình hoặc tài liệu của bộ dữ liệu gốc. Không tự suy đoán hoặc thay đổi ánh xạ lớp.

## 4. Cấu trúc thư mục

Sau khi tải dữ liệu gốc, tổ chức theo cấu trúc:

```text
data/
└── raw/
    ├── README.md
    ├── images/
    │   └── ...
    └── labels/
        └── ...
```

| Thành phần | Mô tả |
|---|---|
| `README.md` | Tài liệu nguồn dữ liệu và hướng dẫn tải xuống. |
| `images/` | Hình ảnh gốc từ bộ dữ liệu. |
| `labels/` | Nhãn YOLO gốc tương ứng với hình ảnh. |

Tên tệp ảnh và nhãn cần được giữ nguyên theo dữ liệu nguồn để đảm bảo khả năng đối chiếu.

## 5. Hướng dẫn tải dữ liệu

### Bước 1. Truy cập repository gốc

Truy cập repository của tác giả:

[https://github.com/Mibugi/Drowning-detection/tree/main](https://github.com/Mibugi/Drowning-detection/tree/main)

Tìm và tải xuống các thành phần dữ liệu cần thiết theo cấu trúc mà tác giả cung cấp.

### Bước 2. Tải dữ liệu

Tải hoặc clone repository theo hướng dẫn của GitHub. Nếu dữ liệu được lưu trong các tệp nén hoặc liên kết bên ngoài, thực hiện tải xuống từ nguồn tương ứng.

### Bước 3. Tổ chức dữ liệu

Sau khi tải và giải nén, đưa dữ liệu vào đúng vị trí:

```text
data/raw/images/
data/raw/labels/
```

Cần giữ nguyên tên tệp và cấu trúc nhãn gốc khi có thể.

### Bước 4. Kiểm tra dữ liệu

Trước khi sử dụng, cần kiểm tra:

- Ảnh có thể đọc được và không bị lỗi.
- Tệp nhãn tương ứng với ảnh.
- Định dạng nhãn đúng cấu trúc YOLO.
- Class ID phù hợp với danh sách lớp trong cấu hình dữ liệu.
- Không có tệp bị thiếu hoặc trùng lặp bất thường.

## 6. Dữ liệu sau tiền xử lý và chia tập

Dữ liệu sau tiền xử lý không được lưu trong `data/raw/`. Các dữ liệu này được quản lý ở những thư mục riêng.

| Loại dữ liệu | Vị trí trong dự án | Mô tả |
|---|---|---|
| Raw dataset | `data/raw/` | Ảnh và nhãn gốc, giữ nguyên định dạng ban đầu. |
| Processed dataset | `data/processed/` | Dữ liệu đã kiểm tra, xử lý và chuyển đổi annotation. |
| COCO annotations | `data/processed/annotations/` | Annotation COCO cho các tập dữ liệu. |
| Dataset splits | `data/splits/` | Thông tin phân chia dữ liệu và manifest. |

### 6.1. Định dạng dữ liệu chuẩn của dự án

Nhóm thống nhất sử dụng **COCO JSON làm định dạng annotation chuẩn** để quản lý dữ liệu và phục vụ quá trình huấn luyện, đánh giá các mô hình.

Các nhãn YOLO ban đầu được giữ nguyên trong `data/raw/`. Quá trình chuyển đổi YOLO sang COCO được thực hiện trong pipeline tiền xử lý, không ghi đè dữ liệu gốc.

### 6.2. Các tập dữ liệu

Sau khi chia dữ liệu, các annotation được tổ chức theo từng tập:

```text
data/
├── raw/
│   ├── README.md
│   ├── images/
│   └── labels/
│
├── processed/
│   ├── images/
│   └── annotations/
│       ├── instances_train.json
│       ├── instances_val.json
│       └── instances_test.json
│
└── splits/
    └── video_group_manifest.csv
```

Trong đó:

- `instances_train.json`: Annotation của tập huấn luyện.
- `instances_val.json`: Annotation của tập validation.
- `instances_test.json`: Annotation của tập kiểm tra cuối cùng.
- `video_group_manifest.csv`: Thông tin ánh xạ và phân chia ảnh theo video nguồn.

**Nguyên tắc chia dữ liệu:** Nếu ảnh được trích xuất từ video, cần chia theo nhóm video nguồn thay vì chia ngẫu nhiên từng ảnh. Điều này giúp hạn chế hiện tượng rò rỉ dữ liệu giữa train, validation và test.

## 7. Nơi lưu trữ dữ liệu

Do giới hạn dung lượng GitHub, các bộ dữ liệu có dung lượng lớn có thể được lưu trữ trên Kaggle.

| Bộ dữ liệu | Nền tảng | Liên kết | Nội dung |
|---|---|---|---|
| Dữ liệu gốc | GitHub tác giả | [Mibugi/Drowning-detection](https://github.com/Mibugi/Drowning-detection/tree/main) | Nguồn dữ liệu ban đầu |
| Bản sao dữ liệu gốc | Kaggle | Chưa cập nhật | Bản sao phục vụ tải xuống |
| Dữ liệu đã xử lý | Kaggle | Chưa cập nhật | Dữ liệu sau kiểm tra và chuyển đổi COCO |
| Dữ liệu chia tập | Kaggle | Chưa cập nhật | Train, validation và test |

Khi cập nhật liên kết Kaggle, cần ghi rõ phiên bản dữ liệu, ngày tạo, nội dung và phương pháp xử lý tương ứng.

## 8. Quy định quản lý dữ liệu

1. Không commit dữ liệu ảnh/video dung lượng lớn lên GitHub.
2. Không chỉnh sửa hoặc ghi đè dữ liệu gốc trong `data/raw/`.
3. Không tự ý đổi tên tệp nếu làm mất khả năng đối chiếu ảnh và nhãn.
4. Không phân phối lại dữ liệu khi chưa xác minh giấy phép và quyền sử dụng.
5. Mọi dữ liệu sau tiền xử lý phải có nguồn gốc và quy trình tạo ra rõ ràng.
6. Các thành viên cần sử dụng cùng một phiên bản dữ liệu trong các thực nghiệm.
7. Khi thay đổi cách chia tập hoặc tiền xử lý, cần tạo phiên bản dữ liệu mới và cập nhật tài liệu.
8. Tập test phải được giữ độc lập, không sử dụng để điều chỉnh mô hình hoặc lựa chọn siêu tham số.

## 9. Ghi chú

- README này là tài liệu hướng dẫn quản lý và truy cập dữ liệu của dự án, không thay thế tài liệu chính thức của tác giả.
- Thông tin về số lượng ảnh, số lượng lớp, giấy phép và các đặc điểm dữ liệu cần được xác minh trước khi công bố.
- Các liên kết Kaggle sẽ được bổ sung sau khi nhóm hoàn tất việc tải lên và kiểm tra dữ liệu.
