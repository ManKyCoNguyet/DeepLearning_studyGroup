# Model Cards – TV2

**Thành viên phụ trách:** TV2  
**Dự án:** Facial Expression Recognition using CNN  
**Dataset:** FER2013  
**Input format:** Grayscale image, 48 × 48 pixels  
**Number of classes:** 7

---

## 1. M01 – SmallCNN

### 1.1. Model Overview

SmallCNN là kiến trúc CNN cơ sở gồm hai convolution block. Mô hình được thiết kế tương đối gọn nhẹ, phù hợp làm baseline để đánh giá khả năng nhận diện biểu cảm khuôn mặt và so sánh với các kiến trúc phức tạp hơn.

### 1.2. Architecture

| Thành phần | Cấu hình |
|---|---|
| Input | 1 × 48 × 48 |
| Block 1 | 2 Conv2D, 64 channels |
| Block 2 | 2 Conv2D, 128 channels |
| Pooling | MaxPool2D (2 × 2) sau mỗi block |
| Normalization | Batch Normalization |
| Activation | ReLU |
| Dropout trong block | Dropout2D (0.2) |
| Flatten | 128 × 12 × 12 = 18,432 |
| Fully Connected 1 | 18,432 → 512 |
| Activation | ReLU |
| Dropout classifier | 0.5 |
| Output Layer | 512 → 7 |

### 1.3. Feature Map Dimensions

| Stage | Output Shape |
|---|---|
| Input | (B, 1, 48, 48) |
| Block 1 | (B, 64, 24, 24) |
| Block 2 | (B, 128, 12, 12) |
| Flatten | (B, 18,432) |
| FC 1 | (B, 512) |
| Output | (B, 7) |

### 1.4. Model Parameters

- Trainable parameters: **9,700,679**
- Output: 7 raw logits tương ứng với 7 lớp biểu cảm.
- Không áp dụng Softmax bên trong mô hình; sử dụng trực tiếp logits với CrossEntropyLoss.

### 1.5. Advantages and Limitations

**Advantages**
- Kiến trúc đơn giản, dễ triển khai và kiểm thử.
- Số convolution block ít hơn MediumCNN.
- Phù hợp làm mô hình baseline để so sánh.

**Limitations**
- Độ sâu mạng còn hạn chế.
- Khả năng học các đặc trưng phức tạp có thể thấp hơn các kiến trúc sâu hơn.
- Hiệu năng thực tế cần được xác định thông qua quá trình huấn luyện và đánh giá.

### 1.6. Source Files

- Implementation: `src/models/cnn_small.py`
- Shared components: `src/models/common.py`
- Model factory: `src/models/__init__.py`
- Unit tests: `tests/test_models.py`

---

## 2. M02 – MediumCNN

### 2.1. Model Overview

MediumCNN là kiến trúc CNN gồm ba convolution block với số lượng channels tăng dần. So với SmallCNN, mô hình có thêm một block tích chập và sử dụng classifier có kích thước lớn hơn.

Mục tiêu là tăng khả năng trích xuất đặc trưng từ ảnh khuôn mặt thông qua kiến trúc sâu hơn.

### 2.2. Architecture

| Thành phần | Cấu hình |
|---|---|
| Input | 1 × 48 × 48 |
| Block 1 | 2 Conv2D, 64 channels |
| Block 2 | 3 Conv2D, 128 channels |
| Block 3 | 3 Conv2D, 256 channels |
| Pooling | MaxPool2D (2 × 2) sau mỗi block |
| Normalization | Batch Normalization |
| Activation | ReLU |
| Dropout trong block | Dropout2D (0.2) |
| Flatten | 256 × 6 × 6 = 9,216 |
| Fully Connected 1 | 9,216 → 1,024 |
| Activation | ReLU |
| Dropout classifier | 0.5 |
| Output Layer | 1,024 → 7 |

### 2.3. Feature Map Dimensions

| Stage | Output Shape |
|---|---|
| Input | (B, 1, 48, 48) |
| Block 1 | (B, 64, 24, 24) |
| Block 2 | (B, 128, 12, 12) |
| Block 3 | (B, 256, 6, 6) |
| Flatten | (B, 9,216) |
| FC 1 | (B, 1,024) |
| Output | (B, 7) |

### 2.4. Model Parameters

- Trainable parameters: **11,328,583**
- Output: 7 raw logits tương ứng với 7 lớp biểu cảm.
- Không áp dụng Softmax bên trong mô hình; sử dụng trực tiếp logits với CrossEntropyLoss.

### 2.5. Advantages and Limitations

**Advantages**
- Có ba convolution block, tăng chiều sâu so với SmallCNN.
- Số lượng channels tăng dần giúp trích xuất đặc trưng ở nhiều mức độ.
- Có thể sử dụng để so sánh ảnh hưởng của kiến trúc sâu hơn trong thực nghiệm.

**Limitations**
- Số lượng tham số lớn hơn SmallCNN.
- Chi phí tính toán và bộ nhớ có thể cao hơn.
- Hiệu quả thực tế cần được xác minh bằng kết quả huấn luyện và đánh giá trên tập dữ liệu.

### 2.6. Source Files

- Implementation: `src/models/cnn_medium.py`
- Shared components: `src/models/common.py`
- Model factory: `src/models/__init__.py`
- Unit tests: `tests/test_models.py`

---

## 3. Shared Components and Integration

Hai mô hình sử dụng hàm `conv_block()` được định nghĩa trong `src/models/common.py`.

Mỗi convolution block gồm:
- Conv2D
- Batch Normalization
- ReLU
- MaxPool2D
- Dropout2D

Các mô hình được đăng ký thông qua Model Factory tại `src/models/__init__.py` và có thể được khởi tạo bằng:

```python
from src.models import build_model

small_model = build_model("small", num_classes=7)
medium_model = build_model("medium", num_classes=7)
```

## 4. Testing Summary

Các kiểm thử tập trung vào:

1. Kiểm tra kích thước đầu ra.
2. Kiểm tra nhiều batch size.
3. Kiểm tra forward trên CPU.
4. Kiểm tra CrossEntropyLoss và backward propagation.

**M02 – MediumCNN:** Đã xác nhận 4/4 kiểm thử riêng thành công.

Kết quả kiểm thử toàn bộ và contract test được ghi nhận sau khi chạy hoàn tất trên môi trường tích hợp.

## 5. Notes

- Các mô hình nhận đầu vào grayscale có shape `(B, 1, 48, 48)`.
- Số lớp mặc định là 7.
- Đầu ra là logits, không phải xác suất.
- Model Card mô tả cấu trúc kiến trúc, không khẳng định mô hình nào có accuracy tốt hơn khi chưa có kết quả thực nghiệm.
- Việc huấn luyện, cấu hình thiết bị và ghi nhận kết quả thực nghiệm thuộc pipeline huấn luyện do thành viên phụ trách training đảm nhận.