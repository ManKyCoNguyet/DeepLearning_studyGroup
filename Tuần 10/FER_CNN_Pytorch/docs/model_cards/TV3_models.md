# Model Cards – TV3

**Thành viên phụ trách:** TV3  
**Dự án:** Facial Expression Recognition using CNN  
**Dataset:** FER2013  
**Input format:** Grayscale image, 48 × 48 pixels  
**Number of classes:** 7

---

## 1. C02 – Medium01CNN

### 1.1. Model Overview

Medium01CNN dựa trên kiến trúc Medium_01 trong demo_report. Mô hình giữ nguyên số block (3) và số channels (64 → 128 → 256) như MediumCNN, nhưng tăng số convolution trong mỗi block (3 – 4 – 4 thay vì 2 – 3 – 3).

Mục tiêu là kiểm tra việc tăng độ sâu bên trong block (nhiều conv hơn ở cùng độ phân giải) có giúp mô hình học đặc trưng tốt hơn hay không. Mô hình được dùng trong thí nghiệm EXP03.

### 1.2. Architecture

| Thành phần | Cấu hình |
|---|---|
| Input | 1 × 48 × 48 |
| Block 1 | 3 Conv2D 3×3, 64 channels |
| Block 2 | 4 Conv2D 3×3, 128 channels |
| Block 3 | 4 Conv2D 3×3, 256 channels |
| Tổng số Conv2D | 11 |
| Padding | 1 (giữ nguyên kích thước sau mỗi conv) |
| Pooling | MaxPool2D (2 × 2) sau mỗi block |
| Normalization | Batch Normalization sau mỗi conv |
| Activation | ReLU |
| Dropout trong block | Dropout2D (0.2) |
| Flatten | 256 × 6 × 6 = 9,216 |
| Fully Connected 1 | 9,216 → 1,024 |
| Activation | ReLU |
| Dropout classifier | 0.5 |
| Output Layer | 1,024 → 7 |

### 1.3. Feature Map Dimensions

| Stage | Output Shape |
|---|---|
| Input | (B, 1, 48, 48) |
| Block 1 | (B, 64, 24, 24) |
| Block 2 | (B, 128, 12, 12) |
| Block 3 | (B, 256, 6, 6) |
| Flatten | (B, 9,216) |
| FC 1 | (B, 1,024) |
| Output | (B, 7) |

### 1.4. Model Parameters

| Phần | Số tham số |
|---|---|
| Block 1 | 74,688 |
| Block 2 | 517,120 |
| Block 3 | 2,066,432 |
| Classifier | 9,445,383 |
| **Tổng** | **12,103,623** |

- Phần lớn tham số (khoảng 78%) nằm ở lớp Fully Connected 9,216 → 1,024.
- So với MediumCNN (11,328,583): nhiều hơn 3 conv và 775,040 tham số; classifier giống nhau.
- Output: 7 raw logits, không dùng Softmax trong `forward()`; dùng trực tiếp với CrossEntropyLoss.

Số liệu được lấy bằng `count_parameters()` và `architecture_summary()` trong `src/models/common.py`.

### 1.5. Advantages and Limitations

**Advantages**
- Nhiều conv liên tiếp ở cùng độ phân giải giúp tăng vùng nhìn (receptive field) mà không giảm kích thước ảnh.
- Số tham số chỉ tăng nhẹ so với MediumCNN, vì phần lớn tham số nằm ở classifier.
- Dùng chung `conv_block()` nên dễ so sánh công bằng với MediumCNN (chỉ khác số conv).

**Limitations**
- Mạng sâu hơn nên thời gian huấn luyện mỗi epoch lâu hơn MediumCNN.
- Ảnh FER2013 nhỏ (48 × 48) và có nhiễu, mạng sâu hơn có thể dễ overfit.
- Hiệu năng thực tế cần xác định qua kết quả EXP03, chưa khẳng định tốt hơn MediumCNN.

### 1.6. Source Files

- Implementation: `src/models/cnn_medium01.py`
- Shared components: `src/models/common.py`
- Model factory: `src/models/__init__.py` (tên `"medium01"`)
- Unit tests: `tests/test_tv3_factory.py`, `tests/test_contracts.py`

```python
from src.models import build_model

model = build_model("medium01", num_classes=7)
```

---

## 2. C03 – LargeCNN

### 2.1. Model Overview

LargeCNN là mô hình lớn nhất trong 4 kiến trúc, gồm bốn convolution block với channels 64 → 128 → 256 → 512, mỗi block có 4 Conv2D. So với Medium01CNN, mô hình có thêm block thứ 4 (512 channels) và classifier rộng hơn (2,048 neuron).

Mục tiêu là khảo sát khi mạng sâu hơn và nhiều tham số hơn thì có còn hiệu quả trên ảnh nhỏ 48 × 48 hay không, hay bắt đầu bị overfit và tốn tài nguyên. Mô hình được dùng trong thí nghiệm EXP04.

### 2.2. Architecture

| Thành phần | Cấu hình |
|---|---|
| Input | 1 × 48 × 48 |
| Block 1 | 4 Conv2D 3×3, 64 channels |
| Block 2 | 4 Conv2D 3×3, 128 channels |
| Block 3 | 4 Conv2D 3×3, 256 channels |
| Block 4 | 4 Conv2D 3×3, 512 channels |
| Tổng số Conv2D | 16 |
| Padding | 1 (giữ nguyên kích thước sau mỗi conv) |
| Pooling | MaxPool2D (2 × 2) sau mỗi block |
| Normalization | Batch Normalization sau mỗi conv |
| Activation | ReLU |
| Dropout trong block | Dropout2D (0.2) |
| Flatten | 512 × 3 × 3 = 4,608 |
| Fully Connected 1 | 4,608 → 2,048 |
| Activation | ReLU |
| Dropout classifier | 0.5 |
| Output Layer | 2,048 → 7 |

### 2.3. Feature Map Dimensions

| Stage | Output Shape |
|---|---|
| Input | (B, 1, 48, 48) |
| Block 1 | (B, 64, 24, 24) |
| Block 2 | (B, 128, 12, 12) |
| Block 3 | (B, 256, 6, 6) |
| Block 4 | (B, 512, 3, 3) |
| Flatten | (B, 4,608) |
| FC 1 | (B, 2,048) |
| Output | (B, 7) |

Sau block 4 feature map chỉ còn 3 × 3, đây là mức nhỏ nhất có thể với 4 lần MaxPool trên ảnh 48 × 48. Nếu thêm block thứ 5 thì kích thước giảm xuống 1 × 1.

### 2.4. Model Parameters

| Phần | Số tham số |
|---|---|
| Block 1 | 111,680 |
| Block 2 | 517,120 |
| Block 3 | 2,066,432 |
| Block 4 | 8,261,632 |
| Classifier | 9,453,575 |
| **Tổng** | **20,410,439** |

- Gần gấp đôi MediumCNN (11,328,583) và hơn Medium01CNN 8,306,816 tham số.
- Block 4 (512 channels) chiếm khoảng 40% tổng số tham số; classifier khoảng 46%.
- Output: 7 raw logits, không dùng Softmax trong `forward()`; dùng trực tiếp với CrossEntropyLoss.

Số liệu được lấy bằng `count_parameters()` và `architecture_summary()` trong `src/models/common.py`.

### 2.5. Smoke Test bộ nhớ (kiểm tra OOM)

Chạy thử 13 bước train (forward + backward + Adam) với dữ liệu ngẫu nhiên, batch size 128 như config baseline, float32, trên GPU NVIDIA GeForce GTX 1650 Max-Q (4 GB), PyTorch 2.14.0. Bỏ qua 3 bước đầu khi đo thời gian.

| Model | Peak GPU memory | Thời gian / step |
|---|---|---|
| small | 816 MB | 92 ms |
| medium | 969 MB | 158 ms |
| medium01 | 1,232 MB | 223 ms |
| large | 1,582 MB | 338 ms |

- **Kết quả: LargeCNN không bị OOM** với batch 128 trên GPU 4 GB.
- Đây chỉ là smoke test trên máy TV3 để kiểm tra chạy được, không phải số liệu runtime chính thức. Runtime chính thức do TV4 đo trong các run W&B.
- Phương án nếu bị OOM trên máy khác: (1) giảm batch size xuống 64 và ghi rõ trong log vì sẽ khác protocol EXP01; (2) dùng mixed precision (`torch.autocast`); (3) chạy trên Colab/Kaggle GPU lớn hơn để giữ nguyên batch 128.

### 2.6. Advantages and Limitations

**Advantages**
- Sâu nhất và nhiều channels nhất, có khả năng học đặc trưng phức tạp hơn các model khác.
- Block 512 channels cho nhiều bộ lọc ở mức trừu tượng cao.
- Dùng chung `conv_block()` nên so sánh được với các model còn lại.

**Limitations**
- Nhiều tham số (20.4M) trong khi tập Training chỉ có khoảng 28.7k ảnh nên dễ overfit.
- Ảnh 48 × 48 nhỏ, block 4 chỉ còn làm việc trên feature map 3 × 3.
- Chậm nhất: khoảng 3.7 lần SmallCNN mỗi step trong smoke test.
- Hiệu năng thực tế cần xác định qua kết quả EXP04, chưa khẳng định mạng lớn hơn sẽ tốt hơn.

### 2.7. Source Files

- Implementation: `src/models/cnn_large.py`
- Shared components: `src/models/common.py`
- Model factory: `src/models/__init__.py` (tên `"large"`)
- Unit tests: `tests/test_tv3_factory.py`, `tests/test_contracts.py`

```python
from src.models import build_model

model = build_model("large", num_classes=7)
```

---

## 3. So sánh nhanh 4 kiến trúc

| Model | Block | Số Conv2D | Channels | Feature map cuối | FC ẩn | Tham số | Owner |
|---|---|---|---|---|---|---|---|
| SmallCNN | 2 | 4 | 64-128 | 128 × 12 × 12 | 512 | 9,700,679 | TV2 |
| MediumCNN | 3 | 8 | 64-128-256 | 256 × 6 × 6 | 1,024 | 11,328,583 | TV2 |
| Medium01CNN | 3 | 11 | 64-128-256 | 256 × 6 × 6 | 1,024 | 12,103,623 | TV3 |
| LargeCNN | 4 | 16 | 64-128-256-512 | 512 × 3 × 3 | 2,048 | 20,410,439 | TV3 |

Bảng chỉ so sánh cấu trúc. Hiệu năng sẽ được so sánh trong phần phân tích thực nghiệm (C05) dựa trên kết quả EXP01–EXP04 do TV4 cung cấp.
