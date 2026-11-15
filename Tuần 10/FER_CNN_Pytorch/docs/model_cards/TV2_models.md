# Model Card – SmallCNN

## 1. Thông tin chung

| Thuộc tính | Giá trị |
|---|---|
| Model name | SmallCNN |
| Model ID | M01 |
| Người phụ trách | TV2 |
| Framework | PyTorch |
| Input shape | `[B, 1, 48, 48]` |
| Output shape | `[B, 7]` |
| Number of classes | 7 |
| Output type | Raw logits |
| Loss compatibility | CrossEntropyLoss |

## 2. Mục tiêu thiết kế

SmallCNN được xây dựng làm mô hình CNN baseline cho bài toán nhận diện cảm xúc khuôn mặt FER2013.

Mô hình sử dụng hai convolution blocks để trích xuất đặc trưng từ ảnh grayscale kích thước 48×48, sau đó sử dụng fully connected layers để phân loại thành 7 lớp cảm xúc.

Mục tiêu là tạo một kiến trúc tương đối gọn, dễ kiểm tra và có thể sử dụng làm baseline để so sánh với các kiến trúc CNN sâu hơn.

## 3. Kiến trúc mô hình

### 3.1. Feature Extraction

**Block 1**

- Conv2d: 1 → 64 channels, kernel 3×3, padding 1.
- BatchNorm2d: 64.
- ReLU.
- Lặp lại convolution block lần thứ hai với 64 channels.
- MaxPool2d: 2×2.
- Dropout2d: 0.2.

Output shape: `[B, 64, 24, 24]`.

**Block 2**

- Conv2d: 64 → 128 channels, kernel 3×3, padding 1.
- BatchNorm2d: 128.
- ReLU.
- Lặp lại convolution block lần thứ hai với 128 channels.
- MaxPool2d: 2×2.
- Dropout2d: 0.2.

Output shape: `[B, 128, 12, 12]`.

### 3.2. Classifier

- Flatten: chuyển feature map thành vector 18,432 chiều.
- Linear: 18,432 → 512.
- ReLU.
- Dropout: 0.5.
- Linear: 512 → 7.

Output cuối cùng là raw logits, không áp dụng Softmax trong forward().

## 4. Luồng dữ liệu

Input: `[B, 1, 48, 48]`

→ Block 1: `[B, 64, 24, 24]`

→ Block 2: `[B, 128, 12, 12]`

→ Flatten: `[B, 18432]`

→ Linear + ReLU + Dropout: `[B, 512]`

→ Output Linear: `[B, 7]`

## 5. Thông số mô hình

| Thuộc tính | Giá trị |
|---|---:|
| Convolution blocks | 2 |
| Convolution layers | 4 |
| Channels | 64, 128 |
| Kernel size | 3×3 |
| Pooling | MaxPool 2×2 |
| Block dropout | 0.2 |
| Classifier hidden units | 512 |
| Classifier dropout | 0.5 |
| Trainable parameters | 9,700,679 |

## 6. Ưu điểm và hạn chế

**Ưu điểm**
- Kiến trúc đơn giản, dễ triển khai và kiểm thử.
- Số convolution blocks ít hơn các mô hình sâu hơn.
- Có BatchNorm và Dropout để hỗ trợ quá trình huấn luyện.
- Có thể sử dụng làm baseline để so sánh với MediumCNN, Medium01CNN và LargeCNN.

**Hạn chế**
- Chỉ sử dụng hai convolution blocks nên khả năng học đặc trưng phân cấp có thể hạn chế hơn các mô hình sâu.
- Lớp Linear đầu tiên có số lượng tham số lớn do sử dụng Flatten trên feature map 128×12×12.
- Số tham số lớn có thể làm tăng chi phí bộ nhớ và nguy cơ overfitting.

## 7. Kiểm thử

Các kiểm tra cần thực hiện:

- Input `[B, 1, 48, 48]` tạo output `[B, 7]`.
- Hỗ trợ nhiều batch sizes.
- Forward pass trên CPU.
- Output là raw logits.
- Tương thích với `torch.nn.CrossEntropyLoss`.
- Backpropagation tạo gradient cho các tham số mô hình.

## 8. Tệp triển khai

- Model implementation: `src/models/cnn_small.py`
- Shared blocks: `src/models/common.py`
- Model factory: `src/models/__init__.py`
- Model tests: `tests/test_models.py`
