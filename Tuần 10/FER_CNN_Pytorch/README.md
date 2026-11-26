# Facial Emotion Recognition with CNN (PyTorch)

Hệ thống nhận dạng cảm xúc khuôn mặt sử dụng **Convolutional Neural Network (CNN)** và **PyTorch** trên bộ dữ liệu FER2013. Dự án tập trung xây dựng, huấn luyện và so sánh nhiều kiến trúc CNN, khảo sát ảnh hưởng của cấu hình huấn luyện và đánh giá hiệu năng phân loại cảm xúc.

## Mục lục

1. [Giới thiệu](#1-giới-thiệu)
2. [Mục tiêu dự án](#2-mục-tiêu-dự-án)
3. [Dữ liệu và quy ước nhãn](#3-dữ-liệu-và-quy-ước-nhãn)
4. [Công nghệ sử dụng](#4-công-nghệ-sử-dụng)
5. [Cài đặt môi trường](#5-cài-đặt-môi-trường)
6. [Chuẩn bị dữ liệu](#6-chuẩn-bị-dữ-liệu)
7. [Huấn luyện mô hình](#7-huấn-luyện-mô-hình)
8. [Thực hiện các thí nghiệm](#8-thực-hiện-các-thí-nghiệm)
9. [Đánh giá và trực quan hóa](#9-đánh-giá-và-trực-quan-hóa)
10. [Theo dõi thực nghiệm](#10-theo-dõi-thực-nghiệm)
11. [Quy tắc bàn giao và quản lý mã nguồn](#11-quy-tắc-bàn-giao-và-quản-lý-mã-nguồn)
12. [Tài liệu tham khảo](#12-tài-liệu-tham-khảo)

---

## 1. Giới thiệu

Facial Emotion Recognition là bài toán nhận dạng cảm xúc thông qua hình ảnh khuôn mặt. Dự án xây dựng hệ thống phân loại ảnh khuôn mặt thành bảy trạng thái cảm xúc bằng các mô hình CNN được triển khai với PyTorch.

Các kiến trúc được khảo sát có quy mô khác nhau nhằm đánh giá ảnh hưởng của độ sâu mạng, số lượng lớp tích chập và cấu hình huấn luyện đến hiệu năng phân loại.

Dự án bao gồm các công đoạn chính:

- Chuẩn bị và kiểm tra dữ liệu.
- Xây dựng các kiến trúc CNN.
- Huấn luyện và khảo sát cấu hình thực nghiệm.
- Đánh giá hiệu năng trên dữ liệu kiểm thử.
- Phân tích lỗi phân loại và trực quan hóa bộ lọc tích chập.

## 2. Mục tiêu dự án

Các mục tiêu chính:

- Xây dựng hệ thống phân loại cảm xúc khuôn mặt sử dụng PyTorch.
- Triển khai và so sánh nhiều kiến trúc CNN có quy mô khác nhau.
- Khảo sát ảnh hưởng của kiến trúc và learning rate đến kết quả huấn luyện.
- Đánh giá mô hình bằng các chỉ số Accuracy, Precision, Recall và F1-score.
- Phân tích kết quả phân loại theo từng lớp cảm xúc.
- Trực quan hóa trọng số của các bộ lọc tại tầng tích chập cuối.

## 3. Dữ liệu và quy ước nhãn

### 3.1. Dataset

Dự án sử dụng bộ dữ liệu **FER2013 (Facial Expression Recognition Challenge)**.

Đặc điểm dữ liệu:

| Thuộc tính | Giá trị |
|---|---|
| Dataset | FER2013 |
| Loại ảnh | Grayscale |
| Kích thước ảnh | 48 × 48 pixels |
| Số kênh | 1 |
| Số lớp cảm xúc | 7 |
| Định dạng dữ liệu gốc | CSV |

File CSV có các cột chính:

- `emotion`: nhãn cảm xúc.
- `pixels`: giá trị pixel của ảnh.
- `Usage`: phân tập dữ liệu.

Các giá trị thường gặp trong cột `Usage`:

- `Training`: tập huấn luyện.
- `PublicTest`: tập kiểm định công khai.
- `PrivateTest`: tập kiểm thử cuối.

### 3.2. Quy ước nhãn

Dự án giữ nguyên mapping nhãn số chính thức của FER2013:

| Label | Emotion |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

**Lưu ý:** Không sử dụng `LabelEncoder` để tự động mã hóa lại nhãn theo thứ tự chữ cái. Việc thay đổi mapping có thể khiến nhãn dự đoán không còn tương ứng với quy ước của FER2013.

### 3.3. Vị trí lưu dữ liệu

Dữ liệu gốc được đặt tại:

```text
data/
└── raw/
    └── fer2013.csv
```

Không đưa dữ liệu gốc có bản quyền hoặc giới hạn phân phối vào repository hay file ZIP bàn giao. Thành viên cần tải dữ liệu từ nguồn Kaggle được cấp quyền và đặt đúng vị trí theo hướng dẫn.

## 4. Công nghệ sử dụng

| Công nghệ | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| PyTorch | Xây dựng và huấn luyện CNN |
| NumPy | Xử lý dữ liệu số |
| Pandas | Đọc và xử lý dữ liệu CSV |
| Matplotlib | Trực quan hóa kết quả |
| Scikit-learn | Hỗ trợ đánh giá mô hình |
| PyYAML | Quản lý cấu hình YAML |
| Weights & Biases | Theo dõi thực nghiệm |

Các thư viện và phiên bản được quản lý thông qua `requirements.txt`.

## 5. Cài đặt môi trường

### 5.1. Yêu cầu

- Python.
- pip.
- PyTorch.
- Các thư viện được khai báo trong `requirements.txt`.

### 5.2. Tạo môi trường ảo

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 5.3. Cài đặt thư viện

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Chuẩn bị dữ liệu

Sau khi đặt file `fer2013.csv` vào `data/raw/`, chạy:

```bash
python scripts/prepare_data.py \
    --input data/raw/fer2013.csv \
    --output data/processed
```

Script thực hiện kiểm tra:

- Cấu trúc và schema của dữ liệu.
- Số lượng mẫu.
- Các giá trị nhãn cảm xúc.
- Các phân tập trong cột `Usage`.
- Tính hợp lệ của dữ liệu đầu vào.

Kết quả được xuất dưới dạng manifest CSV phục vụ việc kiểm tra và quản lý dữ liệu.

Quá trình chuẩn bị dữ liệu không tự ý thay đổi cách chia tập dữ liệu gốc.

## 7. Huấn luyện mô hình

### 7.1. Chạy baseline

Để huấn luyện mô hình SmallCNN với cấu hình cơ sở:

```bash
python scripts/train.py \
    --config configs/base.yaml \
    --model small
```

Cấu hình huấn luyện được quản lý thông qua file YAML, giúp thống nhất các tham số giữa những lần chạy.

### 7.2. Các mô hình

Dự án khảo sát bốn kiến trúc CNN:

| Mô hình | Đặc điểm |
|---|---|
| SmallCNN | Kiến trúc CNN gọn, dùng làm baseline |
| MediumCNN | Mở rộng số block và số kênh tích chập |
| Medium01CNN | Tăng số lớp Conv2D trong các block |
| LargeCNN | Kiến trúc sâu và có quy mô lớn hơn |

Các mô hình nhận đầu vào ảnh grayscale kích thước `48 × 48` và trả về 7 logits tương ứng với 7 lớp cảm xúc.

## 8. Thực hiện các thí nghiệm

Chạy toàn bộ ma trận thực nghiệm bằng lệnh:

```bash
python scripts/run_experiments.py \
    --config configs/experiments.yaml
```

Các thí nghiệm tập trung vào:

- So sánh các kiến trúc CNN có quy mô khác nhau.
- Khảo sát ảnh hưởng của số lượng convolution block.
- Khảo sát ảnh hưởng của số lớp Conv2D trong mỗi block.
- Đánh giá ảnh hưởng của learning rate đến quá trình huấn luyện.

Mỗi lần chạy cần lưu lại cấu hình, seed, metrics, checkpoint và thông tin cần thiết để truy xuất kết quả.

## 9. Đánh giá và trực quan hóa

### 9.1. Đánh giá mô hình

Sử dụng checkpoint đã lưu để đánh giá:

```bash
python scripts/evaluate.py \
    --config configs/base.yaml \
    --checkpoint checkpoints/EXP01_small_baseline_best.pt
```

Các chỉ số đánh giá bao gồm:

- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Weighted F1-score.
- Confusion Matrix.

### 9.2. Trực quan hóa convolution filters

Chạy lệnh:

```bash
python scripts/visualize_filters.py \
    --config configs/base.yaml \
    --checkpoint checkpoints/EXP01_small_baseline_best.pt
```

Mục đích là trực quan hóa các bộ lọc đã học tại tầng tích chập được lựa chọn, qua đó hỗ trợ phân tích trọng số và khả năng biểu diễn đặc trưng của mô hình.

**Lưu ý:** Convolution filters là trọng số được học trong quá trình huấn luyện, không phải feature maps được tạo ra khi ảnh đi qua mạng.

## 10. Theo dõi thực nghiệm

Dự án sử dụng **Weights & Biases (W&B)** để theo dõi và quản lý lịch sử thực nghiệm.

### 10.1. Cấu hình dự án

| Thuộc tính | Giá trị |
|---|---|
| Project | `fer2013-cnn-homework` |
| Entity | Tài khoản hoặc nhóm được thống nhất |
| Run naming | `EXPxx_<model>_<purpose>_seed<seed>` |

### 10.2. Thông tin cần ghi nhận

Mỗi run cần ghi nhận tối thiểu:

- `train_loss`
- `train_accuracy`
- `val_loss`
- `val_accuracy`
- `learning_rate`
- `epoch`
- `test_accuracy`
- `macro_f1`
- Confusion matrix dưới dạng artifact hoặc hình ảnh.
- Cấu hình thực nghiệm.
- Checkpoint tốt nhất.

CSV được sử dụng làm bản sao phục vụ kiểm tra và xử lý kết quả khi cần làm việc offline.

### 10.3. Bảo mật API key

Không ghi API key trực tiếp vào mã nguồn hoặc commit lên Git.

Có thể xác thực bằng:

```bash
wandb login
```

Hoặc thiết lập biến môi trường:

```bash
WANDB_API_KEY=your_api_key
```

Không chia sẻ API key trong README, file cấu hình công khai hoặc repository.

## 11. Quy tắc bàn giao và quản lý mã nguồn

### 11.1. Quy tắc phát triển

- Mỗi thành viên làm việc trên branch riêng.
- Tên file cần thể hiện rõ module hoặc mô hình phụ trách.
- Không tự ý thay đổi giao diện hàm dùng chung mà không thông báo cho các thành viên liên quan.
- Mọi thay đổi giao diện hàm cần cập nhật tài liệu README và thông báo cho TV4 trước khi merge.
- Các thay đổi phải được kiểm tra trước khi tích hợp vào nhánh chính.

### 11.2. Quy tắc quản lý dữ liệu và file

Không commit các thành phần sau nếu repository không yêu cầu:

- Dataset gốc.
- Môi trường ảo `.venv/`.
- Cache và file tạm.
- Checkpoint có dung lượng lớn.
- API key, mật khẩu và thông tin xác thực.

### 11.3. Tiến độ dự án

| Hạng mục | Thời hạn |
|---|---|
| Code freeze | 24/11/2026 |
| Hoàn tất nội dung và kết quả được phân công | 28/11/2026 |

## 12. Tài liệu tham khảo

1. I. J. Goodfellow et al., “Challenges in Representation Learning: Facial Expression Recognition Challenge,” Kaggle, 2013. [Online]. Available: https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge/data

2. A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” *Advances in Neural Information Processing Systems*, vol. 32, pp. 8024–8035, 2019.

3. M. Tan and Q. V. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” *Proceedings of the 36th International Conference on Machine Learning*, vol. 97, pp. 6105–6114, 2019.

4. S. Ioffe and C. Szegedy, “Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift,” *Proceedings of the 32nd International Conference on Machine Learning*, vol. 37, pp. 448–456, 2015.

5. K. Simonyan and A. Zisserman, “Very Deep Convolutional Networks for Large-Scale Image Recognition,” *International Conference on Learning Representations*, 2015.

---

**Facial Emotion Recognition with CNN (PyTorch)**  
Academic Deep Learning Project | FER2013 | PyTorch
