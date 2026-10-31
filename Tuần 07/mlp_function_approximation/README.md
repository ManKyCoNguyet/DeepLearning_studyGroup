
# MLP for 2D Gaussian Function Approximation 

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Dự án nghiên cứu khả năng biểu diễn của Mạng nơ-ron truyền thẳng (Multi-Layer Perceptron - MLP) trong bài toán xấp xỉ hàm phi tuyến (2D Gaussian) bằng PyTorch.**

---

##  Nội dung

1. [Giới thiệu](#1-giới-thiệu)
2. [Mục tiêu & Phạm vi](#2-mục-tiêu--phạm-vi)
3. [Mô tả bài toán](#3-mô-tả-bài-toán)
4. [Kiến trúc & Công nghệ](#4-kiến-trúc--công-nghệ)
5. [Cài đặt & Thiết lập](#5-cài-đặt--thiết-lập)
6. [Mô hình MLP & Huấn luyện](#6-mô-hình-mlp--huấn-luyện)
7. [Thiết kế thực nghiệm](#7-thiết-kế-thực-nghiệm)
8. [Đánh giá & Kết quả](#8-đánh-giá--kết-quả)
9. [Cấu trúc thư mục](#9-cấu-trúc-thư-mục)
10. [Nhóm thực hiện](#10-nhóm-thực-hiện)

---

## 1. Giới thiệu

Trong học máy, khả năng xấp xỉ hàm số (Function Approximation) là một trong những nền tảng quan trọng để nghiên cứu năng lực biểu diễn của mạng nơ-ron. Bài toán này xem xét việc sử dụng MLP để học mối quan hệ phi tuyến giữa hai biến đầu vào và một giá trị đầu ra liên tục.

Dự án xây dựng một quy trình thực nghiệm hoàn chỉnh, tập trung đánh giá tác động của ba yếu tố chính đến hiệu suất mô hình: kích thước tập dữ liệu huấn luyện, số lượng nơ-ron trong tầng ẩn và độ sâu của mạng.

---

## 2. Mục tiêu & Phạm vi

### 2.1. Mục tiêu

1. Triển khai mô hình MLP bằng **PyTorch** để xấp xỉ hàm Gaussian hai chiều.
2. Phân tích ảnh hưởng của số lượng mẫu huấn luyện đến chất lượng xấp xỉ.
3. Khảo sát ảnh hưởng của độ rộng mạng (số nơ-ron) đến năng lực biểu diễn.
4. Đánh giá tác động của độ sâu mạng (số tầng ẩn) đến độ chính xác xấp xỉ.
5. So sánh kết quả qua các chỉ số định lượng và biểu đồ trực quan.
6. Xây dựng quy trình thực nghiệm có tính tái lập (reproducibility) cao.

### 2.2. Phạm vi

- Đối tượng: Bài toán hồi quy trên dữ liệu tổng hợp sinh từ hàm Gaussian hai chiều.
- Trọng tâm: Cấu trúc MLP, dữ liệu huấn luyện và hiệu quả xấp xỉ.
- Ngoài phạm vi: Triển khai trên dữ liệu thực tế, so sánh toàn diện với các kiến trúc Deep Learning khác.

---

## 3. Mô tả bài toán

### 3.1. Phát biểu toán học

Mô hình học hàm ánh xạ từ không gian đầu vào 2 chiều sang đầu ra liên tục:

$$f:\mathbb{R}^{2}\rightarrow\mathbb{R}$$

Với miền dữ liệu đầu vào:

$$x_1 \in [-2,2], \qquad x_2 \in [-4,4]$$

Giá trị mục tiêu ($y$) được sinh từ một hàm Gaussian 2 chiều có:

$$\boldsymbol{\mu} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}, \qquad \boldsymbol{\Sigma} = \begin{bmatrix} 0.3 & -0.5 \\ -0.5 & 2.0 \end{bmatrix}$$

*(Trong đó $\boldsymbol{\mu}$ là vector trung bình và $\boldsymbol{\Sigma}$ là ma trận hiệp phương sai).*

### 3.2. Dữ liệu

Dữ liệu tổng hợp được chia làm ba tập độc lập:

| Tập dữ liệu | Số lượng | Vai trò |
| :--- | :--- | :--- |
| **Training Pool** | `2,000` | Nguồn lấy mẫu huấn luyện cho các cấu hình thí nghiệm. |
| **Validation** | `400` | Điều chỉnh mô hình và Early Stopping (lựa chọn checkpoint tốt nhất). |
| **Test** | `100` | Đánh giá năng lực tổng quát hóa cuối cùng (hoàn toàn độc lập). |

---

## 4. Kiến trúc & Công nghệ

### 4.1. Luồng dữ liệu (Pipeline)

```mermaid
graph TD
    A[Data Generation] --> B[Data Processing & Splitting]
    B --> C[MLP Model Construction]
    C --> D[Model Training]
    D --> E[Validation & Checkpoint Selection]
    E --> F[Experiments A/B/C]
    F --> G[Test Evaluation]
    G --> H[Visualization & Result Analysis]
```

### 4.2. Công nghệ sử dụng

- **Ngôn ngữ:** `Python`
- **Deep Learning:** `PyTorch`
- **Xử lý dữ liệu:** `NumPy`, `Pandas`
- **Trực quan hóa:** `Matplotlib`
- **Quản lý cấu hình & Phiên bản:** `JSON`, `Git`

---

## 5. Cài đặt & Thiết lập

### Yêu cầu hệ thống

- Python (>= 3.8)
- Khuyến nghị sử dụng môi trường ảo (`venv` hoặc `conda`).
- Hỗ trợ CPU/GPU.

### Các bước cài đặt

```bash
# 1. Clone repository (Thay <REPOSITORY_URL> bằng link thực tế)
git clone <REPOSITORY_URL>
cd MLP-Exercise

# 2. Tạo và kích hoạt môi trường ảo
# Trên Windows:
python -m venv .venv
.venv\Scripts\activate

# Trên Linux/macOS:
python3 -m venv .venv
source .venv/bin/activate

# 3. Cài đặt thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 6. Mô hình MLP & Huấn luyện

### Kiến trúc MLP

- **Input:** 2 chiều ($x_1, x_2$)
- **Hidden Layers:** Tùy chỉnh (số tầng, số nơ-ron). Sử dụng các hàm kích hoạt như ReLU, Tanh, Sigmoid.
- **Output:** 1 chiều (biến đổi tuyến tính).

### Quy trình huấn luyện

1. Khởi tạo mô hình, hàm mất mát (Loss) và bộ tối ưu hóa (Optimizer).
2. Huấn luyện trên tập Training, tính loss trên tập Validation qua từng Epoch.
3. **Lưu checkpoint** cho mô hình có Validation Loss thấp nhất.
4. Đánh giá mô hình tốt nhất trên tập Test.

---

## 7. Thiết kế thực nghiệm

Các thí nghiệm được tiến hành có kiểm soát (thay đổi một biến, giữ nguyên các điều kiện khác):

-  **Thí nghiệm A - Ảnh hưởng của Dữ liệu:**

  Khảo sát kích thước tập huấn luyện $N \in \{200, 400, \dots, 2000\}$. Đánh giá mối quan hệ giữa lượng dữ liệu và khả năng xấp xỉ.

-  **Thí nghiệm B - Ảnh hưởng của Độ rộng (Số Nơ-ron):**

  Khảo sát mạng 1 tầng ẩn với số nơ-ron $B \in \{1, 2, \dots, 10\}$. Đánh giá năng lực biểu diễn theo chiều ngang.

-  **Thí nghiệm C - Ảnh hưởng của Độ sâu (Số Tầng):**

  Khảo sát số lượng tầng ẩn $C \in \{1, 2, 3, 4\}$. Đánh giá khả năng xấp xỉ hàm phức tạp và thời gian huấn luyện.

---

## 8. Đánh giá & Kết quả

### 8.1. Chỉ số đánh giá

Chất lượng mô hình được đo lường bằng:

1. **Mean Squared Error (MSE):**

   $$\text{MSE} = \frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2$$

2. **Mean Absolute Error (MAE):**

   $$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N}\vert y_i-\hat{y}_i\vert$$

3. **Root Mean Squared Error (RMSE):**

   $$\text{RMSE} = \sqrt{\text{MSE}}$$

### 8.2. Sản phẩm đầu ra

Toàn bộ kết quả được lưu tự động tại `outputs/`:

- **Checkpoints:** Trọng số mô hình (`.pth`).
- **Logs:** Lịch sử Training/Validation.
- **Predictions:** Dữ liệu dự đoán trên tập test.
- **Figures:**
  - Biểu đồ hội tụ Loss.
  - Phân tích xu hướng MSE theo cấu hình.
  - Trực quan hóa so sánh bề mặt 3D: Actual vs. Predicted Surface.

---

## 9. Cấu trúc thư mục

```text
MLP-Exercise/
├── configs/               # Lưu cấu hình (.json)
├── data/
│   ├── processed/         # Dữ liệu train/val/test (.csv, metadata.json)
│   └── README.md
├── docs/                  # Tài liệu hệ thống
├── outputs/               # Kết quả thực nghiệm
│   ├── checkpoints/
│   ├── logs/
│   ├── predictions/
│   └── figures/
├── src/
│   ├── data/              # Module sinh và xử lý dữ liệu
│   ├── models/            # Kiến trúc MLP
│   ├── training/          # Vòng lặp huấn luyện
│   ├── evaluation/        # Tính toán metrics
│   ├── experiments/       # Chạy các thí nghiệm A, B, C
│   └── visualization/     # Trực quan hóa
├── tests/                 # Mã kiểm thử
├── requirements.txt       # Các thư viện phụ thuộc
└── README.md
```

---

## 10. Nhóm thực hiện

| Thành viên | Nhiệm vụ chính |
| --- | --- |
| **Thành viên 1** | Xây dựng hàm Gaussian, sinh và quản lý dữ liệu. |
| **Thành viên 2** | Lập trình kiến trúc MLP, quy trình Training/Validation, lưu checkpoint. |
| **Thành viên 3** | Triển khai thực nghiệm (A, B, C), tính toán metrics và phân tích. |
| **Thành viên 4** | Tích hợp hệ thống, kiểm thử, trực quan hóa và viết báo cáo. |

---

*Dự án thực hiện cho mục đích nghiên cứu học thuật về Học sâu.*
