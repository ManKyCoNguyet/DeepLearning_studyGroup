# MLP for 2D Gaussian Function Approximation

Dự án xây dựng và đánh giá mô hình **Multi-Layer Perceptron (MLP)** sử dụng PyTorch để xấp xỉ một hàm Gaussian hai chiều. Dự án tập trung khảo sát ảnh hưởng của kích thước dữ liệu huấn luyện, số neuron trên mỗi tầng ẩn và số tầng ẩn đến khả năng xấp xỉ hàm số của mô hình.

## 1. Mục tiêu dự án

- Xây dựng mô hình MLP có kiến trúc linh hoạt bằng PyTorch.
- Sinh dữ liệu từ hàm Gaussian 2D trong miền xác định.
- Huấn luyện mô hình bằng thuật toán tối ưu phù hợp cho bài toán hồi quy.
- Đánh giá chất lượng xấp xỉ trên tập kiểm tra độc lập.
- Thực hiện các thí nghiệm có kiểm soát để phân tích ảnh hưởng của các yếu tố kiến trúc và dữ liệu.
- Lưu cấu hình, lịch sử huấn luyện, kết quả đánh giá và biểu đồ để bảo đảm khả năng tái lập.

## 2. Bài toán

Mô hình nhận hai biến đầu vào $x_1, x_2$ và dự đoán giá trị đầu ra $y$:

$$
f:\mathbb{R}^{2}\rightarrow\mathbb{R}
$$

Dữ liệu được sinh trong miền:

- $x_1 \in [-2,2]$
- $x_2 \in [-4,4]$

Tham số Gaussian được sử dụng theo cấu hình bài tập:

$$
\mu =
\begin{bmatrix}
0 \\
0
\end{bmatrix},
\qquad
C =
\begin{bmatrix}
0.3 & -0.5 \\
-0.5 & 2.0
\end{bmatrix}
$$

Trong đó, \(C\) là ma trận hiệp phương sai. Công thức tính \(y\) cụ thể được triển khai trong `src/data/gaussian.py`.

## 3. Công nghệ sử dụng

| Công nghệ | Mục đích |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| PyTorch | Xây dựng và huấn luyện MLP |
| NumPy | Sinh và xử lý dữ liệu số |
| Pandas | Lưu trữ, đọc và xử lý dữ liệu CSV |
| Matplotlib | Trực quan hóa dữ liệu và kết quả |
| JSON | Lưu cấu hình và metadata |
| Git | Quản lý phiên bản mã nguồn |

Phiên bản thư viện cụ thể được quy định trong `requirements.txt` nếu file này đã được hoàn thiện.

## 4. Cấu trúc thư mục

```text
MLP-Exercise/
├── configs/
│   └── baseline.json
├── data/
│   ├── processed/
│   │   ├── train_pool.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   │   └── metadata.json
│   └── README.md
├── docs/
│   ├── data_contract.md
│   └── ...
├── figures/
│   ├── eda/
│   └── experiments/
├── logs/
│   ├── training/
│   └── experiments/
├── models/
├── src/
│   ├── data/
│   │   ├── gaussian.py
|   |   ├── load_data.py
│   │   └── generate_data.py
│   ├── models/
│   │   └── mlp.py
│   ├── training/
│   │   ├── train.py
│   │   └── engine.py
│   ├── evaluation/
│   └── experiments/
├── tests/
├── reports/
├── slides/
├── requirements.txt
└── README.md
```

**Lưu ý:** Cấu trúc trên là cấu trúc mục tiêu để tổ chức dự án. Các thư mục hoặc file có dấu `...`, chưa được tạo hoặc chưa có trong repository cần được bổ sung theo tình trạng triển khai thực tế; không xem đây là danh sách file đã hoàn thành.

## 5. Chuẩn bị môi trường

Yêu cầu Python và các thư viện cần thiết được khai báo trong `requirements.txt`.

Tạo môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt trên Windows:

```bash
.venv\Scripts\activate
```

Cài đặt thư viện:

```bash
pip install -r requirements.txt
```

Nếu chưa có `requirements.txt`, cần tạo file và ghi các thư viện thực sự được sử dụng trong dự án trước khi chạy lệnh cài đặt.

## 6. Sinh dữ liệu

Từ thư mục gốc repository, chạy:

```bash
python -m src.data.generate_data
```

Theo cấu hình mặc định của chương trình sinh dữ liệu, các file được tạo trong `data/processed/`:

| File | Kích thước mặc định | Vai trò |
|---|---:|---|
| `train_pool.csv` | 2.000 mẫu | Nguồn lấy dữ liệu huấn luyện cho các thí nghiệm |
| `val.csv` | 400 mẫu | Theo dõi và lựa chọn mô hình |
| `test.csv` | 100 mẫu | Đánh giá cuối cùng |
| `metadata.json` | — | Ghi seed, kích thước dữ liệu, miền đầu vào và tham số Gaussian |

Các file CSV sử dụng ba cột `x1`, `x2`, `y`, không lưu thêm cột chỉ mục.

Tập test cần được giữ riêng, không sử dụng để cập nhật trọng số hoặc lựa chọn cấu hình trong quá trình huấn luyện.

## 7. Mô hình MLP

Mô hình được triển khai tại `src/models/mlp.py`.

Các tham số cấu hình chính:

| Tham số | Ý nghĩa |
|---|---|
| `input_dim` | Số chiều đầu vào, mặc định là 2 |
| `hidden_dims` | Danh sách hoặc tuple số neuron của từng tầng ẩn |
| `output_dim` | Số chiều đầu ra, mặc định là 1 |
| `activation` | Hàm kích hoạt của tầng ẩn: `relu`, `tanh` hoặc `sigmoid` |

Mô hình sử dụng các tầng `nn.Linear` kết hợp với hàm kích hoạt ở tầng ẩn. Tầng đầu ra là tầng tuyến tính, phù hợp với bài toán hồi quy.

Đầu vào có dạng `(N, 2)` và đầu ra dự đoán có dạng `(N, 1)`.

Kiểm tra nhanh mô hình:

```bash
python -m src.models.mlp
```

## 8. Thiết kế thí nghiệm

Dự án tổ chức ba nhóm thí nghiệm. Trong mỗi nhóm, cần giữ các điều kiện khác nhất quán và chỉ thay đổi yếu tố đang khảo sát.

### Thí nghiệm A – Ảnh hưởng của kích thước tập huấn luyện

Khảo sát các kích thước:

\[
N\in\{200,400,600,\ldots,2000\}
\]

Các tập con được lấy từ `train_pool.csv`. Mục tiêu là phân tích ảnh hưởng của số lượng mẫu huấn luyện đến khả năng tổng quát hóa của mô hình.

### Thí nghiệm B – Ảnh hưởng của số neuron tầng ẩn

Sử dụng một tầng ẩn, khảo sát số neuron từ 1 đến 10.

Mục tiêu là đánh giá ảnh hưởng của độ rộng mạng đến khả năng xấp xỉ hàm Gaussian 2D.

### Thí nghiệm C – Ảnh hưởng của số tầng ẩn

Khảo sát số tầng ẩn từ 1 đến 4.

Các điều kiện còn lại cần được quy định rõ trong cấu hình thí nghiệm để kết quả so sánh có ý nghĩa.

### Nguyên tắc thực nghiệm

- Sử dụng cùng một tập validation và tập test cho các cấu hình cần so sánh.
- Không dùng tập test để lựa chọn siêu tham số.
- Ghi lại cấu hình và seed cho mỗi lần chạy.
- Lưu lịch sử loss và kết quả đánh giá.
- Nếu chạy nhiều seed, báo cáo kết quả từng lần và thống kê tổng hợp phù hợp.
- Chỉ công bố các kết quả đã thực sự được chạy và kiểm chứng.

## 9. Đánh giá mô hình

Chỉ số đánh giá chính là Mean Squared Error (MSE):

$$
\operatorname{MSE} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2
$$

Có thể bổ sung Mean Absolute Error (MAE):

$$
\operatorname{MAE} = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|
$$

hoặc Root Mean Squared Error (RMSE):

$$
\operatorname{RMSE} = \sqrt{\operatorname{MSE}}
$$

Các kết quả cần được tính trên tập test độc lập sau khi lựa chọn mô hình bằng validation.

## 10. Kết quả và trực quan hóa

Dự án cần lưu các đầu ra phục vụ phân tích và báo cáo:

- Loss huấn luyện và validation theo epoch.
- Bảng kết quả các cấu hình thí nghiệm.
- Biểu đồ so sánh chỉ số đánh giá giữa các cấu hình.
- Đồ thị giá trị thật so với giá trị dự đoán.
- Bề mặt hàm Gaussian mục tiêu và bề mặt do MLP xấp xỉ.
- Checkpoint của mô hình tốt nhất nếu phù hợp với quy trình thực nghiệm.

Các thư mục `logs/`, `figures/` và `models/` được sử dụng để tổ chức các đầu ra tương ứng. Tên file và định dạng cuối cùng cần thống nhất giữa các thành viên.

## 11. Phân công và tích hợp

Dự án được triển khai theo các nhóm nhiệm vụ:

- **TV1 – Dữ liệu:** xây dựng hàm Gaussian, sinh và chia dữ liệu, phân tích dữ liệu và chuẩn hóa giao diện dữ liệu.
- **TV2 – Mô hình và huấn luyện:** xây dựng MLP, vòng lặp huấn luyện, đánh giá và lưu checkpoint.
- **TV3 – Thực nghiệm:** triển khai các thí nghiệm A/B/C, chạy mô hình theo cấu hình và tổng hợp kết quả.
- **TV4 – Tích hợp và tài liệu:** kiểm tra cấu trúc repository, thống nhất cách chạy chương trình, hoàn thiện README, kiểm tra đầu ra và chuẩn bị tài liệu bàn giao.

Các thành viên cần thống nhất giao diện hàm, schema dữ liệu, tên file đầu ra và cách lưu cấu hình trước khi tích hợp.

## 12. Kiểm thử trước khi bàn giao

- [ ] Sinh dữ liệu thành công và đúng kích thước.
- [ ] Schema CSV thống nhất: `x1`, `x2`, `y`.
- [ ] Mô hình nhận đầu vào `(N, 2)` và trả đầu ra `(N, 1)`.
- [ ] Vòng lặp huấn luyện và validation hoạt động.
- [ ] Checkpoint được lưu theo tiêu chí đã thống nhất.
- [ ] Thí nghiệm A/B/C chạy theo đúng cấu hình.
- [ ] Có log và bảng kết quả của các lần chạy.
- [ ] Có biểu đồ cần thiết cho báo cáo.
- [ ] README và `requirements.txt` phản ánh đúng repository.
- [ ] Báo cáo và slide sử dụng kết quả thực nghiệm thực tế.
- [ ] Kiểm tra lại gói bàn giao cuối cùng.

## 13. Hạn chế và phạm vi

Đây là bài toán xấp xỉ một hàm mục tiêu được xác định trước bằng dữ liệu tổng hợp. Kết quả phản ánh khả năng học và xấp xỉ của MLP trong thiết lập thực nghiệm này; không tự động chứng minh mô hình có hiệu quả tương tự trên dữ liệu thực tế.

Các kết luận cần dựa trên số liệu, biểu đồ và thiết lập thí nghiệm đã được ghi nhận.

## 14. Tài liệu tham khảo

- Tài liệu PyTorch: https://pytorch.org/docs/stable/index.html
- Tài liệu NumPy: https://numpy.org/doc/
- Tài liệu pandas: https://pandas.pydata.org/docs/
- Tài liệu Matplotlib: https://matplotlib.org/stable/

