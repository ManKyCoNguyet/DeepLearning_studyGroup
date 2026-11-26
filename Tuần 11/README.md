# BỘ CHUYỂN ĐỔI CODE KERAS SANG PYTORCH

## 1. Giới thiệu

Dự án thực hiện chuyển đổi các ví dụ mã nguồn và mô hình học sâu được xây dựng bằng **Keras** sang **PyTorch**. Mục tiêu là giữ nguyên bài toán, dữ liệu, kiến trúc mô hình và quy trình thực nghiệm ban đầu trong phạm vi có thể, đồng thời triển khai lại bằng PyTorch để đối chiếu và đánh giá kết quả.

Bên cạnh phần mã nguồn, dự án còn bao gồm tài liệu hướng dẫn, kiểm thử, minh chứng thực nghiệm và báo cáo quá trình chuyển đổi.

Repository được tổ chức nhằm hỗ trợ các thành viên làm việc độc lập trên từng module, sau đó tích hợp thành một bộ mã nguồn thống nhất.

**Lưu ý:** README này mô tả cấu trúc tổ chức, quy ước và quy trình làm việc của dự án. Mức độ hoàn thành của từng module cần được xác nhận thông qua mã nguồn, tài liệu và kết quả kiểm thử tương ứng.

## 2. Mục tiêu dự án

Các mục tiêu chính:

- Chuyển đổi mã nguồn từ Keras sang PyTorch.
- Tái triển khai kiến trúc mô hình, hàm mất mát, optimizer và quy trình huấn luyện.
- Đối chiếu cách xử lý dữ liệu, kích thước đầu vào và đầu ra giữa hai framework.
- Kiểm thử khả năng hoạt động của phiên bản PyTorch.
- Đánh giá và so sánh kết quả thực nghiệm khi có đủ điều kiện đối chiếu.
- Xây dựng tài liệu hướng dẫn sử dụng và báo cáo quá trình chuyển đổi.
- Tổ chức mã nguồn và tài nguyên để thuận tiện cho việc tích hợp, bảo trì và bàn giao.

## 3. Cấu trúc thư mục

```text
KERAS_TO_PYTORCH/
│
├── 01_keras_original/
│   ├── README.md
│   └── ...
│
├── 02_pytorch/
│   ├── README.md
│   ├── ...
│   └── [Các module PyTorch]
│
├── 03_data/
│   ├── README.md
│   └── ...
│
├── 04_tests/
│   ├── README.md
│   ├── logs/
│   └── ...
│
│
├── requirements.txt
├── Bang_phan_cong.xlsx
└── README.md
```

### 3.1. Mô tả các thư mục và tệp

| Thành phần | Chức năng |
|---|---|
| `01_keras_original/` | Lưu trữ mã nguồn Keras ban đầu để tham chiếu và đối chiếu. |
| `02_pytorch/` | Chứa các module được chuyển đổi sang PyTorch. |
| `03_data/` | Lưu dữ liệu cần thiết hoặc tài liệu hướng dẫn tải và chuẩn bị dữ liệu. |
| `04_tests/` | Lưu mã kiểm thử, log, kết quả chạy và minh chứng hoạt động. |
| `requirements.txt` | Khai báo các thư viện cần thiết cho môi trường Python chung. |
| `Bang_phan_cong.xlsx` | Theo dõi phân công công việc, tiến độ và trạng thái thực hiện của các thành viên. |

Mỗi thư mục thành phần có thể chứa README riêng để mô tả nội dung, cấu trúc chi tiết và hướng dẫn sử dụng.

## 4. Quy ước tổ chức và phát triển

### 4.1. Mã nguồn Keras gốc

- Giữ nguyên mã nguồn ban đầu trong `01_keras_original/`.
- Không chỉnh sửa trực tiếp hoặc ghi đè lên notebook Keras gốc.
- Sử dụng mã nguồn gốc làm cơ sở đối chiếu trong quá trình chuyển đổi.
- Nếu cần thử nghiệm hoặc sửa lỗi trên phiên bản Keras, hãy tạo bản sao riêng và ghi rõ thay đổi.

### 4.2. Mã nguồn PyTorch

Mỗi module trong `02_pytorch/` cần được tổ chức rõ ràng, thuận tiện cho việc thực thi và kiểm thử.

Tùy theo đặc điểm của bài toán, module nên bao gồm:

- Mã định nghĩa kiến trúc mô hình.
- Mã chuẩn bị và xử lý dữ liệu.
- Mã huấn luyện mô hình.
- Mã đánh giá và suy luận.
- Cấu hình huấn luyện nếu có.
- README hướng dẫn cài đặt và chạy chương trình.

Tên file và thư mục cần thống nhất, có ý nghĩa và phản ánh đúng chức năng.

### 4.3. Dữ liệu

- Không đưa dữ liệu dung lượng lớn vào repository nếu không thực sự cần thiết.
- Hạn chế lưu nhiều bản sao của cùng một dataset.
- Ghi rõ nguồn dữ liệu, đường dẫn tải và cách chuẩn bị dữ liệu trong README của module.
- Thống nhất cách tổ chức thư mục dữ liệu và cách tham chiếu đường dẫn.
- Không đưa thông tin nhạy cảm, API key hoặc thông tin xác thực vào mã nguồn.

### 4.4. Kiểm thử và minh chứng

Mỗi module cần có minh chứng kiểm thử phù hợp với đặc điểm của bài toán, chẳng hạn:

- Kiểm tra khả năng import và khởi tạo mô hình.
- Kiểm tra kích thước (shape) của dữ liệu đầu vào và đầu ra.
- Kiểm tra quá trình forward.
- Kiểm tra loss và khả năng thực hiện backward.
- Kiểm tra khả năng huấn luyện và đánh giá.
- Lưu log, kết quả hoặc hình ảnh minh chứng khi thực hiện chạy thực nghiệm.

Chỉ ghi nhận các kết quả đã thực sự chạy. Không tự tạo hoặc suy đoán số liệu để đưa vào báo cáo.

## 5. Nguyên tắc chuyển đổi Keras sang PyTorch

Quá trình chuyển đổi cần tuân thủ các nguyên tắc sau:

1. **Giữ nguyên bài toán:** Không tự ý thay đổi mục tiêu hoặc bản chất của bài toán ban đầu.
2. **Đối chiếu kiến trúc:** Kiểm tra số lượng lớp, thứ tự lớp, số kênh, kích thước kernel, stride, padding và activation function.
3. **Đối chiếu dữ liệu:** Đảm bảo cách đọc dữ liệu, tiền xử lý, chuẩn hóa, chia tập và mã hóa nhãn phù hợp với phiên bản gốc.
4. **Đối chiếu huấn luyện:** Chuyển đổi đúng hàm mất mát, optimizer, learning rate, batch size và các thiết lập liên quan.
5. **Đối chiếu đánh giá:** Sử dụng các chỉ số phù hợp với bài toán và ghi rõ phương pháp tính.
6. **Kiểm tra tính tương thích:** Đảm bảo kích thước tensor và kiểu dữ liệu phù hợp với các phép toán trong PyTorch.
7. **Ghi nhận khác biệt:** Nếu có thay đổi do khác biệt giữa hai framework hoặc giới hạn môi trường, cần giải thích rõ trong tài liệu và báo cáo.

Không yêu cầu kết quả giữa hai framework phải giống nhau tuyệt đối trong mọi trường hợp. Những khác biệt phát sinh từ cơ chế khởi tạo trọng số, phép tính số học, thứ tự xử lý hoặc thiết lập huấn luyện cần được ghi nhận và giải thích.

## 6. Quy trình thực hiện

Quy trình chuyển đổi và tích hợp được đề xuất như sau:

| Bước | Công việc | Kết quả cần có |
|---|---|---|
| 1 | Khảo sát mã nguồn Keras gốc | Xác định kiến trúc, dữ liệu và quy trình thực nghiệm. |
| 2 | Phân tích yêu cầu chuyển đổi | Xác định các thành phần cần triển khai lại bằng PyTorch. |
| 3 | Xây dựng phiên bản PyTorch | Hoàn thành mô hình, dữ liệu và quy trình huấn luyện. |
| 4 | Kiểm thử module | Kiểm tra cấu trúc tensor, forward, loss và khả năng chạy. |
| 5 | Thực nghiệm | Huấn luyện, đánh giá và lưu kết quả thực tế. |
| 6 | Hoàn thiện tài liệu | Viết README module và nội dung báo cáo tương ứng. |
| 7 | Tích hợp | Rà soát cấu trúc, thư viện và khả năng tương thích giữa các module. |
| 8 | Bàn giao | Hoàn thiện mã nguồn, tài nguyên, báo cáo và hướng dẫn sử dụng. |

## 7. Cài đặt môi trường

### 7.1. Yêu cầu

- Python 3.x.
- pip.
- Các thư viện được khai báo trong `requirements.txt`.
- PyTorch phù hợp với môi trường CPU hoặc GPU sử dụng.

Phiên bản Python và các thư viện cụ thể cần được xác nhận theo yêu cầu thực tế của từng module.

### 7.2. Tạo môi trường ảo

Có thể sử dụng `venv` để tạo môi trường Python riêng:

```bash
python -m venv .venv
```

Kích hoạt môi trường trên Windows:

```bash
.venv\Scripts\activate
```

Trên Linux hoặc macOS:

```bash
source .venv/bin/activate
```

### 7.3. Cài đặt thư viện

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Kiểm tra PyTorch:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

