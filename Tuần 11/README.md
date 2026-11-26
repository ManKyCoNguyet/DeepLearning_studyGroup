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
├── 05_report/
│   ├── README.md
│   ├── figures/
│   ├── tables/
│   └── ...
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
| `05_report/` | Chứa báo cáo, hình ảnh, bảng biểu và các tài liệu liên quan đến thực nghiệm. |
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

**Lưu ý:** `requirements.txt` là danh sách thư viện dùng chung. Cần rà soát và cập nhật theo các import thực tế của toàn bộ module trước khi chốt môi trường. Đối với PyTorch có hỗ trợ CUDA, cần lựa chọn phiên bản tương thích với môi trường phần cứng và driver.

## 8. Hướng dẫn sử dụng

Do repository gồm nhiều bài toán và module độc lập, cách chạy cụ thể được quy định trong README của từng module thuộc `02_pytorch/`.

Trước khi thực thi, người dùng cần:

1. Cài đặt môi trường theo hướng dẫn ở mục 7.
2. Chuẩn bị dataset theo hướng dẫn của module tương ứng.
3. Kiểm tra các đường dẫn dữ liệu và cấu hình.
4. Thực hiện chạy chương trình theo hướng dẫn trong README module.
5. Kiểm tra thư mục đầu ra để xác nhận log, checkpoint hoặc kết quả đánh giá đã được lưu.

Không nên giả định tất cả module đều sử dụng chung một lệnh chạy hoặc cùng một cấu trúc dữ liệu.

## 9. Báo cáo và kết quả thực nghiệm

Thư mục `05_report/` lưu trữ tài liệu mô tả quá trình chuyển đổi và kết quả thực nghiệm.

Nội dung báo cáo nên bao gồm:

- Giới thiệu bài toán và mục tiêu chuyển đổi.
- Mô tả mã nguồn Keras ban đầu.
- Phân tích kiến trúc và phương pháp triển khai.
- Mô tả quá trình chuyển đổi sang PyTorch.
- Thiết lập môi trường và cấu hình thực nghiệm.
- Kết quả kiểm thử và đánh giá.
- So sánh giữa Keras và PyTorch khi có dữ liệu đối chiếu.
- Phân tích các khác biệt, hạn chế và nguyên nhân.
- Kết luận và hướng phát triển.

Các hình ảnh, bảng biểu và kết quả thực nghiệm cần được lưu trữ có tổ chức trong thư mục `05_report/`, đồng thời sử dụng tên file rõ ràng để thuận tiện khi đưa vào báo cáo.

## 10. Quản lý công việc và phối hợp nhóm

`Bang_phan_cong.xlsx` là tài liệu theo dõi công việc chung của nhóm.

Các thành viên cần cập nhật:

- Công việc được giao.
- Người chịu trách nhiệm chính.
- Trạng thái thực hiện.
- Tiến độ và thời hạn.
- Tệp đầu vào và đầu ra.
- Các công việc phụ thuộc.
- Vấn đề phát sinh và ghi chú bàn giao.

Mỗi công việc cần có người chịu trách nhiệm chính để tránh trùng lặp hoặc bỏ sót. Khi hoàn thành một module, thành viên phụ trách cần bàn giao đầy đủ mã nguồn, README, cấu hình và minh chứng kiểm thử liên quan.

## 11. Tiêu chí hoàn thành và bàn giao

Một module được xem là sẵn sàng bàn giao khi đáp ứng các tiêu chí phù hợp sau:

- [ ] Có mã nguồn Keras gốc để đối chiếu.
- [ ] Có phiên bản triển khai bằng PyTorch.
- [ ] Có README mô tả cấu trúc và hướng dẫn chạy.
- [ ] Có thông tin về dataset và cách chuẩn bị dữ liệu.
- [ ] Có cấu hình huấn luyện và đánh giá.
- [ ] Kiểm tra được khả năng khởi tạo và thực thi mô hình.
- [ ] Có log hoặc minh chứng kiểm thử thực tế.
- [ ] Có checkpoint hoặc kết quả đầu ra nếu bài toán yêu cầu.
- [ ] Có nội dung báo cáo tương ứng.
- [ ] Không chứa dữ liệu, file tạm hoặc thông tin xác thực không cần thiết.

Các tiêu chí không áp dụng cho một module cụ thể cần được ghi chú thay vì đánh dấu hoàn thành khi chưa thực hiện.

## 12. Lưu ý chung

- Ưu tiên tính nhất quán giữa mã nguồn gốc, phiên bản chuyển đổi và báo cáo.
- Không thay đổi dữ liệu hoặc thiết lập thực nghiệm mà không ghi nhận.
- Không commit checkpoint, dataset lớn hoặc file sinh ra trong quá trình chạy nếu không cần thiết.
- Không lưu API key, mật khẩu hoặc token trong repository.
- Kiểm tra đường dẫn tương đối để hạn chế phụ thuộc vào máy cá nhân.
- Cập nhật README khi có thay đổi về cấu trúc, cách cài đặt hoặc cách chạy.
- Đảm bảo repository sau khi tích hợp có thể được người khác tiếp nhận và sử dụng theo tài liệu bàn giao.

---

**Mục tiêu cuối cùng:** Xây dựng một repository có cấu trúc rõ ràng, mã nguồn có thể kiểm thử, kết quả thực nghiệm có minh chứng và tài liệu đầy đủ, phục vụ việc chuyển đổi, đối chiếu và bàn giao các ví dụ Keras sang PyTorch.
