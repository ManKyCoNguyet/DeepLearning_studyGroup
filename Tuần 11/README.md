# BỘ CHUYỂN ĐỔI CODE KERAS SANG PYTORCH

## 1. Mục đích
Bộ thư mục này phục vụ đúng yêu cầu: chuyển các ví dụ code hiện có từ Keras sang PyTorch, viết báo cáo về quá trình chuyển đổi và bàn giao code cùng tài nguyên liên quan. Đây là **khung tổ chức và bàn giao**, không phải bộ code PyTorch đã hoàn thành.

## 2. Cấu trúc
- `01_keras_original/`: lưu nguyên bản mã nguồn Keras để đối chiếu; không chỉnh sửa trực tiếp.
- `02_pytorch/`: chứa code PyTorch được chuyển đổi, chia theo nhóm mô hình.
- `03_data/`: dữ liệu cần thiết hoặc hướng dẫn lấy/giải nén dữ liệu.
- `04_tests/`: kiểm thử nhanh, log và minh chứng chạy code.
- `05_report/`: báo cáo quá trình chuyển đổi và hình/bảng minh chứng.
- `requirements.txt`: danh sách thư viện của môi trường chung, cần chốt theo import thực tế.
- `Bang_phan_cong.xlsx`: bảng phân công và tiến độ của nhóm.

## 3. Quy tắc làm việc
1. Đọc README trong thư mục module trước khi làm.
2. Giữ nguyên notebook Keras gốc; không ghi đè hoặc sửa bản gốc.
3. Mỗi module phải có code PyTorch, README hướng dẫn chạy, và minh chứng kiểm thử tối thiểu.
4. Không tự ý thay đổi bài toán, dataset, kiến trúc hoặc mục tiêu của ví dụ nếu không cần thiết cho việc chuyển đổi. Nếu bắt buộc thay đổi, ghi rõ lý do trong báo cáo.
5. Không đưa dữ liệu lớn trùng lặp vào nhiều thư mục. Ghi rõ cách tải/giải nén trong README của module.
6. Chỉ ghi nhận kết quả thực tế đã chạy; không điền số liệu giả.

## 4. Trình tự đề xuất
1. Đối chiếu notebook Keras gốc.
2. Chuyển mô hình, loss, optimizer, vòng lặp huấn luyện và đánh giá sang PyTorch.
3. Kiểm tra shape dữ liệu, output, loss và khả năng chạy.
4. Lưu log/minh chứng trong `04_tests/`.
5. Viết phần báo cáo tương ứng trong `05_report/`.
6. Tích hợp và rà soát toàn bộ gói trước khi nộp.

## 5. Cài đặt
Tạo môi trường Python riêng, sau đó cài các thư viện trong `requirements.txt`. Phiên bản trong file hiện là danh sách khởi đầu; TV1 cần rà soát và chốt lại sau khi các module xác nhận import thực tế.
