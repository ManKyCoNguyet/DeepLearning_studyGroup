# 04 – TESTS

## Mục đích
Lưu minh chứng cho thấy code PyTorch đã chuyển đổi có thể chạy và thực hiện đúng luồng chính.

## Kiểm thử tối thiểu cho từng module
1. Import được các thư viện và module.
2. Đọc được một batch dữ liệu.
3. Forward pass chạy được và output có shape hợp lý.
4. Loss tính được; backward/optimizer step chạy được (với module huấn luyện).
5. Chạy thử một số batch hoặc một epoch nhỏ.
6. Chạy evaluate/inference và lưu kết quả minh chứng.

## Cách lưu minh chứng
Tạo thư mục con theo module (ví dụ `MLP/`, `CNN/`, `CNN_LSTM/`, `Segmentation/`, `Object_Detection/`) và lưu log, ảnh output hoặc file kết quả nhỏ. Ghi môi trường, lệnh chạy, ngày chạy và trạng thái.

## Lưu ý
Không cần dựng framework test phức tạp. Không ghi kết quả chưa chạy hoặc dùng kết quả của Keras để thay cho minh chứng PyTorch.
