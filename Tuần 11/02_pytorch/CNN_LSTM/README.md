# CNN-LSTM – PyTorch

## Phạm vi chuyển đổi
- `3. CNN + LSTM/MNIST_CNN_LSTM.ipynb`

## Đầu ra cần bàn giao
Code PyTorch giữ được luồng kết hợp CNN và LSTM theo notebook gốc, kèm hướng dẫn chạy và minh chứng.

## Các điểm cần đối chiếu
Shape tensor trước/sau CNN; cách tạo chuỗi đầu vào cho LSTM; `batch_first`; kích thước hidden state; cách lấy output cuối; loss, optimizer và vòng lặp huấn luyện.

## Lưu ý
Đặc biệt kiểm tra thứ tự chiều batch/sequence/feature. Không chỉ chuyển cú pháp layer mà bỏ qua thay đổi shape giữa Keras và PyTorch.
