# Segmentation – SegNet – PyTorch

## Phạm vi chuyển đổi
- `5. Others/1_segnet.ipynb`
- Tài nguyên liên quan: `depth_hand.zip` nằm trong archive Keras gốc.

## Đầu ra cần bàn giao
Code PyTorch cho ví dụ SegNet, hướng dẫn chuẩn bị dữ liệu/nhãn, cách chạy và minh chứng đầu ra segmentation.

## Các điểm cần đối chiếu
Encoder/decoder; pooling indices hoặc cơ chế upsampling; kích thước mask; số lớp; cách mã hóa nhãn; loss segmentation; hậu xử lý và cách hiển thị mask.

## Dữ liệu
Không tự ý sao chép nhiều bản dữ liệu lớn. Đọc archive gốc, xác định cấu trúc `depth_hand.zip`, rồi ghi rõ vị trí giải nén và đường dẫn cấu hình trong README/code.
