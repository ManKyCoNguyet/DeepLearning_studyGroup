# Outputs

## 1. Giới thiệu

Thư mục `outputs/` lưu trữ các sản phẩm đầu ra được tạo trong quá trình huấn luyện, thực nghiệm và đánh giá mô hình MLP. Đây là nơi tập trung dữ liệu kết quả, mô hình đã huấn luyện và các tệp phục vụ phân tích, trực quan hóa.

## 2. Cấu trúc thư mục

```text
outputs/
├── logs/
├── tables/
├── checkpoints/
└── predictions/
```

| Thư mục | Mô tả |
|---|---|
| `logs/` | Lưu kết quả chi tiết của từng lần chạy thực nghiệm A, B, C, bao gồm cấu hình, random seed, các chỉ số đánh giá và thời gian thực thi. |
| `tables/` | Lưu các bảng tổng hợp, so sánh và thống kê kết quả giữa các cấu hình thực nghiệm. |
| `checkpoints/` | Lưu trọng số mô hình dưới định dạng `.pt` hoặc `.pth`, được lựa chọn dựa trên validation loss. |
| `predictions/` | Lưu giá trị thực tế (`y_true`) và giá trị dự đoán (`y_pred`) trên tập dữ liệu đánh giá, phục vụ phân tích sai số và trực quan hóa. |

