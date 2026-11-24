# Kiểm thử MLP (C01, C02)

- Ngày chạy: 22/11/2026. Người chạy: TV1.
- Môi trường: Windows 11, Python 3.13, torch 2.14.0+cu130, torchvision 0.29.0, numpy 2.3.4, scipy 1.16.2, matplotlib 3.10.6; GPU NVIDIA GTX 1650 Max-Q (CUDA).
- Lệnh chạy (trong `Tuần 11/02_pytorch/MLP`):
  - `python mnist_mlp.py --smoke` → `mnist_mlp_smoke.log`
  - `python mnist_mlp.py` → `mnist_mlp_full.log`
  - `python function_approximation.py --smoke` → `function_approximation_smoke.log`
  - `python function_approximation.py` → `function_approximation_full.log`

| Hạng mục | C01 MNIST MLP | C02 Function Approximation |
|---|---|---|
| Không import Keras/TensorFlow | Đạt | Đạt |
| Đọc dữ liệu | Đạt: x (60000, 28, 28) float32 trong [0,1]; y (60000,) int64 | Đạt: x_train (1024, 2), y_train (1024, 1), x_test (100, 2) |
| Forward, shape output | Đạt: (128, 28, 28) → (128, 10) | Đạt: (5, 2) → (5, 1) |
| Loss + backward + optimizer step | Đạt | Đạt |
| Smoke test | Đạt (1 epoch x 20 batch) | Đạt (2 cấu hình/thí nghiệm, 1–2 epoch) |
| Train đầy đủ như notebook | Đạt: 30 epoch, test acc 0.9660 (Keras 0.9648) | Đạt: đủ 3 thí nghiệm A, B, C |
| Evaluate / predict | Đạt: xác suất tổng 1.0, lấy được đặc trưng fc2 (1, 512) | Đạt: MSE train/test cho từng cấu hình |
| Lưu/nạp model | Đạt: nạp lại state_dict cho cùng accuracy | Không áp dụng (notebook gốc không lưu model) |

Lỗi còn tồn tại: không có.

Giới hạn: notebook gốc không đặt seed. Vì vậy số liệu PyTorch và Keras chỉ so sánh được về mức độ và xu hướng, không trùng khớp từng chữ số.
