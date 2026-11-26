# Kết quả kiểm thử tích hợp (C10)

- Thời điểm chạy: 2026-11-22 11:44
- Môi trường: Windows 11, Python 3.13.3, torch 2.14.0+cu130, torchvision 0.29.0+cu130, numpy 2.3.4, thiết bị cuda (NVIDIA GeForce GTX 1650 with Max-Q Design)
- Lệnh: `python 04_tests/run_integration_tests.py`
- Tổng hợp: 7/9 module đạt toàn bộ bước kiểm thử

Phạm vi: kiểm thử tối thiểu theo sheet PHÂN CÔNG (đường dẫn, import, đọc dữ liệu, forward, shape, loss/backward, train/evaluate ngắn vài batch, predict, lưu/nạp checkpoint). Đây không phải huấn luyện đầy đủ; số liệu train/evaluate ngắn chỉ chứng minh luồng chạy, không dùng để đánh giá chất lượng mô hình.

| Mã | Module | TV | Code được kiểm thử | Trạng thái | Thời gian (s) |
|---|---|---|---|---|---|
| C01 | MLP MNIST | TV1 | `02_pytorch/MLP/mnist_mlp.py` | ĐẠT | 9 |
| C02 | MLP Function Approximation | TV1 | `02_pytorch/MLP/function_approximation.py` | ĐẠT | 9 |
| C03 | CNN MNIST | TV2 | `02_pytorch/CNN/mnist_cnn_*.py (+ mnist_cnn.ipynb)` | ĐẠT | 1 |
| C04 | CNN-LSTM MNIST | TV2 | `02_pytorch/CNN_LSTM/mnist_cnn_lstm_*.py (+ .ipynb)` | ĐẠT | 6 |
| C05 | Human Gender CNN | TV3 | `02_pytorch/CNN/gender_cnn.ipynb` | ĐẠT (dữ liệu giả lập) | 1 |
| C06 | Emotion Recognition CNN | TV3 | `02_pytorch/CNN/emotion_regression.ipynb` | ĐẠT | 16 |
| C07 | Training Utilities | TV3 | `(trong gender_cnn.ipynb, emotion_regression.ipynb)` | ĐẠT MỘT PHẦN | 1 |
| C08 | SegNet | TV4 | `02_pytorch/Segmentation/01-segnet-...-pytorch.ipynb` | ĐẠT | 4 |
| C09 | Object Detection | TV4 | `02_pytorch/Object_Detection/02-vehicle-...-training.ipynb` | ĐẠT MỘT PHẦN | 6 |

## Chi tiết từng bước

### C01 – MLP MNIST (TV1) – ĐẠT

Log: `04_tests/MLP/C01_integration.log`

| Bước | Kết quả | Chi tiết |
|---|---|---|
| không import Keras/TensorFlow | Đạt | quét 02_pytorch/MLP/ |
| chạy `python mnist_mlp.py --smoke` | Đạt | forward check: input (128, 28, 28) -> output (128, 10); Test accuracy: 0.355 |

### C02 – MLP Function Approximation (TV1) – ĐẠT

Log: `04_tests/MLP/C02_integration.log`

| Bước | Kết quả | Chi tiết |
|---|---|---|
| không import Keras/TensorFlow | Đạt | quét 02_pytorch/MLP/ |
| chạy `python function_approximation.py --smoke` | Đạt | forward check: input (5, 2) -> output (5, 1); A=100  train MSE=1.862707e-01  test MSE=1.893990e-01; A=200  train MSE=6.440729e-01  test MSE=6.494372e-01 |

### C03 – CNN MNIST (TV2) – ĐẠT

Log: `04_tests/CNN/C03_integration.log`

| Bước | Kết quả | Chi tiết |
|---|---|---|
| không import Keras/TensorFlow | Đạt | quét 02_pytorch/CNN/ |
| import mnist_cnn_model / _train / _predict | Đạt |  |
| đọc dữ liệu MNIST (get_loaders) | Đạt | train 60000 / test 10000, batch x(128, 1, 28, 28) y(128,), pixel [0, 1] |
| forward và shape output | Đạt | (4,1,28,28) -> (4, 10), params 1,817,610 |
| loss + backward + optimizer.step | Đạt | CrossEntropy=2.3021, 12/12 tensor tham số được cập nhật |
| train/evaluate ngắn (2048 ảnh train, 1024 ảnh test) | Đạt | train loss 2.3046 acc 0.092 / test loss 2.3054 acc 0.089 |
| predict + trích đặc trưng fc2/pool3 | Đạt | probs (12, 10) (tổng = 1), fc2 (3, 512), pool3-GAP (3, 256) |
| lưu checkpoint + load_model | Đạt | output trước/sau khi nạp lại trùng khớp |

### C04 – CNN-LSTM MNIST (TV2) – ĐẠT

Log: `04_tests/CNN_LSTM/C04_integration.log`

| Bước | Kết quả | Chi tiết |
|---|---|---|
| không import Keras/TensorFlow | Đạt | quét 02_pytorch/CNN_LSTM/ |
| import mnist_cnn_lstm_data / _model / _train / _predict | Đạt |  |
| tạo dataset chuỗi (create_datasets) | Đạt | train 60000 / test 10000, mẫu 0: 8 ảnh, x(8, 1, 28, 28), target 37 = tổng nhãn; độ dài chuỗi 1..8; đệm 0 |
| forward CNN -> LSTM và shape output | Đạt | (4, 8, 1, 28, 28) -> (4, 1); nhận cả (B,T,H,W,C); params 1,748,097 |
| loss (MAE) + backward + optimizer.step | Đạt | L1Loss=21.1483, 16/16 tensor tham số được cập nhật |
| train/evaluate ngắn (1024 chuỗi train, 512 chuỗi test) | Đạt | train MAE 20.183 / test MAE 20.366 |
| predict + lưu checkpoint + load_model | Đạt | predict (6,); output trước/sau khi nạp lại trùng khớp |

### C05 – Human Gender CNN (TV3) – ĐẠT (dữ liệu giả lập)

Log: `04_tests/CNN/C05_integration.log`

| Bước | Kết quả | Chi tiết |
|---|---|---|
| không import Keras/TensorFlow | Đạt | quét 02_pytorch/CNN/ |
| nạp class/hàm từ gender_cnn.ipynb | Đạt | bỏ qua import chỉ có trên Colab: from torchsummary import summary, import gdown, from google.colab import auth, from googleapiclient.discovery import build, from googleapiclient.http import MediaIoBaseDownload |
| dữ liệu | Ghi chú | dữ liệu giả lập: không có 4 file .npy gốc (Google Drive của giảng viên, notebook tải bằng Colab auth); tạo 256/128 ảnh ngẫu nhiên (N,64,64) + nhãn one-hot (N,2) đúng định dạng gốc |
| đọc dữ liệu (build_dataloaders, rot90, one-hot -> class index) | Đạt | batch x(32, 1, 64, 64) y(32,) torch.int64, num_classes=2, rot90(k=3) khớp np.rot90 gốc |
| forward và shape output | Đạt | (4,1,64,64) -> (4, 2), params 4,063,570 |
| loss + backward + optimizer.step | Đạt | CrossEntropy=0.6938, 31/34 tensor tham số được cập nhật |
| train_and_evaluate 2 epoch + checkpoint tốt nhất | Đạt | val acc 0.516, F1 0.340; checkpoint best_portrait_cnn.pt được ghi |
| nạp checkpoint + predict_random_test_image | Đạt | {'index': 44, 'true_label': 1, 'pred_label': 1, 'confidence': 0.5318551659584045} |

### C06 – Emotion Recognition CNN (TV3) – ĐẠT

Log: `04_tests/CNN/C06_integration.log`

| Bước | Kết quả | Chi tiết |
|---|---|---|
| không import Keras/TensorFlow | Đạt | quét 02_pytorch/CNN/ |
| nạp class/hàm từ emotion_regression.ipynb | Đạt |  |
| dữ liệu | Ghi chú | dữ liệu thật: 512 mẫu train + 256 mẫu validation đầu tiên của HuggingFace abhilash88/fer2013-enhanced (nguồn notebook đang dùng), tải dạng streaming |
| đọc dữ liệu (FER2013Dataset + transform) | Đạt | batch x(64, 1, 48, 48) y(64,), pixel [-1.00, 1.00] (Normalize 0.5/0.5), nhãn 0..6 |
| forward và shape output | Đạt | (4,1,48,48) -> (4, 7), params 19,028,287 |
| loss + backward + optimizer.step | Đạt | CrossEntropy=1.9516, 16/16 tensor tham số được cập nhật |
| fit_emo_cnn 2 epoch + checkpoint tốt nhất | Đạt | val acc 0.238, macro F1 0.055; checkpoint được ghi |
| predict_emotion trên 1 ảnh validation | Đạt | dự đoán 'happy', xác suất (1, 7) tổng = 1 |

### C07 – Training Utilities (TV3) – ĐẠT MỘT PHẦN

Log: `04_tests/CNN/C07_integration.log`

| Bước | Kết quả | Chi tiết |
|---|---|---|
| không import Keras/TensorFlow | Đạt | quét 02_pytorch/CNN/ |
| vị trí code | Ghi chú | không có file tiện ích riêng; tiện ích nằm trong gender_cnn.ipynb và emotion_regression.ipynb |
| dữ liệu | Ghi chú | dữ liệu giả lập: không có 4 file .npy gốc (Google Drive của giảng viên, notebook tải bằng Colab auth); tạo 128/64 ảnh ngẫu nhiên (N,64,64) + nhãn one-hot (N,2) đúng định dạng gốc |
| ModelCheckpoint: lưu checkpoint tốt nhất và nạp lại cho cùng kết quả | Đạt | lưu theo val accuracy (gốc: val_loss), best epoch 1, nạp lại cho cùng val acc 0.406; lr qua các epoch [0.00075, 0.000251, 1e-06] |
| Scheduler giảm learning rate | Đạt | Gender: CosineAnnealingLR, lr 7.50e-04 -> 1.00e-06 (đã chạy); Emotion: có ReduceLROnPlateau(mode=max, factor=0.5, patience=3) theo val F1 (gốc: ReduceLROnPlateau theo val_loss, factor 0.1, patience 5) |
| EarlyStopping | **Thiếu** | không có trong code PyTorch (gốc: EarlyStopping(monitor='val_loss', patience=5) ở cả 2 notebook Training Utilities) |
| TensorBoard | **Thiếu** | không có SummaryWriter/TensorBoard (gốc: TensorBoard(log_dir='./logs')) |
| Data augmentation | Ghi chú | Emotion dùng transforms RandomHorizontalFlip/Rotation/Affine (tương ứng ImageDataGenerator của notebook gốc) |

### C08 – SegNet (TV4) – ĐẠT

Log: `04_tests/Segmentation/C08_integration.log`

| Bước | Kết quả | Chi tiết |
|---|---|---|
| không import Keras/TensorFlow | Đạt | quét 02_pytorch/Segmentation/ |
| đường dẫn dữ liệu depth_hand | Đạt | 03_data/depth_hand/data/segnet (notebook gốc trỏ /kaggle/input/..., bộ test thay ROOT) |
| nạp class/hàm từ notebook SegNet | Đạt |  |
| ghép cặp ảnh depth - mask | Đạt | train 2450 cặp, test 1050 cặp |
| đọc batch, mã hóa mask | Đạt | x(8, 1, 96, 96) [0, 255], mask(8, 96, 96) giá trị [0, 1, 2, 3, 4, 5, 6], pixel bỏ qua 0.00% |
| forward và spatial shape output = mask | Đạt | (8, 1, 96, 96) -> (8, 7, 96, 96), params 29,442,325 |
| loss + backward + step, train/evaluate ngắn (64 + 64 ảnh) qua run_epoch của notebook | Đạt | 1 bước: loss 2.3152, 83/104 tensor cập nhật; train loss 1.7462 pixel acc 0.378 / test loss 1.8595 pixel acc 0.052 |
| atomic_save_checkpoint + nạp lại | Đạt | 112 MB, output trước/sau khi nạp lại trùng khớp |

### C09 – Object Detection (TV4) – ĐẠT MỘT PHẦN

Log: `04_tests/Object_Detection/C09_integration.log`

| Bước | Kết quả | Chi tiết |
|---|---|---|
| không import Keras/TensorFlow | Đạt | quét 02_pytorch/Object_Detection/ |
| đường dẫn dữ liệu car_data | Đạt | 03_data/car_data/data/obj_detection (notebook gốc trỏ /kaggle/input/..., bộ test thay ROOT) |
| nạp class/hàm từ notebook detection | Đạt |  |
| liệt kê ảnh và chia train/test (theo cell 2 của notebook) | Đạt | vehicles 8792, non-vehicles 8968; train 12432 / test 5328 |
| đọc batch, nhãn +1/-1 | Đạt | x(128, 3, 64, 64) [-1.00, 1.00] (x/127.5 - 1 như Lambda gốc), y(128,) giá trị [-1.0, 1.0] |
| forward và shape output | Đạt | (4,3,64,64) -> (4,) trong [-1, 1] (tanh), params 83,367 |
| loss (MSE) + backward + step, train/evaluate ngắn qua run_epoch của notebook | Đạt | 1 bước: MSE 0.9888; train MSE 0.9278 acc 0.560 / test MSE 0.8404 acc 0.732 (1024 ảnh mỗi tập) |
| nạp checkpoint bàn giao vehicle_cnn_best.zip, đánh giá trên toàn bộ tập test | Đạt | file .zip thực chất là checkpoint torch.save (.pth); epoch 5, best_val_loss 0.05433; chạy lại trên 5328 ảnh test: MSE 0.05433, patch accuracy 0.9835 |
| chạy mô hình fully-convolutional trên ảnh lớn test.jpg (heatmap) | Đạt | ảnh (720, 1280) -> heatmap (83, 153), 85 ô > 0.99 (ngưỡng của notebook gốc) |
| định vị xe trên test.jpg (heatmap -> vẽ khung) | **Thiếu** | notebook gốc có get_conv(input_shape=(None,None,3)) + locate() vẽ bounding box; bản PyTorch bàn giao chỉ có phần huấn luyện bộ phân loại patch, phần định vị nhắc tới 'Notebook 03' nhưng không có trong thư mục |

