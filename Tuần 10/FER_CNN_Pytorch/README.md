# Facial Emotion Recognition with CNN (PyTorch)

## 1. Mục tiêu
Xây dựng hệ thống phân loại cảm xúc khuôn mặt trên FER2013 bằng PyTorch, so sánh nhiều kiến trúc CNN và nhiều cấu hình huấn luyện, đánh giá trên PublicTest/PrivateTest, trực quan hóa convolution filters ở tầng tích chập cuối.

## 2. Dữ liệu và quy ước nhãn
- Dataset: FER2013 (Kaggle Facial Expression Recognition Challenge).
- Ảnh: grayscale, 48x48.
- 7 lớp, quy ước nhãn FER2013 chính thức dùng trong bài:
  `0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Sad, 5 Surprise, 6 Neutral`.
- FER2013 CSV có cột `emotion`, `pixels`, `Usage`; `Usage` thường gồm `Training`, `PublicTest`, `PrivateTest`.
- Không đưa dữ liệu gốc có bản quyền/giới hạn phân phối vào ZIP. Tải từ nguồn Kaggle được giảng viên/tài khoản nhóm cấp và đặt tại `data/raw/fer2013.csv`.
- Lưu ý: báo cáo mẫu demo có dùng LabelEncoder theo thứ tự chữ cái (Neutral đứng trước Sad/Surprise), khác mapping FER2013 ở slide. Không dùng LabelEncoder tự động trong pipeline này; giữ nguyên nhãn số FER2013.

## 3. Cài đặt
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Chuẩn bị dữ liệu
```bash
python scripts/prepare_data.py --input data/raw/fer2013.csv --output data/processed
```
Script kiểm tra schema, số lượng mẫu, nhãn, Usage và xuất manifest CSV; không thay đổi split gốc.

## 5. Chạy baseline
```bash
python scripts/train.py --config configs/base.yaml --model small
```

## 6. Chạy ma trận thí nghiệm
```bash
python scripts/run_experiments.py --config configs/experiments.yaml
```
Mỗi run cần có tên rõ ràng, seed, cấu hình, metrics, checkpoint và log CSV. W&B là nơi lưu lịch sử run chính thức; CSV là bản sao phục vụ kiểm tra/offline.

## 7. Đánh giá và trực quan hóa
```bash
python scripts/evaluate.py --config configs/base.yaml --checkpoint checkpoints/EXP01_small_baseline_best.pt
python scripts/visualize_filters.py --config configs/base.yaml --checkpoint checkpoints/EXP01_small_baseline_best.pt
```

## 8. Quy tắc bàn giao
- Mọi thay đổi giao diện hàm phải cập nhật README và báo TV4 trước khi merge.
- Không commit dataset gốc, môi trường ảo, cache hoặc file checkpoint lớn nếu repo không cho phép.
- Mỗi thành viên tạo branch riêng, đặt tên file có module/model rõ ràng.
- Code freeze: 24/11/2026. Hoàn tất các phần nội dung và kết quả được phân công: 28/11/2026.

## 9. W&B
- Project: `fer2013-cnn-homework`
- Entity: tài khoản/nhóm được thống nhất.
- Run name: `EXPxx_<model>_<purpose>_seed<seed>`.
- Log tối thiểu: train_loss, train_accuracy, val_loss, val_accuracy, learning_rate, epoch, test_accuracy, macro_f1, confusion_matrix (artifact/ảnh), config và checkpoint tốt nhất.
- Không ghi API key vào code hoặc commit. Dùng `wandb login` hoặc biến môi trường `WANDB_API_KEY`.
