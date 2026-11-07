# Pool Drowning Detection – Deep Learning Course Project

## Mục tiêu
So sánh SSD300 (baseline), Faster R-CNN, YOLOv3 và DETR cho bài toán phát hiện người bơi/đuối nước; thực hiện 3-Fold Group Cross Validation trên Development Set và đánh giá Test độc lập ở giai đoạn cuối. RQ2 thực hiện ablation trên mô hình được lựa chọn từ RQ1.

## Quy tắc không được vi phạm
1. **Chia theo video gốc, không chia ngẫu nhiên theo frame/ảnh.** Mọi frame từ cùng một video phải nằm trong cùng một partition.
2. Tách Test theo `video_id` trước. Chỉ dùng Development để tạo 3 folds.
3. Không dùng Test để tuning, chọn checkpoint, chọn threshold, chọn model hoặc quyết định ablation.
4. Dùng COCO JSON làm annotation contract nội bộ; adapter riêng chuyển đổi khi model cần định dạng khác.
5. Mọi lần chạy (kể cả debug, lỗi, Optuna) phải có Experiment ID và được ghi vào sổ thí nghiệm; run huấn luyện phải log W&B.
6. Không ghi đè checkpoint/log của lần chạy khác. Mỗi run có thư mục riêng.
7. Không tự ý đổi tên field, tên cột, API dùng chung hoặc cấu trúc output đã thống nhất.

## Trạng thái dữ liệu
Dataset được mô tả trong đề cương là khoảng 2.000 ảnh. Hiện nhóm mới xác nhận đã tải dữ liệu nhưng chưa kiểm tra annotation. Vì vậy, **không giả định** đã có `video_id`, annotation đúng chuẩn hoặc mapping nguồn video. Nghi phải audit và lập `video_id` đáng tin cậy trước khi split. Nếu không truy xuất được video gốc, phải lập bảng mapping có bằng chứng/nguồn; không suy đoán từ tên file.

## Cài đặt
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Cấu trúc
Xem README trong từng thư mục. Dữ liệu, checkpoint và W&B credentials không commit lên Git.

## Baseline nhanh và Optuna
Baseline trong repo là **fast smoke baseline**, không phải cấu hình để đạt độ chính xác cao: dùng pretrained weights, chạy 3 epochs và tối đa 30 training batches để kiểm tra pipeline nhanh. Không dùng metric baseline này để xếp hạng mô hình hoặc làm kết quả cuối. Sau khi pipeline ổn định, dùng Optuna TPE (tối đa 20 trials/120 phút, mỗi trial tối đa 15 epochs, early stopping và MedianPruner) để tìm siêu tham số trên Development. Trial tốt nhất phải được xác nhận qua đủ 3-fold group-aware CV trước khi ghi vào `configs/selected/*_best.yaml`. Test tuyệt đối không tham gia tuning.

## Mapping phụ trách mô hình
- Phương: YOLOv3
- Tiến: DETR
- Danh: SSD300
- Nghi: Faster R-CNN và dữ liệu/metadata


## Quy trình chạy tổng quát (sẽ hoàn thiện sau khi audit dataset)
1. Audit raw data và metadata video.
2. Chuẩn hóa annotation về COCO JSON.
3. Tạo video-grouped Test split và 3-fold Development manifest.
4. Chạy EDA và kiểm tra chất lượng split.
5. Chạy Optuna trong ngân sách đã duyệt, chỉ trên Development.
6. Chạy RQ1 trên 4 model cùng split và quy tắc đánh giá.
7. Chọn model từ kết quả Development; chạy RQ2 ablation.
8. Đánh giá Test cuối cùng theo protocol khóa trước.
9. Tổng hợp metrics, phân tích lỗi, báo cáo và demo (nếu đủ thời gian).

## Tài liệu giao việc
- `PROJECT_ASSIGNMENT.xlsx`: mục tiêu, phân công, tiến độ, tiểu luận, slide, cấu trúc thư mục, dashboard, bàn giao, rủi ro, danh mục.
- `PROJECT_EXPERIMENT_LOG.xlsx`: sổ thí nghiệm chung và lịch sử theo epoch.


## Developer onboarding (mandatory)
1. Read `docs/API_CONTRACTS.md` and `docs/HANDOFF_MATRIX.md`.
2. Find your task in workbook sheet `3. CHI TIẾT TASK`; every required function
   is mapped to an exact Python file, owner, and consumer.
3. Use model-qualified files: `ssd300_*`, `faster_rcnn_*`, `yolov3_*`,
   `detr_*`. Do not add generic model-owned filenames.
4. Do not change a shared contract without approval from its owner and consumers.
5. Before handing off, run the relevant tests and include a minimal usage example.
