# Cấu hình thực nghiệm

## Vai trò từng nhóm cấu hình
- `common/default.yaml`: đường dẫn dữ liệu, class mapping, quy ước metric, seed và W&B. Đây là thiết lập chung, không phải không gian tối ưu.
- `baselines/`: **fast smoke baseline** (baseline chạy nhanh). Mục đích là kiểm tra pipeline, khả năng forward/train/evaluate, lưu checkpoint và log; không nhằm đạt độ chính xác cao. Mỗi file giới hạn 3 epochs và tối đa 30 training batches, dùng pretrained weights và batch size khởi đầu phù hợp tương đối với từng kiến trúc.
- `searches/`: cấu hình Optuna. Sau khi smoke baseline chạy được, Optuna TPE là công cụ tìm kiếm siêu tham số chính. Mỗi trial tối đa 15 epochs, early stopping patience 4, có pruning và giới hạn 20 trials/120 phút.
- `selected/`: chỉ điền sau khi Optuna hoàn tất và ứng viên đã được xác nhận bằng 3-fold group-aware CV trên Development.

## Quy trình khuyến nghị
1. Chạy fast smoke baseline trên Development fold 1: 3 epochs, tối đa 30 training batches. Ghi thời gian, tài nguyên, lỗi và metric tham khảo. Kết quả này **không dùng để xếp hạng cuối cùng**.
2. Xác nhận pipeline chạy ổn định và dataset/split hợp lệ.
3. Chạy Optuna TPE trên Development fold 1; objective mặc định `val_map_50_95`, tối đa 20 trials hoặc 120 phút. MedianPruner dừng sớm trial kém triển vọng.
4. Lấy trial tốt nhất và xác nhận qua đủ 3 folds group-aware của Development. Ghi mean ± std, thời gian và W&B run.
5. Cập nhật `selected/*_best.yaml`; chỉ sau đó mới đánh giá Test theo protocol khóa trước.

## Nguyên tắc
- Không dùng Test để tuning/chọn cấu hình.
- Mọi frame của cùng `video_id` phải ở cùng partition/fold.
- Batch size có thể khác nhau giữa kiến trúc vì giới hạn bộ nhớ; ghi rõ OOM/trial lỗi.
- Không thay đổi đồng thời nhiều điều kiện ngoài các tham số được Optuna đề xuất.
- Mỗi trial phải lưu Experiment ID, config snapshot, fold, seed, W&B URL, metric, thời gian, trạng thái và checkpoint tốt nhất.
- `max_train_batches` chỉ áp dụng cho smoke baseline; **không dùng giới hạn này cho Optuna hoặc kết quả RQ1 cuối**.
