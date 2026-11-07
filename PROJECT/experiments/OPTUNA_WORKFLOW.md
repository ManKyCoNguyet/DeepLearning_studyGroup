# Quy trình Optuna dùng chung

## Trình tự
1. Chạy `configs/baselines/<model>.yaml` để smoke test (3 epochs, tối đa 30 train batches).
2. Kiểm tra loss/metric có được ghi, checkpoint có lưu, evaluator chạy và W&B có run.
3. Đọc `configs/searches/<model>_search.yaml`; tạo Optuna Study với TPE sampler và MedianPruner.
4. Mỗi trial đề xuất learning rate, weight decay, batch size và optimizer trong phạm vi model hỗ trợ. Tạo config snapshot riêng cho trial.
5. Train tối đa 15 epochs trên Development fold 1; report `val_map_50_95` sau mỗi epoch để Optuna pruning.
6. Lưu trial params, value, trạng thái COMPLETE/PRUNED/FAIL, thời gian, fold, seed, W&B URL và checkpoint.
7. Chọn trial tốt nhất theo validation; xác nhận lại qua fold 1, 2, 3 của Development với cùng protocol.
8. Lưu mean ± std và cập nhật `configs/selected/<model>_best.yaml`.

## Hợp đồng triển khai cho người viết runner
- Objective phải trả về một số thực `val_map_50_95` (maximize).
- Sau mỗi epoch gọi `trial.report(metric, epoch)` và kiểm tra `trial.should_prune()`.
- Không đưa Test loader vào objective.
- Không dùng `max_train_batches` của baseline trong trial Optuna.
- Dùng storage bền vững (SQLite hoặc tương đương) để có thể tiếp tục study; tên study phải gồm model và phiên bản.
- Nếu batch size gây OOM, đánh dấu trial FAIL, ghi log và cân nhắc thu hẹp choices; không âm thầm đổi batch size.

Lưu ý: YAML mô tả search space và ngân sách; cần tích hợp objective này với trainer/evaluator thực tế của từng model trước khi chạy.
