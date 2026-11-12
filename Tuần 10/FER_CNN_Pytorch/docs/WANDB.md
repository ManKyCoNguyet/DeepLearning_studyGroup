# W&B experiment tracking guide

1. Cài `wandb` theo `requirements.txt`.
2. Đăng nhập bằng `wandb login` hoặc đặt biến môi trường `WANDB_API_KEY`. Không ghi key vào source code, YAML hoặc Git.
3. Dùng project `fer2013-cnn-homework`.
4. Run name theo mẫu `EXPxx_<model>_<purpose>_seed<seed>`.
5. Mỗi run phải log config (model, seed, batch size, optimizer, learning rate, weight decay, augmentation, epoch budget), train/validation loss và accuracy theo epoch, best epoch, best val loss.
6. Khi đánh giá cuối, log test accuracy, macro precision/recall/F1 và lưu confusion matrix/filter images như artifact hoặc file đính kèm.
7. CSV tại `logs/experiments/` là bản sao để đối chiếu; W&B run URL được ghi vào sheet `07_NHAT_KY`.
8. Nếu không có mạng: `WANDB_MODE=offline`; đồng bộ sau bằng `wandb sync <offline-run-folder>`. Nếu cần chạy không dùng W&B, đặt `use_wandb: false` trong cấu hình.
