"""Schema (cấu trúc cột) CSV dùng chung để lưu lịch sử huấn luyện.

Ví dụ:
    import csv
    with open("training_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()

Dùng chung tên cột giúp so sánh learning curve giữa các mô hình.
"""
HISTORY_FIELDS = [
    "experiment_id", "model", "experiment_type", "fold", "seed", "epoch",
    "train_loss", "val_loss", "val_map_50", "val_map_50_95", "learning_rate",
    "elapsed_seconds",
]
