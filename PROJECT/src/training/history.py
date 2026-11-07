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

import csv
from pathlib import Path

HISTORY_FIELDS = [
    "experiment_id", "epoch", "train_loss", "val_loss", "val_map_50",
    "val_map_50_95", "val_precision", "val_recall", "learning_rate",
    "epoch_time_sec", "cumulative_time_sec", "seed", "fold", "model",
]

def export_history_csv(rows, output_path):
    """Write canonical epoch history rows; absent metrics are stored as NA."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "NA") for key in HISTORY_FIELDS})
    return output_path
