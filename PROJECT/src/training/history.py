
"""T03 - Schema CSV lịch sử huấn luyện dùng chung (một dòng mỗi epoch). Owner: Tiến.

Ví dụ:
    export_history_csv(rows, "experiments/detr/rq1/detr_rq1_fold1_seed42/training_history.csv")

Cột theo API_CONTRACTS mục 5. Metric chưa có ghi "NA", không ghi 0.
"""
import csv
from pathlib import Path

HISTORY_FIELDS = [
    "experiment_id", "epoch", "train_loss", "val_loss", "val_map_50",
    "val_map_50_95", "val_precision", "val_recall", "learning_rate",
    "epoch_time_sec", "cumulative_time_sec", "seed", "fold", "model",
]


def export_history_csv(rows, output_path):
    """Ghi toàn bộ lịch sử (ghi đè file mỗi lần gọi); cột thiếu hoặc None -> "NA"."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "NA" if row.get(k) is None else row[k] for k in HISTORY_FIELDS})
    return output_path
