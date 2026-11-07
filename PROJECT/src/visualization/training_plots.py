"""Vẽ learning curve (đường học) từ lịch sử huấn luyện.

Ví dụ:
    plot_history(history_df, "reports/figures/yolov3_learning_curve.png")
"""
from pathlib import Path
import matplotlib.pyplot as plt

def plot_history(history, output_path: str) -> None:
    """Vẽ loss huấn luyện và validation theo epoch.

    Args:
        history: DataFrame hoặc dữ liệu có các cột train_loss, val_loss.
        output_path: Nơi lưu hình.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    if "train_loss" in history:
        ax.plot(history["train_loss"], label="Train loss")
    if "val_loss" in history:
        ax.plot(history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Đường học của mô hình")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
