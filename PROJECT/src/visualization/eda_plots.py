"""Hàm vẽ biểu đồ EDA cho dữ liệu phát hiện đuối nước.

Ví dụ:
    save_class_distribution(counts, "reports/figures/eda/class_distribution.png")

EDA (Exploratory Data Analysis - phân tích khám phá dữ liệu) giúp kiểm tra
phân bố lớp, số ảnh theo video và chất lượng bounding box trước khi huấn luyện.
"""
from pathlib import Path
import matplotlib.pyplot as plt

def save_class_distribution(class_counts: dict[str, int], output_path: str) -> None:
    """Vẽ và lưu biểu đồ số lượng mẫu theo lớp."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(list(class_counts.keys()), list(class_counts.values()))
    ax.set_title("Phân bố số lượng mẫu theo lớp")
    ax.set_xlabel("Lớp")
    ax.set_ylabel("Số lượng")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def save_histogram(values, title: str, xlabel: str, output_path: str) -> None:
    """Vẽ histogram (biểu đồ tần suất) cho một biến số."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(values, bins=30)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Tần suất")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
