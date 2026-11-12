"""Các biểu đồ đánh giá FER2013 và trực quan hóa convolution filters."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay

def save_confusion_matrix(cm, class_names, output_path):
    """Lưu confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

def visualize_last_conv_filters(model, output_path, max_filters=64):
    """Hiển thị kernel của lớp Conv2d cuối cùng (không phải feature maps)."""
    conv_layers = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    if not conv_layers:
        raise ValueError("Mô hình không có Conv2d")
    weights = conv_layers[-1].weight.detach().cpu()
    # Với kernel nhiều kênh đầu vào, lấy trung bình trị tuyệt đối theo input channel.
    kernels = weights.abs().mean(dim=1)
    count = min(max_filters, kernels.shape[0])
    cols = 8
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 1.6 * rows))
    axes = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < count:
            ax.imshow(kernels[i], cmap="gray")
            ax.set_title(f"Filter {i}", fontsize=8)
    fig.suptitle("Last convolution layer – learned kernels")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

def save_prediction_examples(dataset, y_true, y_pred, output_path, limit=32):
    """Lưu ví dụ dự đoán sai/đúng; dataset trả ảnh tensor và nhãn."""
    wrong = np.where(y_true != y_pred)[0][:limit // 2]
    right = np.where(y_true == y_pred)[0][:limit - len(wrong)]
    indices = np.concatenate([wrong, right])
    if len(indices) == 0:
        return
    cols = 8
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, idx in zip(axes, indices):
        image, label = dataset[int(idx)]
        ax.imshow(image.squeeze().numpy(), cmap="gray")
        ax.set_title(f"T:{y_true[idx]} P:{y_pred[idx]}", fontsize=8)
        ax.axis("off")
    for ax in axes[len(indices):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
