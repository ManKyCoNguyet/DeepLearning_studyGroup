"""Đánh giá mô hình và thu thập dự đoán."""
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from src.utils.metrics import classification_metrics

def evaluate_model(model, loader, device, class_names):
    """Trả về metrics, nhãn thật/dự đoán, confusion matrix và report."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            y_pred.extend(logits.argmax(1).cpu().numpy().tolist())
            y_true.extend(labels.numpy().tolist())
    metrics = classification_metrics(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0, output_dict=True
    )
    return metrics, np.asarray(y_true), np.asarray(y_pred), cm, report
