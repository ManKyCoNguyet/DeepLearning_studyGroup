"""Metric đánh giá hồi quy (task M03): MSE, MAE, RMSE và ``evaluate``.

Contract bàn giao:
    evaluate(model, loader) -> {"mse": float, "mae": float, "rmse": float}

Lưu ý: test chỉ dùng để đánh giá cuối cùng sau khi đã chọn cấu hình bằng validation.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

__all__ = ["mse", "mae", "rmse", "compute_metrics", "evaluate"]


def _to_1d(a, name: str) -> np.ndarray:
    """Chuyển tensor/mảng/list thành vector float64 1 chiều.

    Làm phẳng cả hai phía để y (N,) và y_pred (N,1) không bị broadcast thành (N,N).
    """
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    arr = np.asarray(a, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} rỗng.")
    return arr


def _pair(y_true, y_pred):
    t, p = _to_1d(y_true, "y_true"), _to_1d(y_pred, "y_pred")
    if t.size != p.size:
        raise ValueError(f"y_true và y_pred khác số phần tử: {t.size} vs {p.size}.")
    return t, p


def mse(y_true, y_pred) -> float:
    """Mean squared error: trung bình của (y - y_hat)^2."""
    t, p = _pair(y_true, y_pred)
    return float(np.mean((t - p) ** 2))


def mae(y_true, y_pred) -> float:
    """Mean absolute error: trung bình của |y - y_hat|."""
    t, p = _pair(y_true, y_pred)
    return float(np.mean(np.abs(t - p)))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error = sqrt(MSE), cùng đơn vị với y."""
    return float(np.sqrt(mse(y_true, y_pred)))


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    """Trả về dict {'mse', 'mae', 'rmse'} từ nhãn thật và dự đoán."""
    return {
        "mse": mse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
    }


def evaluate(
    model,
    loader,
    device: Optional[torch.device] = None,
    save_csv: Optional[str] = None,
) -> Dict[str, float]:
    """Dự đoán trên ``loader`` rồi tính MSE/MAE/RMSE.

    Args:
        model: MLP đã huấn luyện (tự chuyển sang eval, xong trả lại chế độ cũ).
        loader: DataLoader trả (x, y) với x (N,2), y (N,) hoặc (N,1).
        device: mặc định dùng thiết bị hiện tại của model.
        save_csv: nếu truyền đường dẫn, ghi thêm file prediction CSV (x1,x2,y,y_pred,error).
    """
    from src.evaluation.predict import predict_loader, save_predictions_csv  # tránh import vòng

    x, y_true, y_pred = predict_loader(model, loader, device)
    if save_csv:
        save_predictions_csv(save_csv, x, y_true, y_pred)
    return compute_metrics(y_true, y_pred)
