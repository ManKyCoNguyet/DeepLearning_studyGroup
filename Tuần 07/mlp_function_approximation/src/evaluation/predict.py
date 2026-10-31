"""Dự đoán, nạp checkpoint và lưu prediction CSV (task M03).

Contract bàn giao:
    predict(model, x)        -> np.ndarray shape (N, 1)
    evaluate(model, loader)  -> dict mse, mae, rmse   (định nghĩa ở metrics.py, re-export ở đây)

Checkpoint hỗ trợ hai dạng: dict của ``train_one_run`` (có 'model_state_dict', 'model_config')
hoặc ``state_dict`` thuần.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.evaluation.metrics import compute_metrics, evaluate  # noqa: F401  (re-export evaluate)

__all__ = [
    "predict",
    "predict_loader",
    "predict_grid",
    "save_predictions_csv",
    "load_model_from_checkpoint",
    "evaluate_checkpoint",
    "evaluate",
]

_MODEL_KEYS = ("input_dim", "hidden_dims", "output_dim", "activation")


def _model_device(model: nn.Module, device) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@torch.no_grad()
def predict(model: nn.Module, x, device=None, batch_size: int = 4096) -> np.ndarray:
    """Dự đoán ŷ cho x (N, input_dim) (mảng hoặc tensor). Trả về float32 (N, 1).

    Chạy ở chế độ eval + no_grad, xong khôi phục chế độ train/eval ban đầu của model.
    """
    x_t = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    if x_t.dim() != 2 or len(x_t) == 0:
        raise ValueError(f"x phải có shape (N, input_dim) với N >= 1, nhận {tuple(x_t.shape)}.")

    dev = _model_device(model, device)
    was_training = model.training
    model.to(dev).eval()
    try:
        outs = [model(x_t[i : i + batch_size].to(dev)).cpu() for i in range(0, len(x_t), batch_size)]
    finally:
        model.train(was_training)
    return torch.cat(outs).numpy().astype(np.float32).reshape(len(x_t), -1)


@torch.no_grad()
def predict_loader(
    model: nn.Module, loader, device=None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chạy model trên DataLoader, trả về (x, y_true, y_pred) với y_* shape (N, 1)."""
    dev = _model_device(model, device)
    was_training = model.training
    model.to(dev).eval()
    xs, ys, ps = [], [], []
    try:
        for x, y in loader:
            ps.append(model(x.to(dev)).cpu())
            xs.append(x.cpu())
            ys.append(y.cpu().reshape(y.shape[0], -1))
    finally:
        model.train(was_training)
    if not xs:
        raise ValueError("loader rỗng.")
    cat = lambda parts: torch.cat(parts).numpy().astype(np.float32)  # noqa: E731
    return cat(xs), cat(ys), cat(ps)


def predict_grid(
    model: nn.Module,
    x1_range=(-2.0, 2.0),
    x2_range=(-4.0, 4.0),
    n: int = 50,
    device=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dự đoán trên lưới n×n để vẽ bề mặt xấp xỉ. Trả về (X1, X2, Z), mỗi mảng shape (n, n).

    Dùng được trực tiếp với ``ax.plot_surface(X1, X2, Z)``.
    """
    X1, X2 = np.meshgrid(np.linspace(*x1_range, n), np.linspace(*x2_range, n))
    pts = np.column_stack([X1.ravel(), X2.ravel()])
    Z = predict(model, pts, device).reshape(X1.shape)
    return X1, X2, Z


def save_predictions_csv(path: str, x, y_true, y_pred) -> None:
    """Ghi prediction CSV với cột x1, x2, y (thật), y_pred, error (= y_pred - y)."""
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if not (len(x) == len(t) == len(p)):
        raise ValueError("x, y_true, y_pred phải cùng số mẫu.")
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fmt = lambda v: f"{v:.8g}"  # noqa: E731
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x1", "x2", "y", "y_pred", "error"])
        for xi, ti, pi in zip(x, t, p):
            writer.writerow([fmt(xi[0]), fmt(xi[1]), fmt(ti), fmt(pi), fmt(pi - ti)])


def load_model_from_checkpoint(
    path: str,
    model: Optional[nn.Module] = None,
    model_config: Optional[Dict] = None,
    device="cpu",
) -> nn.Module:
    """Nạp trọng số từ checkpoint và trả về model ở chế độ eval.

    - Truyền ``model`` đã dựng đúng kiến trúc: chỉ nạp trọng số.
    - Không truyền ``model``: dựng ``MLP`` từ ``model_config`` (hoặc từ 'model_config' lưu trong
      checkpoint; có khi model dùng ``get_config()``). Nếu không có cấu hình nào, báo lỗi rõ ràng.
    """
    ckpt = torch.load(path, map_location=device)
    wrapped = isinstance(ckpt, dict) and "model_state_dict" in ckpt
    state = ckpt["model_state_dict"] if wrapped else ckpt

    if model is None:
        cfg = model_config or (ckpt.get("model_config") if wrapped else None)
        if not cfg:
            raise ValueError(
                "Checkpoint không kèm cấu hình model. Hãy truyền model=... đã dựng đúng "
                "kiến trúc, hoặc model_config={'hidden_dims': ..., 'activation': ...}."
            )
        from src.models.mlp import MLP  # import trễ để metrics/predict không phụ thuộc cứng

        model = MLP(**{k: cfg[k] for k in _MODEL_KEYS if k in cfg})

    model.load_state_dict(state)
    return model.to(device).eval()


def evaluate_checkpoint(
    path: str,
    loader,
    model: Optional[nn.Module] = None,
    model_config: Optional[Dict] = None,
    device="cpu",
    save_csv: Optional[str] = None,
) -> Dict[str, float]:
    """Nạp checkpoint rồi đánh giá trên ``loader``; trả về dict mse, mae, rmse."""
    m = load_model_from_checkpoint(path, model, model_config, device)
    return evaluate(m, loader, device, save_csv)
