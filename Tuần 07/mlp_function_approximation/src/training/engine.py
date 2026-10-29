"""Các khối cơ bản cho huấn luyện MLP hồi quy (task M02): seed, device, optimizer,
một epoch train, đánh giá loss và early stopping.

Quy ước: loss luôn là MSE trung bình theo mẫu (không phải tổng theo batch), nên so sánh
được giữa các batch_size và giữa tập train/validation.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    """Đặt seed cho random, numpy và torch để chạy lại được."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: Optional[str] = None) -> torch.device:
    """Chọn thiết bị. prefer: None/'cpu' -> CPU; 'cuda' hoặc 'auto' -> GPU nếu có, không thì CPU.

    Mặc định CPU vì đề không yêu cầu GPU.
    """
    if prefer in ("cuda", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """Tạo optimizer Adam hoặc SGD từ config (optimizer, lr, weight_decay, momentum)."""
    name = str(config.get("optimizer", "adam")).lower()
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(config.get("momentum", 0.9)),
            weight_decay=weight_decay,
        )
    raise ValueError(f"optimizer '{name}' không hỗ trợ. Chọn 'adam' hoặc 'sgd'.")


def _to_device(x: torch.Tensor, y: torch.Tensor, device: torch.device):
    """Đưa batch lên device; ép y về (N,1) để MSELoss không broadcast sai."""
    x = x.to(device)
    y = y.to(device)
    if y.dim() == 1:
        y = y.unsqueeze(1)
    return x, y


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Huấn luyện 1 epoch, trả về MSE trung bình theo mẫu (tính trong lúc train)."""
    model.train()
    total_loss, total_n = 0.0, 0
    for x, y in loader:
        x, y = _to_device(x, y, device)

        pred = model(x)                 
        loss = loss_fn(pred, y)        
        optimizer.zero_grad()           
        loss.backward()                 
        optimizer.step()               

        n = x.shape[0]
        total_loss += loss.item() * n
        total_n += n
    return total_loss / max(total_n, 1)


@torch.no_grad()
def evaluate_loss(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device
) -> float:
    """Tính MSE trung bình theo mẫu ở chế độ eval, không tính gradient."""
    model.eval()
    total_loss, total_n = 0.0, 0
    for x, y in loader:
        x, y = _to_device(x, y, device)
        loss = loss_fn(model(x), y)
        n = x.shape[0]
        total_loss += loss.item() * n
        total_n += n
    return total_loss / max(total_n, 1)


class EarlyStopping:
    """Dừng khi val loss không cải thiện quá ``min_delta`` trong ``patience`` epoch liên tiếp.

    patience=None hoặc 0 nghĩa là tắt early stopping. ``step`` trả về True nếu val loss
    vừa cải thiện (để caller lưu checkpoint tốt nhất).
    """

    def __init__(self, patience: Optional[int] = None, min_delta: float = 0.0) -> None:
        self.patience = int(patience) if patience else 0
        self.min_delta = float(min_delta)
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, val_loss: float) -> bool:
        improved = val_loss < self.best - self.min_delta
        if improved:
            self.best = val_loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.patience > 0 and self.bad_epochs >= self.patience
