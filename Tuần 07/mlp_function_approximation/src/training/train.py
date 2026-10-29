"""Huấn luyện một lần chạy (task M02): ``train_one_run``.

Bàn giao cho TV3 (runner A/B/C):
    model, history = train_one_run(model, train_loader, val_loader, config, device)

- Chỉ dùng train và validation. Test KHÔNG xuất hiện ở đây; test chỉ đánh giá sau cùng (M03).
- Checkpoint tốt nhất được chọn theo validation loss.
- ``history`` là list[dict], mỗi epoch một dict: epoch, train_loss, val_loss, duration, is_best.
"""

from __future__ import annotations

import copy
import csv
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.training.engine import (
    EarlyStopping,
    build_optimizer,
    evaluate_loss,
    get_device,
    train_one_epoch,
)

DEFAULT_CONFIG: Dict = {
    "epochs": 200,
    "optimizer": "adam",      
    "lr": 1e-3,
    "weight_decay": 0.0,
    "momentum": 0.9,          
    "patience": None,         
    "min_delta": 0.0,
    "checkpoint_path": None,  
    "verbose": False,
    "log_every": 10,
}

HISTORY_FIELDS = ["epoch", "train_loss", "val_loss", "duration", "is_best"]


def make_dataloader(
    x, y, batch_size: int = 32, shuffle: bool = False, seed: Optional[int] = None
) -> DataLoader:
    """Tạo DataLoader từ mảng/tensor x (N,2), y (N,) hoặc (N,1). Dữ liệu ép về float32.

    Với shuffle=True nên truyền ``seed`` để thứ tự batch tái lập được.
    """
    x_t = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    y_t = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    if y_t.dim() == 1:
        y_t = y_t.unsqueeze(1)
    if len(x_t) != len(y_t):
        raise ValueError(f"x và y khác số mẫu: {len(x_t)} vs {len(y_t)}.")
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=shuffle, generator=generator
    )


def _save_checkpoint(path: str, model: nn.Module, epoch: int, val_loss: float, config: dict) -> None:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    get_cfg = getattr(model, "get_config", None)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": get_cfg() if callable(get_cfg) else None,
            "epoch": epoch,
            "val_loss": val_loss,
            "train_config": {k: v for k, v in config.items()},
        },
        path,
    )


def train_one_run(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Optional[dict] = None,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, List[dict]]:
    """Huấn luyện ``model`` và trả về (model với trọng số tốt nhất theo val loss, history).

    config: xem ``DEFAULT_CONFIG`` (epochs, optimizer, lr, patience, checkpoint_path, ...).
    Model và DataLoader nên được tạo/seed bởi caller (runner) trước khi gọi hàm này.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    epochs = int(cfg["epochs"])
    if epochs < 1:
        raise ValueError("epochs phải >= 1.")
    device = device if device is not None else get_device()

    model.to(device)
    loss_fn = nn.MSELoss()
    optimizer = build_optimizer(model, cfg)
    stopper = EarlyStopping(cfg["patience"], cfg["min_delta"])

    history: List[dict] = []
    best_state = None
    best_val, best_epoch = float("inf"), 0

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = evaluate_loss(model, val_loader, loss_fn, device)
        duration = time.perf_counter() - t0

        
        diverged = not (np.isfinite(train_loss) and np.isfinite(val_loss))
        is_best = (not diverged) and stopper.step(val_loss)
        if is_best:
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            if cfg["checkpoint_path"]:
                _save_checkpoint(cfg["checkpoint_path"], model, epoch, val_loss, cfg)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "duration": duration,
                "is_best": bool(is_best),
            }
        )

        if cfg["verbose"] and (epoch == 1 or epoch % int(cfg["log_every"]) == 0):
            print(
                f"epoch {epoch:4d}/{epochs} | train {train_loss:.3e} | val {val_loss:.3e} "
                f"| {duration:.3f}s{' *' if is_best else ''}"
            )
        if diverged:
            print(f"[cảnh báo] loss không hữu hạn ở epoch {epoch}, dừng huấn luyện.")
            break
        if stopper.should_stop:
            if cfg["verbose"]:
                print(f"Early stopping ở epoch {epoch} (best epoch {best_epoch}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


def summarize_history(history: List[dict]) -> dict:
    """Tóm tắt history cho log runner: best_epoch, best_val_loss (=best_val_mse), train_seconds..."""
    best = min((h for h in history if np.isfinite(h["val_loss"])), key=lambda h: h["val_loss"], default=None)
    return {
        "best_epoch": best["epoch"] if best else None,
        "best_val_mse": best["val_loss"] if best else float("nan"),
        "final_train_loss": history[-1]["train_loss"],
        "epochs_run": len(history),
        "train_seconds": float(sum(h["duration"] for h in history)),
    }


def save_history(history: List[dict], path: str) -> None:
    """Ghi history ra CSV (cột: epoch, train_loss, val_loss, duration, is_best)."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def load_checkpoint_weights(model: nn.Module, path: str, device: Optional[torch.device] = None) -> dict:
    """Nạp trọng số từ checkpoint vào ``model`` đã dựng sẵn đúng kiến trúc; trả về dict checkpoint."""
    ckpt = torch.load(path, map_location=device or "cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt


if __name__ == "__main__":
    
    from src.models.mlp import MLP
    from src.training.engine import set_seed

    set_seed(0)
    C = np.array([[0.3, -0.5], [-0.5, 2.0]])
    Cinv, norm = np.linalg.inv(C), 1.0 / (2 * np.pi * np.sqrt(np.linalg.det(C)))

    def toy(n, rng):
        x = np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-4, 4, n)])
        return x, norm * np.exp(-0.5 * np.einsum("ni,ij,nj->n", x, Cinv, x))

    rng = np.random.default_rng(0)
    (xt, yt), (xv, yv) = toy(500, rng), toy(200, rng)
    tl = make_dataloader(xt, yt, 32, shuffle=True, seed=0)
    vl = make_dataloader(xv, yv, 200)
    model, hist = train_one_run(
        MLP(hidden_dims=(32, 32), activation="tanh"), tl, vl,
        {"epochs": 60, "lr": 1e-2, "verbose": True, "checkpoint_path": "outputs/checkpoints/demo.pt"},
    )
    print(summarize_history(hist))
