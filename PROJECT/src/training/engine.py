"""Vòng lặp huấn luyện tối giản dùng chung cho các mô hình.

Ví dụ:
    history = train_one_epoch(model, train_loader, optimizer, device="cuda")

Hàm này là code mẫu nền. Mỗi kiến trúc có thể cần xử lý target/loss riêng,
nhưng phải trả về metric cùng định dạng để nhóm tổng hợp được kết quả.
"""
from typing import Any
import torch

def train_one_epoch(model, dataloader, optimizer, device: str = "cpu") -> dict[str, float]:
    """Huấn luyện mô hình trong một epoch và trả loss trung bình.

    Args:
        model: Model adapter có thể gọi như hàm.
        dataloader: DataLoader trả về batch ảnh và target.
        optimizer: Bộ tối ưu hóa trọng số.
        device: Thiết bị chạy, ví dụ cpu hoặc cuda.

    Returns:
        Dictionary chứa train_loss trung bình.
    """
    model.train()
    total_loss = 0.0
    steps = 0
    for images, targets in dataloader:
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) if hasattr(value, "to") else value
                    for key, value in target.items()} for target in targets]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values()) if isinstance(loss_dict, dict) else loss_dict
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().cpu())
        steps += 1
    return {"train_loss": total_loss / max(steps, 1)}
