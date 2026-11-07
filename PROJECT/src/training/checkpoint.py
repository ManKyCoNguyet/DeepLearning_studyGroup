"""Lưu và nạp checkpoint theo một định dạng thống nhất.

Ví dụ:
    save_checkpoint("outputs/best.pt", model, optimizer, epoch=5, best_metric=0.42)
    state = load_checkpoint("outputs/best.pt", map_location="cpu")

Thuật ngữ:
    Checkpoint là bản lưu trạng thái mô hình tại một thời điểm, gồm trọng số
    và có thể gồm optimizer, epoch, cấu hình cùng metric tốt nhất.
"""
from pathlib import Path
from typing import Any
import torch

def save_checkpoint(path: str | Path, model, optimizer=None, **metadata: Any) -> None:
    """Lưu trọng số, trạng thái optimizer và thông tin thực nghiệm.

    Args:
        path: Đường dẫn file .pt.
        model: Mô hình PyTorch cần lưu.
        optimizer: Optimizer; có thể bỏ trống nếu chỉ lưu trọng số.
        **metadata: Thông tin bổ sung như epoch, best_metric, config, run_id.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), **metadata}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, destination)

def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """Nạp checkpoint và trả về dictionary chứa trạng thái đã lưu."""
    return torch.load(Path(path), map_location=map_location, weights_only=False)
