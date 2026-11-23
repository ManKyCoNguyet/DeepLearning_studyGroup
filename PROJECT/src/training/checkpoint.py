"""
Checkpoint Manager - Quản lý việc lưu và khôi phục trạng thái huấn luyện.

MỤC ĐÍCH
--------
Cung cấp các hàm chuẩn hóa việc lưu và tải checkpoint cho toàn bộ mô hình
trong dự án. Đảm bảo trạng thái cần thiết của một thực nghiệm có thể được
khôi phục khi tiếp tục huấn luyện hoặc đánh giá mô hình.

PHẠM VI TRÁCH NHIỆM
-------------------
1. Lưu checkpoint:
   - Lưu model_state_dict.
   - Lưu optimizer_state_dict nếu được cung cấp.
   - Lưu scheduler_state_dict nếu được sử dụng.
   - Lưu epoch hiện tại.
   - Lưu validation metric và best metric.
   - Lưu cấu hình thực nghiệm.
   - Lưu random seed.
   - Lưu trạng thái EarlyStopping.
   - Lưu trạng thái random number generator khi cần thiết.

2. Quản lý hai loại checkpoint:
   - last.pt:
     Lưu trạng thái mới nhất sau mỗi epoch hoàn thành.
     Được sử dụng để tiếp tục huấn luyện từ epoch tiếp theo.

   - best.pt:
     Chỉ cập nhật khi validation metric đạt kết quả tốt hơn theo tiêu chí
     đã thống nhất.
     Được sử dụng cho quá trình đánh giá và lựa chọn mô hình cuối cùng.

3. Khôi phục checkpoint:
   - Đọc checkpoint từ đường dẫn.
   - Hỗ trợ map_location để tải trên CPU hoặc CUDA.
   - Khôi phục model weights.
   - Có thể khôi phục optimizer, scheduler và các trạng thái liên quan
     khi tiếp tục training.

QUY ƯỚC CHECKPOINT
------------------
- best.pt được lựa chọn dựa trên val_loss.
- val_loss càng thấp thì kết quả càng tốt.
- last.pt được cập nhật sau mỗi epoch hoàn thành.
- Không được ghi đè best.pt bằng last.pt nếu validation metric không cải thiện.

CẤU TRÚC CHECKPOINT DỰ KIẾN
---------------------------
Các trường chính:
- model_state_dict
- optimizer_state_dict
- scheduler_state_dict
- epoch
- best_metric
- best_epoch
- config
- seed
- early_stopping_state
- rng_state

Một số trường có thể không tồn tại nếu thực nghiệm không sử dụng thành phần
tương ứng.

KHÔNG THUỘC PHẠM VI
------------------
- Không tự quyết định epoch nào là tốt nhất.
- Không tính validation loss.
- Không thực hiện training hoặc validation.
- Không xây dựng model architecture.
- Không thực hiện inference.
- Không tự khởi tạo optimizer hoặc scheduler.
- Không ghi log trực tiếp lên Weights & Biases.

PHỤ THUỘC MODEL
---------------
Checkpoint Manager không phụ thuộc vào kiến trúc YOLOv3, DETR, SSD300
hay Faster R-CNN.

Mọi model phải cung cấp state_dict() và load_state_dict() tương thích
với cơ chế checkpoint của PyTorch.

LƯU Ý
-----
Việc load checkpoint để đánh giá chỉ cần khôi phục model weights.
Việc resume training cần khôi phục thêm optimizer, scheduler, epoch,
EarlyStopping và các trạng thái liên quan.

Khôi phục chính xác toàn bộ trạng thái ngẫu nhiên của DataLoader còn phụ
thuộc vào cách cấu hình generator và worker của pipeline dữ liệu.

CÁC THÀNH PHẦN LIÊN QUAN
------------------------
- src/training/experiment_runner.py: quyết định thời điểm lưu best.pt/last.pt.
- src/training/early_stopping.py: cung cấp trạng thái dừng sớm.
- configs/: cung cấp cấu hình thực nghiệm.
"""

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_state():
    """Lưu trạng thái random để hỗ trợ tái lập khi resume."""

    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state):
    """Khôi phục trạng thái random."""

    if not state:
        return

    if "python" in state:
        random.setstate(state["python"])

    if "numpy" in state:
        np.random.set_state(state["numpy"])

    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())

    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path,
    model,
    optimizer=None,
    epoch=None,
    best_metric=None,
    config=None,
    seed=None,
    early_stopping_state=None,
    scheduler=None,
    **metadata: Any,
):
    """Lưu checkpoint đầy đủ."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
        "config": config,
        "seed": seed,
        "early_stopping_state": early_stopping_state,
        "rng_state": capture_rng_state(),
        **metadata,
    }

    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(payload, destination)


def save_best_checkpoint(path, model, optimizer=None, **metadata):
    """Lưu checkpoint tốt nhất theo quyết định của training loop."""

    save_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        **metadata,
    )


def save_last_checkpoint(path, model, optimizer=None, **metadata):
    """Lưu checkpoint mới nhất sau mỗi epoch."""

    save_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        **metadata,
    )


def load_checkpoint(
    path,
    model=None,
    optimizer=None,
    scheduler=None,
    map_location="cpu",
    strict=True,
    restore_rng=False,
):
    """
    Đọc checkpoint và tùy chọn khôi phục trạng thái.

    restore_rng=True chỉ nên dùng khi resume training,
    không cần thiết khi chỉ load best.pt để evaluation.
    """

    checkpoint_path = Path(path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint thiếu model_state_dict")

    if model is not None:
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=strict,
        )

    if optimizer is not None:
        optimizer_state = checkpoint.get("optimizer_state_dict")

        if optimizer_state is None:
            raise KeyError("Checkpoint thiếu optimizer_state_dict")

        optimizer.load_state_dict(optimizer_state)

    if scheduler is not None:
        scheduler_state = checkpoint.get("scheduler_state_dict")

        if scheduler_state is None:
            raise KeyError("Checkpoint thiếu scheduler_state_dict")

        scheduler.load_state_dict(scheduler_state)

    if restore_rng:
        restore_rng_state(checkpoint.get("rng_state"))

    return checkpoint
