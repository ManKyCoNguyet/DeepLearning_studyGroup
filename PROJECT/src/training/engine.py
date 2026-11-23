"""
Training Engine - Vòng lặp huấn luyện và đánh giá dùng chung cho các mô hình.

MỤC ĐÍCH
--------
Cung cấp các hàm nền tảng để thực hiện một epoch huấn luyện và một epoch
validation. Đây là thành phần cốt lõi của pipeline training, chịu trách nhiệm
điều khiển quá trình forward, tính loss, backward và cập nhật trọng số.

PHẠM VI TRÁCH NHIỆM
-------------------
1. Huấn luyện (train):
   - Chuyển model sang chế độ training.
   - Nhận batch images và targets từ DataLoader.
   - Đưa dữ liệu lên device phù hợp.
   - Gọi model để tính loss.
   - Tổng hợp các thành phần loss thành một scalar loss.
   - Thực hiện backward và optimizer.step().
   - Tổng hợp và trả về training metrics của epoch.

2. Đánh giá trên tập validation:
   - Chuyển model sang chế độ evaluation.
   - Tắt gradient computation.
   - Gọi model với images và targets để tính validation loss.
   - Tổng hợp và trả về validation metrics.
   - Không thực hiện backward hoặc cập nhật trọng số.
   - Khôi phục trạng thái train/eval ban đầu của model sau khi hoàn thành.

3. Kiểm tra tính hợp lệ của dữ liệu và loss:
   - Kiểm tra cấu trúc batch.
   - Kiểm tra kiểu dữ liệu và device.
   - Kiểm tra loss trả về có hợp lệ và có thể tính toán được hay không.
   - Xử lý các trường hợp batch hoặc DataLoader không hợp lệ.

ĐẦU VÀO VÀ ĐẦU RA
-----------------
- Đầu vào:
  + model: mô hình đã được khởi tạo.
  + dataloader: DataLoader cung cấp batch (images, targets).
  + optimizer: optimizer dùng để cập nhật trọng số trong training.
  + device: thiết bị thực thi, ví dụ CPU hoặc CUDA.

- Đầu ra:
  + Dictionary chứa các giá trị loss/metrics ở cấp epoch.
  + Không trực tiếp lưu checkpoint hoặc ghi lịch sử thực nghiệm.

QUY ƯỚC TÍCH HỢP MODEL
----------------------
Training Engine không triển khai forward riêng cho từng kiến trúc.

Mọi model phải tuân thủ interface chung tại src/models/interface.py:

- Training:
    model(images, targets) -> Dict[str, Tensor]

- Validation:
    model(images, targets) -> Dict[str, Tensor]

Trong cả hai trường hợp, model phải trả về dictionary chứa các thành phần
loss dạng scalar Tensor. Training Engine chịu trách nhiệm tổng hợp các
thành phần loss để tạo ra tổng loss.

LƯU Ý QUAN TRỌNG VỀ MODEL ADAPTER
---------------------------------
Một số framework có hành vi khác nhau giữa train() và eval().

Ví dụ, Torchvision Faster R-CNN thường trả về predictions khi ở chế độ eval,
kể cả khi có targets. Vì vậy, adapter của Faster R-CNN phải xử lý riêng
để có thể trả về loss dictionary khi được gọi ở validation.

Trách nhiệm của thành viên phụ trách từng model:
- Chuyển đổi input theo yêu cầu của kiến trúc.
- Chuyển đổi targets sang định dạng mà model cần.
- Xử lý khác biệt giữa training và evaluation của framework.
- Đảm bảo trả về đúng output theo interface chung.
- Không để Training Engine phải biết model đang sử dụng YOLO, DETR,
  SSD hay Faster R-CNN.

KHÔNG THUỘC PHẠM VI
------------------
- Không xây dựng kiến trúc model.
- Không tải hoặc khởi tạo pretrained weights.
- Không triển khai preprocessing hoặc augmentation riêng cho model.
- Không xây dựng DataLoader hoặc Dataset.
- Không tính các metric detection như mAP, Precision, Recall, IoU.
- Không lưu best.pt hoặc last.pt.
- Không tích hợp trực tiếp Weights & Biases.
- Không quyết định cấu hình riêng của từng model.

CÁC THÀNH PHẦN LIÊN QUAN
------------------------
- src/models/interface.py: quy định API chung của model.
- src/data/: cung cấp Dataset và DataLoader.
- src/training/checkpoint.py: lưu và tải checkpoint.
- src/training/early_stopping.py: theo dõi điều kiện dừng sớm.
- src/training/experiment_runner.py: điều phối các epoch.
"""

from collections import defaultdict
from typing import Dict

import torch
from torch import Tensor, nn


def _prepare_batch(images, targets, device):
    """Kiểm tra và chuyển batch sang device."""

    if not isinstance(images, Tensor):
        raise TypeError("images phải là torch.Tensor")

    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(
            f"images phải có shape [B, 3, H, W], nhận {images.shape}"
        )

    if images.shape[0] == 0:
        raise ValueError("Batch không được rỗng")

    if not isinstance(targets, list):
        raise TypeError("targets phải là list[dict]")

    if len(images) != len(targets):
        raise ValueError("Số lượng images và targets không khớp")

    images = images.to(device)

    moved_targets = []
    for target in targets:
        moved_targets.append({
            key: value.to(device) if isinstance(value, Tensor) else value
            for key, value in target.items()
        })

    return images, moved_targets


def _validate_losses(loss_dict: Dict[str, Tensor]) -> Tensor:
    """Kiểm tra LossDict và tổng hợp các thành phần loss."""

    if not isinstance(loss_dict, dict) or not loss_dict:
        raise TypeError("Model phải trả về LossDict không rỗng")

    losses = []

    for name, value in loss_dict.items():
        if not isinstance(value, Tensor):
            raise TypeError(f"Loss '{name}' phải là Tensor")

        if value.numel() != 1:
            raise ValueError(f"Loss '{name}' phải là scalar Tensor")

        if not torch.isfinite(value.detach()).all():
            raise FloatingPointError(
                f"Loss '{name}' chứa NaN hoặc Inf"
            )

        losses.append(value.reshape(()))

    total_loss = torch.stack(losses).sum()

    if not total_loss.requires_grad:
        # Validation không cần gradient; training thì cần.
        pass

    return total_loss


def _update_loss_totals(totals, loss_dict, total_loss, batch_size, prefix):
    """Cộng dồn loss theo số lượng ảnh trong batch."""

    totals[f"{prefix}_loss"] += total_loss.detach().item() * batch_size

    for name, value in loss_dict.items():
        key = f"{prefix}_{name}"
        totals[key] += value.detach().item() * batch_size


def _finalize_metrics(totals, num_samples):
    """Tính loss trung bình theo số mẫu."""

    if num_samples == 0:
        raise ValueError("DataLoader không có dữ liệu")

    return {
        name: value / num_samples
        for name, value in totals.items()
    }


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    device="cpu",
    max_grad_norm=None,
) -> dict[str, float]:
    """
    Huấn luyện một epoch.

    Returns:
        {
            "train_loss": float,
            "train_classification": float,
            ...
        }
    """

    device = torch.device(device)
    model.to(device)
    model.train()

    totals = defaultdict(float)
    num_samples = 0

    for images, targets in dataloader:
        images, targets = _prepare_batch(images, targets, device)

        optimizer.zero_grad(set_to_none=True)

        loss_dict = model(images, targets)
        total_loss = _validate_losses(loss_dict)

        total_loss.backward()

        if max_grad_norm is not None:
            if max_grad_norm <= 0:
                raise ValueError("max_grad_norm phải > 0")

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_grad_norm,
            )

        optimizer.step()

        batch_size = images.shape[0]
        num_samples += batch_size

        _update_loss_totals(
            totals, loss_dict, total_loss, batch_size, "train"
        )

    return _finalize_metrics(totals, num_samples)


def validate_one_epoch(
    model: nn.Module,
    dataloader,
    device="cpu",
) -> dict[str, float]:
    """
    Validation một epoch.

    Adapter phải trả LossDict khi model ở chế độ eval()
    và forward(images, targets) được gọi.

    Không tính gradient, không optimizer.step().
    """

    device = torch.device(device)
    model.to(device)

    previous_training_mode = model.training
    model.eval()

    totals = defaultdict(float)
    num_samples = 0

    try:
        with torch.no_grad():
            for images, targets in dataloader:
                images, targets = _prepare_batch(
                    images, targets, device
                )

                loss_dict = model(images, targets)
                total_loss = _validate_losses(loss_dict)

                batch_size = images.shape[0]
                num_samples += batch_size

                _update_loss_totals(
                    totals, loss_dict, total_loss, batch_size, "val"
                )
    finally:
        model.train(previous_training_mode)

    return _finalize_metrics(totals, num_samples)
