"""Optimizer Factory riêng cho YOLOv3 classic."""

import torch
import torch.nn as nn


def build_yolov3_optimizer(
    model,
    lr: float = 0.01,
    momentum: float = 0.937,
    weight_decay: float = 0.0005,
    nesterov: bool = True,
):
    """
    Khởi tạo SGD với ba nhóm tham số theo YOLOv3 upstream.

    Group 0: BatchNorm weights, không weight decay.
    Group 1: Các weights còn lại, có weight decay.
    Group 2: Bias, không weight decay.
    """

    if not hasattr(model, "detector"):
        raise AttributeError(
            "YOLOv3Adapter phải có thuộc tính detector."
        )

    if lr <= 0:
        raise ValueError("lr phải lớn hơn 0.")

    if not 0 <= momentum < 1:
        raise ValueError("momentum phải thuộc [0, 1).")

    if weight_decay < 0:
        raise ValueError("weight_decay không được âm.")

    pg0, pg1, pg2 = [], [], []

    for module in model.detector.modules():
        for name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue

            if name == "bias":
                pg2.append(param)

            elif name == "weight" and isinstance(
                module, nn.BatchNorm2d
            ):
                pg0.append(param)

            else:
                pg1.append(param)

    optimizer = torch.optim.SGD(
        pg0,
        lr=lr,
        momentum=momentum,
        nesterov=nesterov,
    )

    optimizer.add_param_group({
        "params": pg1,
        "weight_decay": weight_decay,
    })

    optimizer.add_param_group({
        "params": pg2,
    })

    # Kiểm tra toàn bộ tham số trainable đã được đưa vào optimizer.
    model_params = {
        id(p)
        for p in model.detector.parameters()
        if p.requires_grad
    }

    optimizer_params = [
        id(p)
        for group in optimizer.param_groups
        for p in group["params"]
    ]

    if len(optimizer_params) != len(set(optimizer_params)):
        raise RuntimeError("Optimizer chứa tham số bị trùng.")

    if model_params != set(optimizer_params):
        raise RuntimeError(
            "Optimizer bị thiếu hoặc chứa tham số không hợp lệ."
        )

    return optimizer
