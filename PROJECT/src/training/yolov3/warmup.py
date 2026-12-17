"""Warmup scheduler riêng cho YOLOv3 classic."""

import numpy as np


class YOLOv3Warmup:
    """
    Điều chỉnh learning rate và momentum theo iteration.

    Tương thích với Training Engine hiện tại:
    gọi step() ngay trước optimizer.step().
    """

    def __init__(
        self,
        optimizer,
        warmup_iterations: int,
        initial_lr: float = 0.01,
        initial_momentum: float = 0.8,
        target_momentum: float = 0.937,
        warmup_bias_lr: float = 0.1,
    ):
        if warmup_iterations < 1:
            raise ValueError("warmup_iterations phải >= 1")

        self.optimizer = optimizer
        self.warmup_iterations = int(warmup_iterations)
        self.initial_lr = float(initial_lr)
        self.initial_momentum = float(initial_momentum)
        self.target_momentum = float(target_momentum)
        self.warmup_bias_lr = float(warmup_bias_lr)

        self.iteration = 0

        # Lưu learning rate đích của từng parameter group.
        self.target_lrs = [
            group["lr"] for group in optimizer.param_groups
        ]

        # Xác định nhóm bias theo thứ tự trong YOLOv3 optimizer factory.
        self.bias_group_index = 2 if len(optimizer.param_groups) == 3 else None

    def step(self):
        """Cập nhật LR và momentum cho iteration hiện tại."""

        if self.iteration >= self.warmup_iterations:
            return

        progress = min(
            (self.iteration + 1) / self.warmup_iterations,
            1.0,
        )

        momentum = (
            self.initial_momentum
            + (self.target_momentum - self.initial_momentum) * progress
        )

        for index, group in enumerate(self.optimizer.param_groups):
            target_lr = self.target_lrs[index]

            if index == self.bias_group_index:
                start_lr = self.warmup_bias_lr
            else:
                start_lr = 0.0

            group["lr"] = start_lr + (
                target_lr - start_lr
            ) * progress

            group["momentum"] = momentum

        self.iteration += 1

    @property
    def finished(self):
        return self.iteration >= self.warmup_iterations

    def state_dict(self):
        """Lưu đầy đủ trạng thái Warmup."""
        return {
            "iteration": self.iteration,
            "warmup_iterations": self.warmup_iterations,
            "target_lrs": list(self.target_lrs),
            "current_lrs": [
                group["lr"] for group in self.optimizer.param_groups
            ],
            "current_momentum": [
                group.get("momentum", None)
                for group in self.optimizer.param_groups
            ],
            "initial_lr": self.initial_lr,
            "initial_momentum": self.initial_momentum,
            "target_momentum": self.target_momentum,
            "warmup_bias_lr": self.warmup_bias_lr,
            "bias_group_index": self.bias_group_index,
        }

    def load_state_dict(self, state):
        """Khôi phục trạng thái Warmup và optimizer."""

        if len(state["target_lrs"]) != len(self.optimizer.param_groups):
            raise ValueError(
                "Số parameter groups trong checkpoint không khớp "
                "với optimizer hiện tại."
            )

        self.iteration = int(state["iteration"])
        self.target_lrs = list(state["target_lrs"])

        self.warmup_iterations = int(state["warmup_iterations"])
        self.initial_lr = state["initial_lr"]
        self.initial_momentum = state["initial_momentum"]
        self.target_momentum = state["target_momentum"]
        self.warmup_bias_lr = state["warmup_bias_lr"]
        self.bias_group_index = state["bias_group_index"]

        for i, group in enumerate(self.optimizer.param_groups):
            group["lr"] = state["current_lrs"][i]

            momentum = state["current_momentum"][i]

            if momentum is not None and "momentum" in group:
                group["momentum"] = momentum

    def attach(self):
        """Tự động chạy warmup trước mỗi optimizer.step()."""
        if not hasattr(self.optimizer, "register_step_pre_hook"):
            raise RuntimeError(
                "PyTorch không hỗ trợ optimizer step pre-hook."
            )

        if hasattr(self, "_hook_handle"):
            raise RuntimeError("Warmup đã được attach.")

        self._hook_handle = self.optimizer.register_step_pre_hook(
            lambda optimizer, args, kwargs: self.step()
        )

        return self

    def detach(self):
        """Gỡ hook warmup."""
        if hasattr(self, "_hook_handle"):
            self._hook_handle.remove()
            del self._hook_handle

