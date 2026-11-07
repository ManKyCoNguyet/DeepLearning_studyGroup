"""Adapter mẫu cho mô hình SSD300.

Ví dụ:
    model = SSD300Adapter(num_classes=3, pretrained=True)
    predictions = model.predict(images, score_threshold=0.25)

Lưu ý:
    num_classes phải tính cả lớp nền nếu thư viện triển khai yêu cầu.
    Cần thống nhất quy ước nhãn giữa COCO JSON và adapter trước khi huấn luyện.
"""
from __future__ import annotations
from typing import Any

class SSD300Adapter:
    """Bao bọc SSD300 theo giao diện dự đoán chung của dự án."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        """Khởi tạo SSD300; thay phần TODO bằng implementation đã chọn."""
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.model = None  # TODO: khởi tạo SSD300 từ thư viện/implementation thống nhất.

    def train(self):
        """Chuyển mô hình sang chế độ huấn luyện."""
        if self.model is not None:
            self.model.train()
        return self

    def eval(self):
        """Chuyển mô hình sang chế độ đánh giá."""
        if self.model is not None:
            self.model.eval()
        return self

    def __call__(self, images, targets=None):
        """Chạy forward; trả loss khi train hoặc dự đoán khi evaluation."""
        raise NotImplementedError("Cần kết nối implementation SSD300 đã chọn.")

    def predict(self, images, score_threshold: float = 0.25) -> list[dict[str, Any]]:
        """Chuẩn hóa dự đoán thành boxes, labels và scores."""
        raise NotImplementedError("Cần chuẩn hóa đầu ra SSD300 theo interface.py.")
