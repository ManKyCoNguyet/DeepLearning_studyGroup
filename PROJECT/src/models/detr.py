"""Adapter mẫu cho DETR.

Ví dụ:
    model = DETRAdapter(num_classes=2, pretrained=True)
    outputs = model.predict(images, score_threshold=0.25)

Thuật ngữ:
    DETR (DEtection TRansformer) dùng Transformer để dự đoán tập đối tượng,
    thay vì dựa hoàn toàn vào anchor box như nhiều detector truyền thống.
"""
from __future__ import annotations
from typing import Any

class DETRAdapter:
    """Đưa DETR về giao diện dùng chung trong dự án."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        """Khởi tạo cấu hình DETR."""
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.model = None  # TODO: khởi tạo DETR từ implementation đã thống nhất.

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
        """Chạy forward; quy đổi target theo yêu cầu của implementation."""
        raise NotImplementedError("Cần kết nối implementation DETR.")

    def predict(self, images, score_threshold: float = 0.25) -> list[dict[str, Any]]:
        """Chuẩn hóa đầu ra DETR thành boxes, labels và scores."""
        raise NotImplementedError("Cần giải mã đầu ra DETR.")
