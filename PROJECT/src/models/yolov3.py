"""Adapter mẫu cho YOLOv3.

Ví dụ:
    model = YOLOv3Adapter(num_classes=2, pretrained=True)
    predictions = model.predict(images, score_threshold=0.25)

Thuật ngữ:
    YOLO (You Only Look Once) là họ mô hình phát hiện đối tượng một giai đoạn.
    NMS (Non-Maximum Suppression - loại bỏ hộp trùng lặp) lọc các dự đoán chồng lấn.
"""
from __future__ import annotations
from typing import Any

class YOLOv3Adapter:
    """Chuẩn hóa cách gọi YOLOv3 với các mô hình còn lại."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        """Lưu cấu hình và khởi tạo mô hình YOLOv3."""
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.model = None  # TODO: khởi tạo YOLOv3 từ implementation được chọn.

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
        """Chạy forward và trả loss hoặc đầu ra thô."""
        raise NotImplementedError("Cần kết nối implementation YOLOv3.")

    def predict(self, images, score_threshold: float = 0.25) -> list[dict[str, Any]]:
        """Trả boxes (x1,y1,x2,y2), labels và scores."""
        raise NotImplementedError("Cần giải mã đầu ra YOLOv3 và áp dụng NMS.")
