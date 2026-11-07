"""Adapter mẫu cho Faster R-CNN.

Ví dụ:
    model = FasterRCNNAdapter(num_classes=3, pretrained=True)
    outputs = model.predict(images, score_threshold=0.25)

Ghi chú:
    Faster R-CNN thường dùng backbone và RPN (Region Proposal Network -
    mạng đề xuất vùng). Kích thước batch có thể nhỏ do mô hình tốn bộ nhớ.
"""
from __future__ import annotations
from typing import Any

class FasterRCNNAdapter:
    """Bao bọc Faster R-CNN theo giao diện chung của dự án."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        """Khởi tạo mô hình và lưu cấu hình lớp."""
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.model = None  # TODO: khởi tạo Faster R-CNN.

    def train(self):
        """Đặt mô hình ở chế độ huấn luyện."""
        if self.model is not None:
            self.model.train()
        return self

    def eval(self):
        """Đặt mô hình ở chế độ đánh giá."""
        if self.model is not None:
            self.model.eval()
        return self

    def __call__(self, images, targets=None):
        """Tính loss hoặc dự đoán tùy chế độ mô hình."""
        raise NotImplementedError("Cần kết nối implementation Faster R-CNN.")

    def predict(self, images, score_threshold: float = 0.25) -> list[dict[str, Any]]:
        """Trả danh sách dự đoán theo định dạng chuẩn của nhóm."""
        raise NotImplementedError("Cần chuẩn hóa đầu ra Faster R-CNN.")
