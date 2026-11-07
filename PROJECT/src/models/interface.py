"""Hợp đồng giao diện chung cho bốn mô hình phát hiện đối tượng.

Ví dụ:
    def run_inference(adapter, images):
        adapter.eval()
        return adapter.predict(images, score_threshold=0.25)

Mỗi thành viên triển khai adapter cho mô hình mình phụ trách, nhưng đầu ra
predict phải thống nhất: boxes, labels và scores.
"""
from typing import Protocol, Any

class DetectionModelAdapter(Protocol):
    """Các phương thức tối thiểu mà adapter của mỗi mô hình phải cung cấp."""
    def train(self) -> Any: ...
    def eval(self) -> Any: ...
    def __call__(self, images, targets=None): ...
    def predict(self, images, score_threshold: float = 0.25): ...
