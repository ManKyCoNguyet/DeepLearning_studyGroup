"""Các phép biến đổi ảnh dùng chung cho bài toán phát hiện người bơi và đuối nước.

Ví dụ:
    from src.data.transforms import build_transforms
    transforms = build_transforms(train=True, image_size=640)
    image, target = transforms(image, target)

Ghi chú:
    Khi biến đổi ảnh phát hiện đối tượng, tọa độ bounding box cũng phải được
    biến đổi tương ứng. Không dùng phép biến đổi hình học chỉ tác động lên ảnh.
"""
from __future__ import annotations

from typing import Any, Callable

def build_transforms(train: bool = False, image_size: int | None = None) -> Callable:
    """Tạo pipeline biến đổi ảnh và nhãn.

    Args:
        train: True nếu đang tạo dữ liệu huấn luyện; False cho validation/test.
        image_size: Kích thước cạnh ảnh đầu vào; None nếu giữ nguyên kích thước.

    Returns:
        Hàm nhận (image, target) và trả về (image, target) đã biến đổi.

    TODO:
        Tích hợp thư viện augmentation đã thống nhất; bảo đảm bounding box,
        label và diện tích đối tượng luôn đồng bộ sau mỗi phép biến đổi.
    """
    def apply(image: Any, target: dict[str, Any]):
        """Áp dụng biến đổi; hiện tại giữ nguyên dữ liệu làm mẫu giao diện."""
        return image, target
    return apply
