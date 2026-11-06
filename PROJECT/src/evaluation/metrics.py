"""Tên metric và hàm chuẩn hóa kết quả đánh giá.

Ví dụ:
    fps = latency_to_fps(50.0)  # xấp xỉ 20 ảnh/giây

mAP (mean Average Precision - độ chính xác trung bình) và các metric khác
phải được tính bằng cùng một quy trình cho cả bốn kiến trúc.
"""
from typing import TypedDict

class DetectionMetrics(TypedDict, total=False):
    """Các trường metric có thể xuất hiện trong báo cáo."""
    map_50: float
    map_50_95: float
    precision: float
    recall: float
    latency_ms_per_image: float
    fps: float

def latency_to_fps(latency_ms_per_image: float) -> float:
    """Đổi độ trễ một ảnh (mili giây) sang FPS ước lượng."""
    if latency_ms_per_image <= 0:
        raise ValueError("latency_ms_per_image phải lớn hơn 0")
    return 1000.0 / latency_ms_per_image
