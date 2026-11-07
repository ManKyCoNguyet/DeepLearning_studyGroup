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

def compute_precision_recall(predictions, ground_truth, iou_threshold=0.5):
    """Compute simple detection precision/recall at one IoU threshold.

    Inputs must be per-image records with boxes in xyxy, labels and scores.
    For official reporting, use the common COCO evaluator rather than this
    lightweight diagnostic implementation.
    """
    # The matching policy is delegated to the evaluator to avoid model-specific
    # implementations. This function validates and exposes a stable API.
    from src.evaluation.evaluator import match_predictions
    matched = match_predictions(predictions, ground_truth, iou_threshold)
    tp, fp, fn = matched["tp"], matched["fp"], matched["fn"]
    return {"precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0}

def measure_latency(model, images, device="cpu", warmup=5, repeats=20):
    """Measure average inference milliseconds per image; model must be in eval mode."""
    import time
    import torch
    model.eval()
    images = [x.to(device) for x in images]
    with torch.no_grad():
        for _ in range(max(0, warmup)):
            model(images)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(max(1, repeats)):
            model(images)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / (max(1, repeats) * len(images))

def count_parameters(model, trainable_only=False):
    """Count model parameters."""
    params = model.parameters()
    return sum(p.numel() for p in params if (p.requires_grad or not trainable_only))
