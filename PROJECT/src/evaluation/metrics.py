"""T01 - Metric phụ: Precision/Recall chẩn đoán, latency/FPS, số tham số (owner: Tiến).

Ví dụ:
    stats = profile_model(model, sample_image, device="cuda")
    # {"latency_ms_per_image": ..., "fps": ..., "num_params": ..., "num_trainable_params": ...}
Protocol latency (configs/common/default.yaml): batch 1, warmup 20 lần, đo 100 lần, có synchronize CUDA.
"""
from typing import TypedDict


class DetectionMetrics(TypedDict, total=False):
    map_50: float
    map_50_95: float
    precision: float
    recall: float
    f1: float
    latency_ms_per_image: float
    fps: float


def latency_to_fps(latency_ms_per_image: float) -> float:
    """Đổi độ trễ một ảnh (ms) sang FPS ước lượng."""
    if latency_ms_per_image <= 0:
        raise ValueError("latency_ms_per_image phải lớn hơn 0")
    return 1000.0 / latency_ms_per_image


def compute_precision_recall(predictions, ground_truth, iou_threshold=0.5):
    """Precision/Recall/F1 tại một ngưỡng IoU (greedy, theo class). None = không xác định (NA)."""
    from src.evaluation.evaluator import match_predictions
    m = match_predictions(predictions, ground_truth, iou_threshold)
    tp, fp, fn = m["tp"], m["fp"], m["fn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def measure_latency(model, images, device="cpu", warmup=20, repeats=100):
    """ms/ảnh. Adapter -> gọi predict() vì forward() của adapter bắt buộc có targets.

    images: list Tensor [3,H,W] hoặc một Tensor [3,H,W]; đo nguyên batch như truyền vào.
    """
    import time
    import torch
    infer = model.predict if hasattr(model, "predict") else model
    if isinstance(images, torch.Tensor) and images.ndim == 3:
        images = [images]
    images = [x.to(device) for x in images]
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(max(0, warmup)):
                infer(images)
            sync()
            start = time.perf_counter()
            for _ in range(max(1, repeats)):
                infer(images)
            sync()
    finally:
        model.train(was_training)
    return (time.perf_counter() - start) * 1000 / (max(1, repeats) * len(images))


def count_parameters(model, trainable_only=False):
    """Đếm tham số mô hình."""
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def profile_model(model, sample_image, device="cpu", warmup=20, repeats=100):
    """Gom latency/FPS/params cho bảng so sánh RQ1 (T07). sample_image: Tensor [3,H,W] đã transform."""
    latency = measure_latency(model, [sample_image], device, warmup, repeats)
    return {"latency_ms_per_image": latency, "fps": latency_to_fps(latency),
            "num_params": count_parameters(model),
            "num_trainable_params": count_parameters(model, trainable_only=True),
            "latency_device": str(device)}
