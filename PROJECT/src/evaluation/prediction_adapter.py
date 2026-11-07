"""Chuẩn hóa dự đoán của các kiến trúc về cùng một định dạng.

Ví dụ:
    normalized = normalize_predictions(raw_predictions, image_id=101)
    # Mỗi phần tử có image_id, category_id, bbox_xywh và score.
"""
from typing import Any

def normalize_predictions(
    predictions: list[dict[str, Any]], image_id: int
) -> list[dict[str, Any]]:
    """Chuyển dự đoán về cấu trúc chung, bbox theo COCO [x, y, width, height].

    Args:
        predictions: Danh sách có boxes (xyxy), labels và scores.
        image_id: ID ảnh trong annotation COCO.

    Returns:
        Danh sách dictionary tương thích với bước tính metric/xuất kết quả.
    """
    normalized = []
    for prediction in predictions:
        boxes = prediction.get("boxes", [])
        labels = prediction.get("labels", [])
        scores = prediction.get("scores", [])
        for box, label, score in zip(boxes, labels, scores):
            x1, y1, x2, y2 = [float(value) for value in box]
            normalized.append({
                "image_id": int(image_id),
                "category_id": int(label),
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": float(score),
            })
    return normalized
