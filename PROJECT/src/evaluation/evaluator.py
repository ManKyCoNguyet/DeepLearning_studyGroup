"""Bộ đánh giá dùng chung cho các mô hình phát hiện đối tượng.

Ví dụ:
    results = evaluate(model, test_loader)
    print(results["map_50_95"])

mAP (mean Average Precision - độ chính xác trung bình) được tính theo
ngưỡng IoU (Intersection over Union - tỷ lệ giao trên hợp) đã thống nhất.
"""
def evaluate(model, dataloader, iou_thresholds=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)):
    """Đánh giá mô hình và trả dictionary metric chuẩn hóa.

    TODO:
        Kết nối thư viện đánh giá detection; không tự viết metric khác nhau
        cho từng kiến trúc vì sẽ làm mất tính công bằng khi so sánh.
    """
    raise NotImplementedError("Cần tích hợp evaluator chung cho bốn model.")

def match_predictions(predictions, ground_truth, iou_threshold=0.5):
    """Greedy class-aware IoU matching for diagnostic precision/recall.

    Each input is a list of dicts: image_id, boxes (xyxy), labels; predictions
    additionally contain scores. For official mAP, use pycocotools COCOeval.
    """
    import torch
    from torchvision.ops import box_iou
    gt_by_image = {int(x["image_id"]): x for x in ground_truth}
    tp = fp = fn = 0
    for pred in predictions:
        image_id = int(pred["image_id"])
        gt = gt_by_image.get(image_id, {"boxes": [], "labels": []})
        pboxes = torch.as_tensor(pred.get("boxes", []), dtype=torch.float32).reshape(-1, 4)
        plabels = torch.as_tensor(pred.get("labels", []), dtype=torch.int64)
        scores = torch.as_tensor(pred.get("scores", []), dtype=torch.float32)
        order = torch.argsort(scores, descending=True)
        gboxes = torch.as_tensor(gt.get("boxes", []), dtype=torch.float32).reshape(-1, 4)
        glabels = torch.as_tensor(gt.get("labels", []), dtype=torch.int64)
        used = set()
        for idx in order.tolist():
            candidates = [j for j, lab in enumerate(glabels.tolist())
                          if lab == int(plabels[idx]) and j not in used]
            if not candidates or len(gboxes) == 0:
                fp += 1
                continue
            ious = box_iou(pboxes[idx:idx+1], gboxes[candidates])[0]
            best_local = int(torch.argmax(ious))
            if float(ious[best_local]) >= iou_threshold:
                tp += 1
                used.add(candidates[best_local])
            else:
                fp += 1
        fn += len(gboxes) - len(used)
    return {"tp": tp, "fp": fp, "fn": fn}

class Evaluator:
    """Thin common evaluator wrapper; production mAP requires pycocotools COCOeval."""
    def __init__(self, iou_thresholds=(0.5,)):
        self.iou_thresholds = tuple(iou_thresholds)

    def evaluate(self, model, dataloader, device="cpu"):
        """Collect normalized predictions and targets; compute diagnostic PR."""
        import torch
        model.eval()
        predictions, targets = [], []
        with torch.no_grad():
            for images, batch_targets in dataloader:
                images = [image.to(device) for image in images]
                batch_predictions = model.predict(images)
                for pred, target in zip(batch_predictions, batch_targets):
                    image_id = int(target["image_id"].reshape(-1)[0])
                    predictions.append({"image_id": image_id, **pred})
                    targets.append({"image_id": image_id, "boxes": target["boxes"],
                                    "labels": target["labels"]})
        pr = __import__("src.evaluation.metrics", fromlist=["compute_precision_recall"]).compute_precision_recall(
            predictions, targets, self.iou_thresholds[0])
        return {"precision": pr["precision"], "recall": pr["recall"],
                "predictions": predictions, "num_images": len(targets)}
