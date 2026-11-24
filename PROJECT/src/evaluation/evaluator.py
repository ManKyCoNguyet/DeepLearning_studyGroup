"""T01 - Evaluator dùng chung cho cả 4 model (owner: Tiến).

Quy ước (API_CONTRACTS mục 4):
    - Prediction mỗi ảnh: {"image_id", "boxes" [N,4] xyxy pixel, "labels" [N] (0=Drowning, 1=Swimming),
      "scores" [N]} — đúng output predict() của interface.py.
    - mAP tính bằng pycocotools COCOeval: IoU 0.50:0.05:0.95, maxDets=100, mọi kích thước box.
    - Khi tính mAP giữ box có score >= 0.001 (không cắt đường PR).
      Precision/Recall báo cáo ở IoU 0.5 và score >= 0.25 (ngưỡng demo).
    - Metric không xác định được trả None (NA), không ghi 0.

Ví dụ:
    from src.evaluation.evaluator import Evaluator
    result = Evaluator().evaluate(model, val_loader, device="cuda")
    print(result["map_50"], result["map_50_95"], result["precision"], result["recall"])
"""
from __future__ import annotations

import contextlib
import io
from typing import Optional, Sequence

EVAL_SCORE_THRESHOLD = 0.001
PR_SCORE_THRESHOLD = 0.25
PR_IOU_THRESHOLD = 0.5
MAX_DETS = 100


# ---------------------------------------------------------------- helpers
def _image_id(value) -> int:
    """Tensor [1] / int / list -> int."""
    if hasattr(value, "reshape"):
        return int(value.reshape(-1)[0])
    if isinstance(value, (list, tuple)):
        return int(value[0])
    return int(value)


def _rows(x) -> list:
    return x.tolist() if hasattr(x, "tolist") else list(x)


def _xywh(box) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def filter_by_score(prediction: dict, score_threshold: float) -> dict:
    """Giữ box có score >= ngưỡng; trả dict mới, không sửa bản gốc."""
    keep = prediction["scores"] >= score_threshold
    return {**prediction, "boxes": prediction["boxes"][keep],
            "labels": prediction["labels"][keep], "scores": prediction["scores"][keep]}


# ---------------------------------------------------------------- mAP
def evaluate_map(predictions, ground_truths, iou_thresholds: Optional[Sequence[float]] = None,
                 max_dets: int = MAX_DETS, class_names: Optional[dict] = None) -> dict:
    """mAP chuẩn COCO cho list prediction/ground truth (mỗi phần tử một ảnh).

    Returns (key phẳng để aggregate_folds đọc được):
        map_50_95, map_50, map_75, ar_100, ap_50_95_<class>, ap_50_<class>,
        num_images, num_gt_boxes, num_pred_boxes
    """
    import numpy as np
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise RuntimeError("Cần cài pycocotools: pip install pycocotools") from exc
    if class_names is None:
        from src.models.interface import CLASS_NAMES as class_names

    gt_ids = [_image_id(g["image_id"]) for g in ground_truths]
    if len(set(gt_ids)) != len(gt_ids):
        raise ValueError("image_id trùng trong ground truth -> không ghép được prediction với ảnh.")

    anns = []
    for g, iid in zip(ground_truths, gt_ids):
        for box, label in zip(_rows(g["boxes"]), _rows(g["labels"])):
            bbox = _xywh(box)
            anns.append({"id": len(anns) + 1,  # id >= 1: COCOeval dùng 0 để đánh dấu "chưa match"
                         "image_id": iid, "category_id": int(label), "bbox": bbox,
                         "area": bbox[2] * bbox[3], "iscrowd": 0})
    dets = [{"image_id": _image_id(p["image_id"]), "category_id": int(l), "bbox": _xywh(b), "score": float(s)}
            for p in predictions
            for b, l, s in zip(_rows(p["boxes"]), _rows(p["labels"]), _rows(p["scores"]))]

    result = {"map_50_95": None, "map_50": None, "map_75": None, "ar_100": None,
              **{f"ap_50_95_{n}": None for n in class_names.values()},
              **{f"ap_50_{n}": None for n in class_names.values()},
              "num_images": len(gt_ids), "num_gt_boxes": len(anns), "num_pred_boxes": len(dets)}
    if not anns:
        return result                                    # không có ground truth -> NA
    if not dets:                                         # có người thật nhưng không dự đoán gì -> 0
        result.update(map_50_95=0.0, map_50=0.0, map_75=0.0, ar_100=0.0)
        for cat in {a["category_id"] for a in anns}:
            result[f"ap_50_95_{class_names[cat]}"] = result[f"ap_50_{class_names[cat]}"] = 0.0
        return result

    image_ids = set(gt_ids) | {d["image_id"] for d in dets}
    with contextlib.redirect_stdout(io.StringIO()):      # pycocotools in rất nhiều log
        coco_gt = COCO()
        coco_gt.dataset = {"images": [{"id": i} for i in sorted(image_ids)], "annotations": anns,
                           "categories": [{"id": int(k), "name": v} for k, v in class_names.items()]}
        coco_gt.createIndex()
        ev = COCOeval(coco_gt, coco_gt.loadRes(dets), iouType="bbox")
        if iou_thresholds is not None:
            ev.params.iouThrs = np.asarray(iou_thresholds, dtype=float)
        ev.params.maxDets = [1, 10, int(max_dets)]
        ev.evaluate()
        ev.accumulate()

    prec = ev.eval["precision"][:, :, :, 0, -1]          # [T, R, K]  area=all, maxDets=max_dets
    rec = ev.eval["recall"][:, :, 0, -1]                 # [T, K]
    thrs = ev.params.iouThrs

    def mean_valid(a):
        a = a[a > -1]                                    # -1 = class không có ground truth
        return float(a.mean()) if a.size else None

    def idx(iou):
        hit = np.where(np.isclose(thrs, iou))[0]
        return int(hit[0]) if hit.size else None

    t50, t75 = idx(0.5), idx(0.75)
    result.update(map_50_95=mean_valid(prec),
                  map_50=mean_valid(prec[t50]) if t50 is not None else None,
                  map_75=mean_valid(prec[t75]) if t75 is not None else None,
                  ar_100=mean_valid(rec))
    for k, cat in enumerate(ev.params.catIds):
        name = class_names[cat]
        result[f"ap_50_95_{name}"] = mean_valid(prec[:, :, k])
        result[f"ap_50_{name}"] = mean_valid(prec[t50, :, k]) if t50 is not None else None
    return result


# ---------------------------------------------------------------- chạy model
def collect_predictions(model, dataloader, device="cpu", score_threshold=EVAL_SCORE_THRESHOLD):
    """Chạy model.predict() trên toàn bộ dataloader -> (predictions, ground_truths), tensor trên CPU.

    image_id lấy từ target nên không phụ thuộc adapter có nhận image_ids hay không.
    """
    import torch
    was_training = model.training
    model.eval()
    predictions, ground_truths = [], []
    try:
        with torch.no_grad():
            for images, targets in dataloader:
                if isinstance(images, (list, tuple)):
                    images = torch.stack(list(images))
                outputs = model.predict(images.to(device), score_threshold=score_threshold)
                if len(outputs) != len(targets):
                    raise ValueError(f"predict() trả {len(outputs)} kết quả cho batch {len(targets)} ảnh")
                for out, target in zip(outputs, targets):
                    iid = target["image_id"].reshape(1).cpu()
                    predictions.append({"image_id": iid,
                                        "boxes": out["boxes"].detach().cpu().float().reshape(-1, 4),
                                        "labels": out["labels"].detach().cpu().long(),
                                        "scores": out["scores"].detach().cpu().float()})
                    ground_truths.append({"image_id": iid,
                                          "boxes": target["boxes"].cpu().float().reshape(-1, 4),
                                          "labels": target["labels"].cpu().long()})
    finally:
        model.train(was_training)
    return predictions, ground_truths


def evaluate(model, dataloader, device="cpu", iou_thresholds=None,
             score_threshold=EVAL_SCORE_THRESHOLD, pr_score_threshold=PR_SCORE_THRESHOLD,
             pr_iou_threshold=PR_IOU_THRESHOLD, return_predictions=False) -> dict:
    """Đánh giá chuẩn của project: mAP (COCO) + Precision/Recall @IoU 0.5, score >= 0.25."""
    from src.evaluation.metrics import compute_precision_recall
    if score_threshold > pr_score_threshold:
        raise ValueError("score_threshold (mAP) phải <= pr_score_threshold")
    predictions, ground_truths = collect_predictions(model, dataloader, device, score_threshold)
    result = evaluate_map(predictions, ground_truths, iou_thresholds=iou_thresholds)
    result.update(compute_precision_recall(
        [filter_by_score(p, pr_score_threshold) for p in predictions], ground_truths, pr_iou_threshold))
    result.update(pr_score_threshold=pr_score_threshold, pr_iou_threshold=pr_iou_threshold)
    if return_predictions:                               # dùng lại cho error analysis (T02/T08)
        result.update(predictions=predictions, ground_truths=ground_truths)
    return result


def match_predictions(predictions, ground_truth, iou_threshold=0.5):
    """Greedy class-aware IoU matching for diagnostic precision/recall.

    Each input is a list of dicts: image_id, boxes (xyxy), labels; predictions
    additionally contain scores. For official mAP, use evaluate_map().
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
    """Dùng trong training/RQ1 và test_runner.evaluate_locked_test(evaluator.evaluate(model=, dataloader=, device=))."""
    def __init__(self, iou_thresholds=None, score_threshold=EVAL_SCORE_THRESHOLD,
                 pr_score_threshold=PR_SCORE_THRESHOLD, pr_iou_threshold=PR_IOU_THRESHOLD):
        self.iou_thresholds = iou_thresholds
        self.score_threshold = score_threshold
        self.pr_score_threshold = pr_score_threshold
        self.pr_iou_threshold = pr_iou_threshold

    def evaluate(self, model, dataloader, device="cpu", return_predictions=False):
        return evaluate(model, dataloader, device, self.iou_thresholds, self.score_threshold,
                        self.pr_score_threshold, self.pr_iou_threshold, return_predictions)
