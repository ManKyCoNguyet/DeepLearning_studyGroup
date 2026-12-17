"""T01 - Kiểm thử evaluator chung bằng dummy predictions (tiêu chí nghiệm thu HB-07).

Mỗi test dùng dữ liệu giả có đáp án biết trước, không cần ảnh thật hay model thật.
Yêu cầu: torch, torchvision, pycocotools.

Ví dụ chạy:
    pytest tests/test_metrics.py -q
"""
import pytest
import torch

from src.evaluation.evaluator import Evaluator, evaluate_map, match_predictions
from src.evaluation.metrics import (
    compute_precision_recall, count_parameters, latency_to_fps, measure_latency, profile_model,
)


def _batch():
    """2 ảnh, 3 người: ảnh 1 có 1 Drowning; ảnh 2 có 1 Swimming + 1 Drowning."""
    images = torch.rand(2, 3, 64, 64)
    targets = [
        {"image_id": torch.tensor([1]), "boxes": torch.tensor([[5., 5, 30, 40]]), "labels": torch.tensor([0])},
        {"image_id": torch.tensor([2]), "boxes": torch.tensor([[10., 8, 50, 60], [0., 0, 20, 20]]),
         "labels": torch.tensor([1, 0])},
    ]
    return images, targets


class OracleModel(torch.nn.Module):
    """predict() trả lại đúng ground truth (tùy chọn bỏ box cuối / đổi lớp / dịch box).

    Không định nghĩa forward(): nếu evaluator hay measure_latency gọi model(images)
    thay vì predict(), test sẽ lỗi — đúng contract của adapter.
    """

    def __init__(self, targets, drop_last_box=False, flip_class=False, shift=0.0):
        super().__init__()
        self.layer = torch.nn.Linear(2, 2)                 # 6 tham số để test count_parameters
        self.targets, self.drop, self.flip, self.shift = targets, drop_last_box, flip_class, shift

    def predict(self, images, score_threshold=0.25):
        out = []
        for t in self.targets:
            n = len(t["labels"]) - (1 if self.drop and len(t["labels"]) > 1 else 0)
            labels = t["labels"][:n]
            out.append({"boxes": t["boxes"][:n] + self.shift,
                        "labels": 1 - labels if self.flip else labels,
                        "scores": torch.full((n,), 0.9)})
        return out


def _evaluate(model, images, targets):
    return Evaluator().evaluate(model, [(images, targets)])


# ---------------------------------------------------------------- mAP qua Evaluator
def test_perfect_prediction_gives_map_one():
    images, targets = _batch()
    r = _evaluate(OracleModel(targets), images, targets)
    assert r["map_50"] == pytest.approx(1.0)
    assert r["map_50_95"] == pytest.approx(1.0)
    assert r["ap_50_Drowning"] == pytest.approx(1.0)
    assert r["ap_50_Swimming"] == pytest.approx(1.0)
    assert r["precision"] == 1.0 and r["recall"] == 1.0
    assert r["num_images"] == 2 and r["num_gt_boxes"] == 3


def test_missing_one_box_lowers_recall_and_map():
    images, targets = _batch()
    r = _evaluate(OracleModel(targets, drop_last_box=True), images, targets)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["precision"] == 1.0
    # Drowning: 2 người, tìm được 1 -> AP ~ 51/101 (nội suy 101 điểm COCO); Swimming: AP = 1
    assert r["ap_50_Drowning"] == pytest.approx(51 / 101, abs=1e-6)
    assert r["ap_50_Swimming"] == pytest.approx(1.0)
    assert r["map_50"] == pytest.approx((51 / 101 + 1) / 2, abs=1e-6)


def test_wrong_class_gives_zero_and_na():
    images, targets = _batch()
    r = _evaluate(OracleModel(targets[:1], flip_class=True), images[:1], targets[:1])
    assert r["map_50"] == 0.0
    assert r["ap_50_Drowning"] == 0.0
    assert r["ap_50_Swimming"] is None                 # không có Swimming thật -> NA, không ghi 0
    assert r["precision"] == 0.0 and r["recall"] == 0.0


def test_badly_localized_box_is_not_a_match():
    images, targets = _batch()
    r = _evaluate(OracleModel(targets[:1], shift=20.0), images[:1], targets[:1])  # IoU < 0.5
    assert r["map_50"] == 0.0
    assert r["recall"] == 0.0


def test_return_predictions_for_error_analysis():
    images, targets = _batch()
    r = Evaluator().evaluate(OracleModel(targets), [(images, targets)], return_predictions=True)
    assert len(r["predictions"]) == len(r["ground_truths"]) == 2
    assert [int(p["image_id"]) for p in r["predictions"]] == [1, 2]   # image_id lấy từ target


# ---------------------------------------------------------------- evaluate_map trực tiếp
def _empty_predictions(targets):
    return [{"image_id": t["image_id"], "boxes": torch.zeros(0, 4),
             "labels": torch.zeros(0, dtype=torch.long), "scores": torch.zeros(0)} for t in targets]


def test_no_predictions_gives_zero():
    _, targets = _batch()
    r = evaluate_map(_empty_predictions(targets), targets)
    assert r["map_50_95"] == 0.0 and r["map_50"] == 0.0
    assert r["num_pred_boxes"] == 0


def test_no_ground_truth_gives_na():
    _, targets = _batch()
    no_gt = [{**t, "boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)} for t in targets]
    r = evaluate_map(_empty_predictions(targets), no_gt)
    assert r["map_50_95"] is None and r["map_50"] is None


def test_custom_iou_thresholds_without_050():
    _, targets = _batch()
    oracle = [{**t, "scores": torch.ones(len(t["labels"]))} for t in targets]
    r = evaluate_map(oracle, targets, iou_thresholds=[0.75])
    assert r["map_50_95"] == pytest.approx(1.0)        # trung bình trên các ngưỡng được truyền
    assert r["map_50"] is None                         # 0.5 không có trong danh sách -> NA


def test_duplicate_image_id_rejected():
    _, targets = _batch()
    with pytest.raises(ValueError):
        evaluate_map([], [targets[0], targets[0]])


# ---------------------------------------------------------------- Precision / Recall
def test_precision_recall_counts():
    _, targets = _batch()
    preds = [{**t, "scores": torch.ones(len(t["labels"]))} for t in targets]
    assert match_predictions(preds, targets) == {"tp": 3, "fp": 0, "fn": 0}
    r = compute_precision_recall(preds, targets)
    assert r["precision"] == 1.0 and r["recall"] == 1.0 and r["f1"] == 1.0


def test_f1_with_missed_box():
    images, targets = _batch()
    r = _evaluate(OracleModel(targets, drop_last_box=True), images, targets)
    assert r["f1"] == pytest.approx(0.8)               # P = 1, R = 2/3 -> F1 = 2PR/(P+R) = 0.8


def test_precision_is_na_without_predictions():
    _, targets = _batch()
    r = compute_precision_recall(_empty_predictions(targets), targets)
    assert r["precision"] is None                      # không có dự đoán -> không xác định
    assert r["recall"] == 0.0
    assert r["f1"] is None


# ---------------------------------------------------------------- latency / params
def test_latency_uses_predict_and_params():
    images, targets = _batch()
    model = OracleModel(targets)
    assert measure_latency(model, [images[0]], warmup=1, repeats=2) > 0
    assert count_parameters(model) == 6
    for p in model.parameters():
        p.requires_grad = False
    assert count_parameters(model, trainable_only=True) == 0


def test_profile_model_keys():
    images, targets = _batch()
    stats = profile_model(OracleModel(targets), images[0], warmup=1, repeats=2)
    assert {"latency_ms_per_image", "fps", "num_params", "num_trainable_params"} <= set(stats)
    assert stats["fps"] == pytest.approx(1000.0 / stats["latency_ms_per_image"])


def test_latency_to_fps():
    """Một ảnh mất 100 ms tương đương xấp xỉ 10 FPS."""
    assert latency_to_fps(100) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        latency_to_fps(0)
