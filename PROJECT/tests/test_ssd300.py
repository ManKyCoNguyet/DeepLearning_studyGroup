"""Smoke test cho SSD300 adapter (D01 - Danh).

Chạy:
    pytest tests/test_ssd300.py -q

Dùng pretrained=None để test chạy offline, không cần tải weights.
"""
import torch

from src.models.interface import DetectionModelAdapter
from src.models.ssd300 import build_ssd300


def _fake_batch(batch_size=2):
    images = torch.rand(batch_size, 3, 300, 300)
    targets = []
    for i in range(batch_size):
        targets.append({
            "boxes": torch.tensor([[30.0, 40.0, 120.0, 200.0]]),
            "labels": torch.tensor([i % 2], dtype=torch.int64),   # 0 = Drowning, 1 = Swimming
            "image_id": torch.tensor([i], dtype=torch.int64),
            "area": torch.tensor([90.0 * 160.0]),
            "iscrowd": torch.tensor([0], dtype=torch.int64),
        })
    return images, targets


def test_is_project_adapter():
    model = build_ssd300(pretrained=None)
    assert isinstance(model, DetectionModelAdapter)
    assert model.pretrained_info == "none (scratch)"


def test_train_mode_returns_loss_dict():
    model = build_ssd300(pretrained=None).train()
    images, targets = _fake_batch()
    losses = model(images, targets)
    assert set(losses) == {"bbox_regression", "classification"}
    total = sum(losses.values())
    total.backward()  # phải backward được
    assert torch.isfinite(total)


def test_eval_mode_with_targets_still_returns_loss():
    """Training engine validate_one_epoch cần loss khi model.eval()."""
    model = build_ssd300(pretrained=None).eval()
    images, targets = _fake_batch()
    with torch.no_grad():
        losses = model(images, targets)
    assert set(losses) == {"bbox_regression", "classification"}
    assert not model.training and not model.model.training  # vẫn ở eval sau khi tính loss


def test_predict_output_format():
    model = build_ssd300(pretrained=None).eval()
    images, targets = _fake_batch()
    image_ids = [t["image_id"] for t in targets]
    preds = model.predict(images, image_ids, score_threshold=0.0)
    assert len(preds) == 2
    for p, iid in zip(preds, image_ids):
        assert set(p) == {"boxes", "labels", "scores", "image_id"}
        assert p["boxes"].ndim == 2 and p["boxes"].shape[1] == 4
        assert len(p["boxes"]) == len(p["labels"]) == len(p["scores"])
        assert p["labels"].dtype == torch.int64
        if len(p["labels"]):
            assert p["labels"].min() >= 0 and p["labels"].max() <= 1   # id lớp của nhóm
            assert p["scores"].min() >= 0 and p["scores"].max() <= 1
            assert p["boxes"].max() <= 300 + 1  # mặc định box theo ảnh đầu vào 300
        assert int(p["image_id"]) == int(iid)


def test_predict_without_image_ids_and_list_input():
    """Evaluator mới và measure_latency gọi predict không có image_ids, có khi truyền list ảnh."""
    model = build_ssd300(pretrained=None).eval()
    images = [torch.rand(3, 300, 300), torch.rand(3, 300, 300)]
    preds = model.predict(images, score_threshold=0.0)
    assert len(preds) == 2
    assert preds[0]["image_id"] is None


def test_predict_box_scale():
    """Mặc định giữ box hệ 300; to_original_size=True thì nhân 640/300 (cho demo)."""
    model = build_ssd300(pretrained=None).eval()
    fake_out = [{"boxes": torch.tensor([[30.0, 60.0, 150.0, 300.0]]),
                 "labels": torch.tensor([1]), "scores": torch.tensor([0.9])}]
    model.model.forward = lambda images, targets=None: fake_out   # bỏ qua mạng thật
    images = torch.rand(1, 3, 300, 300)

    pred = model.predict(images, [torch.tensor([7])], score_threshold=0.5)[0]
    assert torch.allclose(pred["boxes"], torch.tensor([[30.0, 60.0, 150.0, 300.0]]))
    assert pred["labels"].tolist() == [0]   # nhãn SSD 1 -> lớp 0 (Drowning)

    pred = model.predict(images, [torch.tensor([7])], score_threshold=0.5, to_original_size=True)[0]
    assert torch.allclose(pred["boxes"], torch.tensor([[64.0, 128.0, 320.0, 640.0]]))


def test_state_dict_roundtrip():
    a = build_ssd300(pretrained=None)
    b = build_ssd300(pretrained=None)
    b.load_state_dict(a.state_dict())
    for (k1, v1), (k2, v2) in zip(a.state_dict().items(), b.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
