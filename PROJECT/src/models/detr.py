"""T04 - DETR adapter (owner: Tiến). HuggingFace facebook/detr-resnet-50, theo interface.py.

Ví dụ:
    model = build_detr({"model": {"pretrained": True}})
    losses = model(images, targets)                 # train/val: {"loss_detr": Tensor}
    preds = model.predict(images, score_threshold=0.25)
Nhãn: dùng thẳng 0 = Drowning, 1 = Swimming (Dataset label_offset = 0); DETR tự thêm lớp "no-object".
Ảnh vào trong [0, 1] (transforms không Normalize); adapter tự chuẩn hóa theo ImageNet.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

import torch
from torch import Tensor
from transformers import DetrConfig, DetrForObjectDetection

from src.models.interface import (
    CLASS_NAMES, DEFAULT_SCORE_THRESHOLD, NUM_CLASSES, DetectionModelAdapter, DetectionPrediction,
    DetectionTarget, LossDict, validate_image_ids, validate_images, validate_targets,
)

CHECKPOINT = "facebook/detr-resnet-50"
REVISION = "no_timm"  # backbone torchvision, không cần cài timm
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DETRAdapter(DetectionModelAdapter):
    def __init__(self, detr: DetrForObjectDetection, meta: Optional[dict] = None) -> None:
        super().__init__()
        self.detr = detr
        self.meta = meta or {}
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def _prepare(self, images: Union[Tensor, Sequence[Tensor]]) -> Tensor:
        if not isinstance(images, Tensor):
            images = torch.stack(list(images))
        validate_images(images)
        return (images - self.mean) / self.std

    @staticmethod
    def _to_detr_labels(targets: List[DetectionTarget], h: int, w: int) -> list[dict]:
        """xyxy pixel -> cxcywh chuẩn hóa [0, 1] (định dạng DETR cần)."""
        out = []
        for t in targets:
            b = t["boxes"].float()
            cxcywh = torch.stack([(b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h,
                                  (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / h], dim=1)
            out.append({"class_labels": t["labels"].long(), "boxes": cxcywh})
        return out

    def forward(self, images: Tensor, targets: List[DetectionTarget] | None = None) -> LossDict:
        if targets is None:
            raise ValueError("forward() cần targets để trả loss. Dùng predict() để suy luận.")
        x = self._prepare(images)
        validate_targets(targets, x.shape[0])
        if any(len(t["labels"]) and int(t["labels"].max()) >= NUM_CLASSES for t in targets):
            raise ValueError("labels phải thuộc [0, NUM_CLASSES); Dataset của DETR phải dùng label_offset=0")
        h, w = x.shape[-2:]
        # HF DETR trả loss cả khi eval() nếu có labels -> engine lấy được val_loss
        out = self.detr(pixel_values=x, labels=self._to_detr_labels(targets, h, w))
        return {"loss_detr": out.loss}                    # đã gồm trọng số CE + L1 + GIoU (+ aux)

    @torch.no_grad()
    def predict(self, images, image_ids: Optional[Sequence[Tensor]] = None,
                score_threshold: float = DEFAULT_SCORE_THRESHOLD) -> List[DetectionPrediction]:
        x = self._prepare(images)
        if image_ids is not None:
            validate_image_ids(image_ids, x.shape[0])
        was_training = self.training
        self.eval()
        try:
            out = self.detr(pixel_values=x)
        finally:
            self.train(was_training)
        h, w = x.shape[-2:]
        scores, labels = out.logits.softmax(-1)[..., :-1].max(-1)   # bỏ lớp no-object cuối
        cx, cy, bw, bh = out.pred_boxes.unbind(-1)
        boxes = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h,
                             (cx + bw / 2) * w, (cy + bh / 2) * h], dim=-1)
        boxes = torch.min(boxes.clamp(min=0), boxes.new_tensor([w, h, w, h]))
        results = []
        for i in range(x.shape[0]):
            keep = scores[i] >= score_threshold
            iid = (image_ids[i].reshape(1).to(boxes.device, torch.int64) if image_ids is not None
                   else torch.full((1,), -1, dtype=torch.int64, device=boxes.device))
            results.append({"boxes": boxes[i][keep].float(), "labels": labels[i][keep].long(),
                            "scores": scores[i][keep].float(), "image_id": iid})
        return results


def build_detr(cfg: Union[dict, str, Path, None] = None, **overrides: Any) -> DETRAdapter:
    """Dựng DETRAdapter. cfg: dict/yaml (đọc mục `model`). pretrained=False -> train from scratch (RQ2)."""
    if isinstance(cfg, (str, Path)):
        import yaml
        cfg = yaml.safe_load(Path(cfg).read_text(encoding="utf-8"))
    m = {"pretrained": True, "num_classes": NUM_CLASSES, "auxiliary_loss": True,
         **((cfg or {}).get("model", {})), **overrides}
    if int(m["num_classes"]) != NUM_CLASSES:
        raise ValueError(f"num_classes={m['num_classes']} khác NUM_CLASSES={NUM_CLASSES}")
    # Sửa config.json trên hub trước khi dựng: transformers >= 5 kiểm tra kiểu nghiêm ngặt
    # và config bản no_timm có "dilation": null -> StrictDataclassFieldValidationError.
    conf, _ = DetrConfig.get_config_dict(CHECKPOINT, revision=REVISION)
    conf.update(dilation=bool(conf.get("dilation") or False),
                auxiliary_loss=bool(m["auxiliary_loss"]),
                use_pretrained_backbone=bool(m["pretrained"]),
                id2label={i: n for i, n in CLASS_NAMES.items()},
                label2id={n: i for i, n in CLASS_NAMES.items()})
    conf.pop("num_labels", None)
    config = DetrConfig.from_dict(conf)
    if m["pretrained"]:
        detr = DetrForObjectDetection.from_pretrained(CHECKPOINT, revision=REVISION, config=config,
                                                      ignore_mismatched_sizes=True)  # head 91 lớp -> 2 lớp
    else:
        # shortcut: scratch = khởi tạo ngẫu nhiên cả backbone; kiểm tra lại khi chạy RQ2
        detr = DetrForObjectDetection(config)
    import transformers
    meta = {"architecture": "detr-resnet-50", "pretrained": bool(m["pretrained"]),
            "source": f"{CHECKPOINT}@{REVISION}", "auxiliary_loss": bool(m["auxiliary_loss"]),
            "transformers_version": transformers.__version__, "torch_version": torch.__version__}
    return DETRAdapter(detr, meta)
