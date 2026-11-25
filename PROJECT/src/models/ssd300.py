"""D01 - SSD300 adapter (owner: Danh). Dùng SSD300-VGG16 của torchvision.

    model = build_ssd300(pretrained="coco")   # "coco" | "imagenet" | None
    losses = model(images, targets)
    preds = model.predict(images)                          # box theo ảnh 300 (dùng cho evaluator)
    preds = model.predict(images, to_original_size=True)   # box theo ảnh gốc 640 (dùng cho demo)

Lưu ý: nhãn +1 khi train vì SSD dùng 0 làm nền.
"""
from __future__ import annotations

import torch
import torchvision
from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
from torchvision.models.detection._utils import retrieve_out_channels
from torchvision.models.detection.ssd import SSDClassificationHead
from torchvision.models.vgg import VGG16_Weights

from src.models.interface import (DEFAULT_SCORE_THRESHOLD, NUM_CLASSES, DetectionModelAdapter,
                                  validate_image_ids, validate_images, validate_targets)

IMAGE_SIZE = 300       # SSD300 nhận ảnh 300x300
ORIGINAL_SIZE = 640    # ảnh dataset đều 640x640 (đã kiểm tra trong data audit)


class SSD300Adapter(DetectionModelAdapter):
    """Bọc torchvision SSD300 theo interface chung (src/models/interface.py)."""

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: str | None = "coco",
                 original_size: int = ORIGINAL_SIZE, score_thresh: float = 0.001,
                 nms_thresh: float = 0.45, detections_per_img: int = 100,
                 trainable_backbone_layers: int | None = None) -> None:
        super().__init__()
        self.num_classes = num_classes          # số lớp của nhóm, KHÔNG tính nền
        self.pretrained = pretrained
        self.original_size = original_size

        # Các tham số hậu xử lý của SSD. score_thresh để thấp vì mAP cần cả box score thấp;
        # ngưỡng 0.25 khi demo được lọc lại trong predict().
        kwargs = dict(score_thresh=score_thresh, nms_thresh=nms_thresh,
                      detections_per_img=detections_per_img,
                      trainable_backbone_layers=trainable_backbone_layers)

        if pretrained == "coco":
            weights = SSD300_VGG16_Weights.COCO_V1
            # weights COCO có 91 lớp nên phải tạo đúng 91 lớp rồi mới thay head
            self.model = ssd300_vgg16(weights=weights, **kwargs)
            in_channels = retrieve_out_channels(self.model.backbone, (IMAGE_SIZE, IMAGE_SIZE))
            num_anchors = self.model.anchor_generator.num_anchors_per_location()
            self.model.head.classification_head = SSDClassificationHead(
                in_channels, num_anchors, num_classes + 1)   # +1 cho nền
            self.pretrained_info = f"torchvision {torchvision.__version__} SSD300_VGG16_Weights.COCO_V1"
        elif pretrained == "imagenet":
            self.model = ssd300_vgg16(weights=None, weights_backbone=VGG16_Weights.IMAGENET1K_FEATURES,
                                      num_classes=num_classes + 1, **kwargs)
            self.pretrained_info = f"torchvision {torchvision.__version__} VGG16_Weights.IMAGENET1K_FEATURES (backbone)"
        elif pretrained is None:
            self.model = ssd300_vgg16(weights=None, weights_backbone=None,
                                      num_classes=num_classes + 1, **kwargs)
            self.pretrained_info = "none (scratch)"
        else:
            raise ValueError(f"pretrained phải là 'coco', 'imagenet' hoặc None, nhận {pretrained!r}")

    # ------------------------------------------------------------------
    def _to_ssd_targets(self, targets):
        """Đổi target của nhóm sang target của torchvision SSD (nhãn +1 vì 0 là nền)."""
        ssd_targets = []
        for t in targets:
            ssd_targets.append({"boxes": t["boxes"], "labels": t["labels"] + 1})
        return ssd_targets

    def forward(self, images, targets=None):
        """Train (hoặc validate có targets): trả dict loss.

        Loss của torchvision SSD: {"bbox_regression": ..., "classification": ...}
        """
        validate_images(images)
        image_list = list(images)

        if targets is None:
            # không có targets thì chỉ trả detections thô (hệ toạ độ 300)
            return self.model(image_list)

        validate_targets(targets, images.shape[0])
        ssd_targets = self._to_ssd_targets(targets)

        if self.training:
            return self.model(image_list, ssd_targets)

        # Đang eval mà có targets -> engine cần val_loss. Tạm bật train() để SSD tính loss,
        # xong trả lại eval(). Engine đã bọc torch.no_grad() nên không tính gradient.
        self.model.train()
        try:
            losses = self.model(image_list, ssd_targets)
        finally:
            self.model.eval()
        return losses

    @torch.no_grad()
    def predict(self, images, image_ids=None, score_threshold: float = DEFAULT_SCORE_THRESHOLD,
                to_original_size: bool = False):
        """Dự đoán theo interface: list dict boxes (xyxy), labels, scores, image_id.

        - Mặc định box ở hệ toạ độ ảnh đầu vào (300x300), giống box của dataloader,
          vì evaluator mới của Tiến so dự đoán với target của dataloader.
        - to_original_size=True: nhân box về ảnh gốc 640x640 (dùng cho demo D04).
        - image_ids có thể bỏ trống (evaluator mới và measure_latency không truyền).
        """
        if isinstance(images, (list, tuple)):     # measure_latency truyền list ảnh [3,H,W]
            images = torch.stack(list(images))
        validate_images(images)
        if image_ids is None:
            image_ids = [None] * images.shape[0]
        else:
            validate_image_ids(image_ids, images.shape[0])

        was_training = self.training
        self.eval()
        outputs = self.model(list(images))
        if was_training:
            self.train()

        # tỉ lệ đổi box từ ảnh đầu vào (vd 300x300) về ảnh gốc (640x640), chỉ dùng khi demo
        in_h, in_w = images.shape[-2], images.shape[-1]
        scale = torch.tensor([self.original_size / in_w, self.original_size / in_h,
                              self.original_size / in_w, self.original_size / in_h],
                             device=images.device)

        predictions = []
        for out, image_id in zip(outputs, image_ids):
            keep = (out["scores"] >= score_threshold) & (out["labels"] > 0)  # bỏ nhãn nền
            boxes = out["boxes"][keep]
            if to_original_size:
                boxes = boxes * scale
            predictions.append({
                "boxes": boxes,
                "labels": out["labels"][keep] - 1,        # trả về id lớp của nhóm (0/1)
                "scores": out["scores"][keep],
                "image_id": image_id,
            })
        return predictions


def build_ssd300(params: dict | None = None, **kwargs) -> SSD300Adapter:
    """Tạo SSD300 từ dict config (mục `model` trong configs/baselines/ssd300.yaml).

    Ví dụ:
        build_ssd300({"pretrained": "coco"})
        build_ssd300(pretrained=None)   # Scratch cho RQ2
    """
    params = dict(params or {})
    params.update(kwargs)
    pretrained = params.get("pretrained", "coco")
    if pretrained is True:       # config cũ ghi pretrained: true
        pretrained = "coco"
    if pretrained is False:
        pretrained = None
    return SSD300Adapter(
        num_classes=params.get("num_classes", NUM_CLASSES),
        pretrained=pretrained,
        original_size=params.get("original_size", ORIGINAL_SIZE),
        score_thresh=params.get("score_thresh", 0.001),
        nms_thresh=params.get("nms_thresh", 0.45),
        detections_per_img=params.get("detections_per_img", 100),
        trainable_backbone_layers=params.get("trainable_backbone_layers"),
    )
