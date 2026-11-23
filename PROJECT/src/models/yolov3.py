"""
P02 - YOLOv3 classic adapter cho Pool Drowning Detection.

Backend:
    https://github.com/ultralytics/yolov3 (YOLOv3 classic)

Contract:
    - Input images: Tensor [B, 3, H, W], RGB float32 trong [0, 1].
    - Targets: list[dict], boxes xyxy pixel tuyệt đối, labels zero-based {0, 1}.
    - forward(images, targets): LossDict scalar Tensor, dùng được cả train và validation.
    - predict(...): list DetectionPrediction với boxes xyxy, labels zero-based, scores.

Khởi tạo:
    model = build_yolov3("configs/baselines/yolov3.yaml")
    # Hoặc:
    model = YOLOv3Adapter(num_classes=2, pretrained=True)

Đường dẫn backend mặc định:
    /kaggle/working/yolov3_repo
Có thể ghi đè bằng biến môi trường YOLOV3_REPO.
"""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import yaml
from torch import Tensor

from src.models.interface import (
    DEFAULT_SCORE_THRESHOLD,
    NUM_CLASSES,
    DetectionModelAdapter,
    DetectionPrediction,
    DetectionTarget,
    LossDict,
    validate_image_ids,
    validate_images,
    validate_targets,
)

DEFAULT_CONFIG_PATH = Path("configs/baselines/yolov3.yaml")
DEFAULT_REPO_DIR = Path(os.environ.get("YOLOV3_REPO", "/kaggle/working/yolov3_repo"))
DEFAULT_IMAGE_SIZE = 640
DEFAULT_NMS_IOU = 0.45
DEFAULT_MAX_DETECTIONS = 100


def _load_config(cfg: Union[dict, str, Path, None]) -> Dict[str, Any]:
    """Đọc YAML/dict; chuẩn hóa cấu hình đầy đủ của project."""
    if cfg is None:
        cfg = DEFAULT_CONFIG_PATH
    if isinstance(cfg, dict):
        return dict(cfg)
    path = Path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy YOLOv3 config: {path}")
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise TypeError("YOLOv3 config phải là YAML mapping/dict.")
    return loaded


def _resolve_backend_path(value: Union[str, Path], repo_dir: Path) -> Path:
    """Resolve path tương đối theo thư mục backend."""
    path = Path(value)
    return path if path.is_absolute() else repo_dir / path


def _load_backend_modules(repo_dir: Path):
    """Nạp các module từ repository YOLOv3 classic."""
    repo_dir = repo_dir.resolve()
    if not (repo_dir / "models" / "yolo.py").is_file():
        raise FileNotFoundError(
            f"Không tìm thấy YOLOv3 classic backend tại {repo_dir}. "
            "Hãy clone ultralytics/yolov3 vào /kaggle/working/yolov3_repo."
        )
    repo_text = str(repo_dir)
    if repo_text in sys.path:
        sys.path.remove(repo_text)
    sys.path.insert(0, repo_text)

    # Các package upstream dùng tên top-level models/utils. Xóa cache cùng tên
    # nếu chúng đã được import từ một repository khác trong kernel hiện tại.
    for name in ("models", "utils"):
        module = sys.modules.get(name)
        module_file = getattr(module, "__file__", "") if module else ""
        if module_file and not str(module_file).startswith(repo_text):
            for key in list(sys.modules):
                if key == name or key.startswith(name + "."):
                    del sys.modules[key]

    from models.yolo import Model
    from utils.loss import ComputeLoss
    from utils.general import non_max_suppression

    return Model, ComputeLoss, non_max_suppression


class YOLOv3Adapter(DetectionModelAdapter):
    """Adapter YOLOv3 classic, tuân thủ DetectionModelAdapter."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        *,
        repo_dir: Union[str, Path] = DEFAULT_REPO_DIR,
        model_config: Union[str, Path] = "models/yolov3.yaml",
        weights_path: Union[str, Path] = "yolov3.pt",
        hyp_path: Union[str, Path] = "data/hyps/hyp.scratch-low.yaml",
        image_size: int = DEFAULT_IMAGE_SIZE,
        nms_iou_threshold: float = DEFAULT_NMS_IOU,
        max_detections: int = DEFAULT_MAX_DETECTIONS,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        if num_classes != NUM_CLASSES:
            raise ValueError(f"Dự án yêu cầu num_classes={NUM_CLASSES}, nhận {num_classes}.")
        if image_size <= 0:
            raise ValueError("image_size phải > 0.")
        if not 0.0 < nms_iou_threshold <= 1.0:
            raise ValueError("nms_iou_threshold phải thuộc (0, 1].")
        if max_detections < 1:
            raise ValueError("max_detections phải >= 1.")

        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.repo_dir = Path(repo_dir).resolve()
        self.image_size = int(image_size)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.max_detections = int(max_detections)

        Model, ComputeLoss, nms_fn = _load_backend_modules(self.repo_dir)
        model_yaml = _resolve_backend_path(model_config, self.repo_dir)
        hyp_yaml = _resolve_backend_path(hyp_path, self.repo_dir)
        if not model_yaml.is_file():
            raise FileNotFoundError(f"Không tìm thấy model YAML: {model_yaml}")
        if not hyp_yaml.is_file():
            raise FileNotFoundError(f"Không tìm thấy YOLOv3 hyp YAML: {hyp_yaml}")

        # Model() ghi đè nc=80 trong YAML thành số lớp của bài toán.
        detector = Model(cfg=str(model_yaml), ch=3, nc=self.num_classes)
        with hyp_yaml.open("r", encoding="utf-8") as f:
            detector.hyp = yaml.safe_load(f) or {}
        detector.gr = 1.0

        weights_file = _resolve_backend_path(weights_path, self.repo_dir)
        compatible_tensors = 0
        total_checkpoint_tensors = 0
        if self.pretrained:
            if not weights_file.is_file():
                raise FileNotFoundError(
                    f"Không tìm thấy pretrained checkpoint: {weights_file}. "
                    "Đặt yolov3.pt vào thư mục backend hoặc cập nhật weights_path."
                )
            try:
                checkpoint = torch.load(
                    weights_file, map_location="cpu", weights_only=False
                )
            except TypeError:  # tương thích PyTorch cũ
                checkpoint = torch.load(weights_file, map_location="cpu")

            source_model = checkpoint.get("model") if isinstance(checkpoint, dict) else None
            if source_model is not None and hasattr(source_model, "float"):
                source_state = source_model.float().state_dict()
            elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                source_state = checkpoint["state_dict"]
            elif isinstance(checkpoint, dict):
                source_state = checkpoint
            else:
                raise TypeError("Định dạng checkpoint YOLOv3 không được hỗ trợ.")

            target_state = detector.state_dict()
            compatible = {
                key: value.float() if isinstance(value, Tensor) and value.is_floating_point() else value
                for key, value in source_state.items()
                if key in target_state
                and isinstance(value, Tensor)
                and target_state[key].shape == value.shape
            }
            total_checkpoint_tensors = len(source_state)
            compatible_tensors = len(compatible)
            if compatible_tensors == 0:
                raise RuntimeError(
                    "Không có tensor pretrained nào tương thích với kiến trúc YOLOv3 hiện tại."
                )
            missing, unexpected = detector.load_state_dict(compatible, strict=False)
        else:
            missing, unexpected = [], []

        self.detector = detector
        self.compute_loss = ComputeLoss(self.detector)
        self._nms = nms_fn
        if device is not None:
            self.to(torch.device(device))

        self.meta: Dict[str, Any] = {
            "architecture": "yolov3",
            "backend": "ultralytics/yolov3 classic",
            "repo_dir": str(self.repo_dir),
            "model_config": str(model_yaml),
            "hyp_path": str(hyp_yaml),
            "weights_path": str(weights_file) if self.pretrained else None,
            "pretrained": self.pretrained,
            "num_classes": self.num_classes,
            "image_size": self.image_size,
            "nms_iou_threshold": self.nms_iou_threshold,
            "max_detections": self.max_detections,
            "compatible_pretrained_tensors": compatible_tensors,
            "checkpoint_tensors": total_checkpoint_tensors,
            "num_parameters": sum(p.numel() for p in detector.parameters()),
        }

    @staticmethod
    def _as_batch(images: Union[Tensor, Sequence[Tensor]]) -> Tensor:
        if isinstance(images, Tensor):
            validate_images(images)
            batch = images
        elif isinstance(images, (list, tuple)) and len(images) > 0:
            if any(not isinstance(im, Tensor) or im.ndim != 3 or im.shape[0] != 3 for im in images):
                raise ValueError("Mỗi phần tử images phải là Tensor [3,H,W].")
            shapes = {tuple(im.shape) for im in images}
            if len(shapes) != 1:
                raise ValueError("YOLOv3 yêu cầu các ảnh trong batch cùng kích thước.")
            batch = torch.stack(list(images), dim=0)
            validate_images(batch)
        else:
            raise TypeError("images phải là Tensor [B,3,H,W] hoặc list Tensor [3,H,W].")
        if not batch.is_floating_point():
            raise TypeError("images phải là tensor float trong [0,1].")
        if not torch.isfinite(batch).all():
            raise ValueError("images chứa NaN hoặc Inf.")
        return batch

    @staticmethod
    def _targets_to_yolo(
        targets: List[DetectionTarget],
        image_size: tuple[int, int],
        device: torch.device,
    ) -> Tensor:
        """Đổi xyxy pixel -> [image_index, class, x_center, y_center, w, h] chuẩn hóa."""
        height, width = image_size
        rows = []
        for image_index, target in enumerate(targets):
            boxes = target["boxes"].to(device=device, dtype=torch.float32).reshape(-1, 4)
            labels = target["labels"].to(device=device, dtype=torch.int64).reshape(-1)
            if boxes.shape[0] != labels.shape[0]:
                raise ValueError(f"targets[{image_index}]: số boxes và labels không khớp.")
            if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= NUM_CLASSES):
                raise ValueError("YOLOv3 target labels phải là 0=Drowning, 1=Swimming.")
            if boxes.numel():
                x1, y1, x2, y2 = boxes.unbind(dim=1)
                if not torch.isfinite(boxes).all():
                    raise ValueError(f"targets[{image_index}] boxes chứa NaN/Inf.")
                if (x2 <= x1).any() or (y2 <= y1).any():
                    raise ValueError(f"targets[{image_index}] có bbox rỗng/âm.")
                xc = ((x1 + x2) * 0.5) / width
                yc = ((y1 + y2) * 0.5) / height
                bw = (x2 - x1) / width
                bh = (y2 - y1) / height
                row = torch.stack(
                    [torch.full_like(xc, image_index), labels.to(torch.float32), xc, yc, bw, bh],
                    dim=1,
                )
                rows.append(row)
        if rows:
            return torch.cat(rows, dim=0).to(device=device, dtype=torch.float32)
        return torch.zeros((0, 6), device=device, dtype=torch.float32)

    @contextlib.contextmanager
    def _raw_prediction_mode(self):
        """Lấy raw feature maps trong eval mà không bật BN/augmentation train mode."""
        modules = [self.detector]
        # Model.forward kiểm tra cờ training của Model, còn Detect.forward
        # cũng kiểm tra cờ training riêng của detection head cuối.
        detect_head = self.detector.model[-1]
        if detect_head is not self.detector:
            modules.append(detect_head)
        previous = [module.training for module in modules]
        for module in modules:
            module.training = True
        try:
            yield
        finally:
            for module, was_training in zip(modules, previous):
                module.training = was_training

    def forward(
        self,
        images: Tensor,
        targets: Optional[List[DetectionTarget]] = None,
    ) -> LossDict:
        batch = self._as_batch(images).to(next(self.detector.parameters()).device)
        if targets is None:
            raise ValueError("forward() cần targets để trả LossDict; dùng predict() để suy luận.")
        validate_targets(targets, batch.shape[0])
        yolo_targets = self._targets_to_yolo(
            targets, (batch.shape[-2], batch.shape[-1]), batch.device
        )

        # ComputeLoss cần raw outputs. Ở validation, chỉ bật cờ training của
        # module gốc để Model.forward trả raw feature maps; các BN vẫn giữ eval.
        ctx = contextlib.nullcontext() if self.detector.training else self._raw_prediction_mode()
        with ctx:
            # Đồng bộ device của ComputeLoss với detector.
            loss_device = batch.device
            detect_head = self.detector.model[-1]

            self.compute_loss.device = loss_device
            self.compute_loss.anchors = detect_head.anchors.to(loss_device)

            self.compute_loss.BCEcls = self.compute_loss.BCEcls.to(loss_device)
            self.compute_loss.BCEobj = self.compute_loss.BCEobj.to(loss_device)

            raw_outputs = self.detector(batch)
            total_loss, _loss_items = self.compute_loss(raw_outputs, yolo_targets)

        if total_loss.ndim != 0:
            total_loss = total_loss.sum()
        return {"total_loss": total_loss}

    @torch.no_grad()
    def predict(
        self,
        images: Union[Tensor, Sequence[Tensor]],
        image_ids: Optional[Sequence[Tensor]] = None,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> List[DetectionPrediction]:
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold phải thuộc [0,1].")
        batch = self._as_batch(images).to(next(self.detector.parameters()).device)
        if image_ids is not None:
            validate_image_ids(image_ids, batch.shape[0])

        previous_mode = self.training
        self.eval()
        try:
            inference_output = self.detector(batch)
            # YOLOv3 eval forward trả (decoded prediction, raw feature maps).
            prediction = inference_output[0] if isinstance(inference_output, (tuple, list)) else inference_output
            nms_outputs = self._nms(
                prediction,
                conf_thres=float(score_threshold),
                iou_thres=self.nms_iou_threshold,
                classes=None,
                agnostic=False,
                multi_label=False,
                max_det=self.max_detections,
            )
        finally:
            self.train(previous_mode)

        results: List[DetectionPrediction] = []
        for index, det in enumerate(nms_outputs):
            if det is None or det.numel() == 0:
                boxes = torch.zeros((0, 4), dtype=torch.float32, device=batch.device)
                scores = torch.zeros((0,), dtype=torch.float32, device=batch.device)
                labels = torch.zeros((0,), dtype=torch.int64, device=batch.device)
            else:
                boxes = det[:, :4].to(dtype=torch.float32)
                scores = det[:, 4].clamp(0, 1).to(dtype=torch.float32)
                labels = det[:, 5].to(dtype=torch.int64)
            if image_ids is None:
                image_id = torch.full((1,), -1, dtype=torch.int64, device=batch.device)
            else:
                image_id = image_ids[index].reshape(1).to(device=batch.device, dtype=torch.int64)
            results.append({
                "boxes": boxes,
                "labels": labels,
                "scores": scores,
                "image_id": image_id,
            })
        return results


def build_yolov3(
    cfg: Union[dict, str, Path, None] = None,
    *,
    repo_dir: Union[str, Path] = DEFAULT_REPO_DIR,
    **overrides: Any,
) -> YOLOv3Adapter:
    """Factory chính thức: dựng YOLOv3Adapter từ configs/baselines/yolov3.yaml."""
    full = _load_config(cfg)
    model_cfg = dict(full.get("model", full))
    model_cfg.update(overrides)

    num_classes = int(model_cfg.get("num_classes", NUM_CLASSES))
    pretrained_value = model_cfg.get("pretrained", "coco")
    pretrained = pretrained_value not in (False, None, "none", "None")

    inference_cfg = full.get("inference", {}) or {}
    return YOLOv3Adapter(
        num_classes=num_classes,
        pretrained=pretrained,
        repo_dir=repo_dir,
        model_config=model_cfg.get("model_config", "models/yolov3.yaml"),
        weights_path=model_cfg.get("weights_path", "yolov3.pt"),
        hyp_path=model_cfg.get("hyp_path", "data/hyps/hyp.scratch-low.yaml"),
        image_size=int(model_cfg.get("image_size", DEFAULT_IMAGE_SIZE)),
        nms_iou_threshold=float(inference_cfg.get("nms_iou_threshold", DEFAULT_NMS_IOU)),
        max_detections=int(inference_cfg.get("max_detections", DEFAULT_MAX_DETECTIONS)),
    )


__all__ = ["YOLOv3Adapter", "build_yolov3"]
        
