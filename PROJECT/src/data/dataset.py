"""Dataset đọc ảnh và nhãn phát hiện đối tượng theo định dạng COCO.

Ví dụ:
    dataset = DrowningDetectionDataset("data/processed/images", annotations, image_ids)
    image, target = dataset[0]

Quy ước target dùng chung:
    boxes: tensor N x 4 theo thứ tự (x_min, y_min, x_max, y_max).
    labels: tensor N chứa mã lớp dạng số nguyên.
"""
from pathlib import Path
from typing import Any
from torch.utils.data import Dataset

class DrowningDetectionDataset(Dataset):
    """Đọc ảnh và bounding box tương ứng từ annotation COCO."""

    def __init__(self, image_root: str | Path, annotations: dict[str, Any],
                 image_ids: list[int], transforms=None) -> None:
        """Khởi tạo dataset với thư mục ảnh, annotation và danh sách image_id."""
        self.image_root = Path(image_root)
        self.annotations = annotations
        self.image_ids = image_ids
        self.transforms = transforms

    def __len__(self) -> int:
        """Trả về số ảnh thuộc partition hiện tại."""
        return len(self.image_ids)

    def __getitem__(self, index: int):
        """Read image and COCO annotations; return RGB tensor and xyxy target."""
        import torch
        from PIL import Image
        image_id = self.image_ids[index]
        image_info = next((x for x in self.annotations["images"] if x["id"] == image_id), None)
        if image_info is None:
            raise KeyError(f"image_id {image_id} not found in COCO images")
        image_path = self.image_root / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        image_tensor = torch.from_numpy(__import__("numpy").array(image)).permute(2, 0, 1).float() / 255.0
        anns = [a for a in self.annotations.get("annotations", []) if a["image_id"] == image_id]
        boxes, labels = [], []
        for ann in anns:
            x, y, w, h = map(float, ann["bbox"])  # COCO xywh -> internal xyxy
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
                raise ValueError(f"Invalid bbox in annotation {ann.get('id')}")
            boxes.append([x, y, x + w, y + h])
            labels.append(int(ann["category_id"]))
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor(labels, dtype=torch.int64),
                  "image_id": torch.tensor([image_id], dtype=torch.int64)}
        if self.transforms is not None:
            image_tensor, target = self.transforms(image_tensor, target)
        return image_tensor, target
