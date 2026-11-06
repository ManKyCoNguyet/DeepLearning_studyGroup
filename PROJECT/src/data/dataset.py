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
        """Đọc ảnh và nhãn; cần hoàn thiện theo schema COCO đã chốt của nhóm."""
        raise NotImplementedError("Cần ánh xạ annotation COCO sang target chuẩn.")
