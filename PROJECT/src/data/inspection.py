"""
Kiểm tra chất lượng dữ liệu ảnh, annotation và metadata video trước huấn luyện.

Module này cung cấp ba API công khai để Nghi và các thành viên khác dùng chung:

1. ``inspect_dataset()``
   Kiểm kê file ảnh, kiểm tra ảnh có đọc được không, thống kê định dạng/kích
   thước và tùy chọn phát hiện file ảnh trùng nội dung bằng SHA256.
2. ``inspect_annotations()``
   Kiểm tra annotation COCO, phân bố lớp, ảnh không có bounding box, bbox
   không hợp lệ, ID trùng và tham chiếu image/category bị thiếu.
3. ``inspect_video_metadata()``
   Kiểm tra bảng ánh xạ image/frame với video nguồn, phát hiện mapping chưa
   xác định, chưa xác minh hoặc trùng lặp trước khi chia tập theo video.

Các hàm trả về ``dict`` để notebook EDA, script kiểm tra dữ liệu và những
module khác có thể tái sử dụng. Các hàm chỉ kiểm tra và báo cáo; không tự ý
sửa dữ liệu gốc hoặc loại bỏ annotation.

QUY TẮC QUAN TRỌNG:
    Không suy đoán ``video_id`` từ tên file ảnh. Chỉ chia tập dữ liệu theo
    video sau khi mapping đã được xác minh. Các dòng chưa xác minh phải được
    xử lý trong file mapping nguồn trước khi tạo train/validation/test split.

DEPENDENCIES:
    pip install pandas pillow

VÍ DỤ SỬ DỤNG:
    from src.data.inspection import (
        inspect_dataset, inspect_annotations, inspect_video_metadata
    )

    image_report = inspect_dataset(
        image_dir="data/raw/images",
        annotation_path="data/processed/annotations_coco.json",
        recursive=True,
        compute_hashes=False,
    )
    annotation_report = inspect_annotations(
        "data/processed/annotations_coco.json"
    )
    video_report = inspect_video_metadata(
        "data/metadata/video_mapping.csv"
    )

    if video_report["ready_for_group_split"]:
        print("Mapping đủ điều kiện để chia tập theo video_id.")
    else:
        print("Cần xử lý mapping trước khi chia tập.")
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd
from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _read_json(path: str | Path) -> dict:
    """Đọc JSON và kiểm tra dữ liệu gốc là một object."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("COCO annotation phải là JSON object.")
    return data


def inspect_dataset(
    image_dir: str | Path,
    annotation_path: Optional[str | Path] = None,
    recursive: bool = True,
    compute_hashes: bool = False,
) -> Dict[str, Any]:
    """Kiểm kê ảnh trong dataset, phát hiện ảnh lỗi và thống kê kích thước.

    Args:
        image_dir: Thư mục gốc chứa ảnh.
        annotation_path: Đường dẫn COCO JSON tùy chọn để đối chiếu số ảnh.
        recursive: Nếu True, tìm ảnh trong toàn bộ thư mục con.
        compute_hashes: Nếu True, tính SHA256 trên các ảnh đọc được để tìm
            những file có nội dung giống hệt nhau. Tùy chọn này có thể làm
            tăng thời gian chạy với dataset lớn.

    Returns:
        dict với các trường:
            image_dir: Đường dẫn thư mục ảnh.
            total_image_files: Tổng số file có phần mở rộng ảnh được hỗ trợ.
            readable_images: Số ảnh mở và xác thực được.
            unreadable_images: Số ảnh không đọc được.
            extensions: Số lượng file theo phần mở rộng.
            dimensions: Số lượng ảnh theo kích thước (width x height).
            unreadable_files: Danh sách file lỗi và thông báo lỗi.
            coco_image_count: Số ảnh trong COCO JSON, hoặc None.
            image_count_difference_vs_coco: Chênh lệch số file ảnh và COCO,
                hoặc None nếu không truyền annotation_path.
            duplicate_sha256_groups: Nhóm file trùng nội dung, hoặc None nếu
                compute_hashes=False.

    Raises:
        FileNotFoundError: Nếu image_dir không tồn tại hoặc không phải thư mục.
        ValueError: Nếu file COCO truyền vào không phải JSON object hợp lệ.

    Note:
        Hàm không xóa, di chuyển hoặc chỉnh sửa bất kỳ file ảnh nào.
    """
    base = Path(image_dir)
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {base}")

    iterator: Iterable[Path] = base.rglob("*") if recursive else base.glob("*")
    paths = sorted(p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    extensions = Counter()
    dimensions = Counter()
    unreadable = []
    hashes = defaultdict(list)

    for path in paths:
        extensions[path.suffix.lower()] += 1
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                dimensions[f"{img.width}x{img.height}"] += 1
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            unreadable.append({"file": str(path), "error": str(exc)})
            continue

        if compute_hashes:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest].append(str(path))

    duplicate_groups = [files for files in hashes.values() if len(files) > 1]
    coco_image_count = None
    if annotation_path is not None:
        coco = _read_json(annotation_path)
        coco_image_count = len(coco.get("images", []))

    return {
        "image_dir": str(base),
        "total_image_files": len(paths),
        "readable_images": sum(dimensions.values()),
        "unreadable_images": len(unreadable),
        "extensions": dict(extensions),
        "dimensions": dict(dimensions),
        "unreadable_files": unreadable,
        "coco_image_count": coco_image_count,
        "image_count_difference_vs_coco": (
            len(paths) - coco_image_count if coco_image_count is not None else None
        ),
        "duplicate_sha256_groups": duplicate_groups if compute_hashes else None,
    }


def inspect_annotations(annotation_path: str | Path) -> Dict[str, Any]:
    """Kiểm tra annotation COCO, phân bố lớp và bounding box.

    Args:
        annotation_path: Đường dẫn đến file annotation COCO JSON. File cần có
            các danh sách ``images``, ``annotations`` và ``categories``.

    Returns:
        dict với các trường:
            annotation_path: Đường dẫn file annotation.
            num_images: Tổng số ảnh được khai báo trong COCO.
            num_annotations: Tổng số annotation/bounding box.
            num_categories: Tổng số lớp đối tượng.
            categories: Danh sách category trong COCO.
            class_distribution: Số annotation theo tên lớp.
            images_without_annotations: Số ảnh không có bounding box.
            images_without_annotations_ids: ID các ảnh không có bounding box.
            bbox_per_image: Min, max và trung bình bbox trên ảnh có nhãn.
            invalid_bbox_count: Số bbox không hợp lệ.
            invalid_bboxes: Chi tiết annotation có bbox không hợp lệ.
            duplicate_image_ids: Các image ID bị trùng.
            duplicate_annotation_ids: Các annotation ID bị trùng.
            annotations_with_missing_image: ID annotation tham chiếu ảnh
                không tồn tại trong danh sách images.
            annotations_with_missing_category: ID annotation tham chiếu lớp
                không tồn tại trong danh sách categories.

    Note:
        COCO bbox có dạng ``[x_min, y_min, width, height]`` theo pixel. Hàm
        chỉ báo cáo lỗi, không tự sửa hoặc âm thầm loại annotation khỏi file.
    """
    coco = _read_json(annotation_path)
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    image_by_id = {img.get("id"): img for img in images}
    category_by_id = {cat.get("id"): cat.get("name") for cat in categories}
    image_ids = [img.get("id") for img in images]
    ann_ids = [ann.get("id") for ann in annotations]

    duplicate_image_ids = [k for k, n in Counter(image_ids).items() if n > 1]
    duplicate_annotation_ids = [k for k, n in Counter(ann_ids).items() if n > 1]

    class_counts = Counter()
    invalid_boxes = []
    missing_image_refs = []
    missing_category_refs = []
    boxes_per_image = Counter()

    for ann in annotations:
        image_id = ann.get("image_id")
        category_id = ann.get("category_id")
        if image_id not in image_by_id:
            missing_image_refs.append(ann.get("id"))
            continue
        if category_id not in category_by_id:
            missing_category_refs.append(ann.get("id"))

        class_counts[str(category_by_id.get(category_id, category_id))] += 1
        boxes_per_image[image_id] += 1

        bbox = ann.get("bbox")
        img = image_by_id[image_id]
        reason = None
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            reason = "bbox phải có 4 phần tử [x,y,width,height]"
        else:
            try:
                x, y, width, height = map(float, bbox)
                image_width = float(img["width"])
                image_height = float(img["height"])
                if width <= 0 or height <= 0:
                    reason = "width/height phải lớn hơn 0"
                elif x < 0 or y < 0 or x + width > image_width or y + height > image_height:
                    reason = "bbox nằm ngoài kích thước ảnh"
            except (TypeError, ValueError, KeyError):
                reason = "bbox hoặc kích thước ảnh không hợp lệ"

        if reason:
            invalid_boxes.append({"annotation_id": ann.get("id"), "image_id": image_id, "reason": reason})

    images_without_annotations = [img_id for img_id in image_ids if boxes_per_image[img_id] == 0]
    return {
        "annotation_path": str(annotation_path),
        "num_images": len(images),
        "num_annotations": len(annotations),
        "num_categories": len(categories),
        "categories": categories,
        "class_distribution": dict(class_counts),
        "images_without_annotations": len(images_without_annotations),
        "images_without_annotations_ids": images_without_annotations,
        "bbox_per_image": {
            "min": min(boxes_per_image.values(), default=0),
            "max": max(boxes_per_image.values(), default=0),
            "mean_over_annotated_images": (
                sum(boxes_per_image.values()) / len(boxes_per_image) if boxes_per_image else 0
            ),
        },
        "invalid_bbox_count": len(invalid_boxes),
        "invalid_bboxes": invalid_boxes,
        "duplicate_image_ids": duplicate_image_ids,
        "duplicate_annotation_ids": duplicate_annotation_ids,
        "annotations_with_missing_image": missing_image_refs,
        "annotations_with_missing_category": missing_category_refs,
    }


def inspect_video_metadata(
    mapping_path: str | Path,
    image_id_col: str = "image_id",
    video_id_col: str = "video_id",
    verification_col: str = "verification_status",
) -> Dict[str, Any]:
    """Kiểm tra bảng ánh xạ image/frame với video nguồn.

    Args:
        mapping_path: Đường dẫn CSV chứa thông tin ánh xạ ảnh/frame sang video.
        image_id_col: Tên cột định danh ảnh/frame; mặc định ``image_id``.
        video_id_col: Tên cột định danh video nguồn; mặc định ``video_id``.
        verification_col: Tên cột trạng thái xác minh; mặc định
            ``verification_status``. Các giá trị được xem là đã xác minh gồm
            ``verified``, ``true``, ``1`` và ``yes`` (không phân biệt hoa thường).

    Returns:
        dict với các trường:
            mapping_path: Đường dẫn file CSV.
            num_mapping_rows: Tổng số dòng mapping.
            num_unique_images: Số image ID duy nhất.
            num_unique_videos: Số video ID duy nhất, không tính giá trị chưa rõ.
            unresolved_video_id_count: Số dòng thiếu/chưa xác định video ID.
            unverified_mapping_count: Số dòng chưa được xác minh.
            duplicate_image_mapping_count: Số dòng thuộc nhóm image ID trùng.
            unresolved_rows: Các dòng chưa xác định video ID.
            unverified_rows: Các dòng chưa xác minh.
            duplicate_image_rows: Các dòng có image ID bị ánh xạ trùng.
            ready_for_group_split: True chỉ khi mapping không rỗng, mọi video ID
                đã xác định, mọi dòng đã xác minh và image ID không bị trùng.
            note: Nhắc nhở về điều kiện chia tập theo video.

    Raises:
        FileNotFoundError: Nếu không tìm thấy file CSV.
        ValueError: Nếu CSV thiếu cột image ID hoặc video ID bắt buộc.

    Note:
        Không suy đoán ``video_id`` từ tên file. Cần xử lý các dòng chưa xác
        minh trong mapping nguồn; tuyệt đối không dùng chúng để chia group split.
    """
    df = pd.read_csv(mapping_path, dtype={image_id_col: "string", video_id_col: "string"})
    required = {image_id_col, video_id_col}
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"Thiếu cột bắt buộc trong mapping: {missing_columns}")

    image_ids = df[image_id_col].fillna("").str.strip()
    video_ids = df[video_id_col].fillna("").str.strip()
    unresolved_mask = video_ids.eq("") | video_ids.str.lower().isin({"nan", "none", "unresolved", "unknown"})

    duplicate_image_rows = df[image_ids.duplicated(keep=False)].to_dict(orient="records")
    unresolved_rows = df[unresolved_mask].to_dict(orient="records")

    if verification_col in df.columns:
        verified_values = df[verification_col].fillna("").astype(str).str.strip().str.lower()
        verified_mask = verified_values.isin({"verified", "true", "1", "yes"})
        unverified_rows = df[~verified_mask].to_dict(orient="records")
    else:
        verified_mask = pd.Series([False] * len(df))
        unverified_rows = df.to_dict(orient="records")

    return {
        "mapping_path": str(mapping_path),
        "num_mapping_rows": int(len(df)),
        "num_unique_images": int(image_ids.nunique()),
        "num_unique_videos": int(video_ids[~unresolved_mask].nunique()),
        "unresolved_video_id_count": int(unresolved_mask.sum()),
        "unverified_mapping_count": int((~verified_mask).sum()),
        "duplicate_image_mapping_count": int(image_ids.duplicated(keep=False).sum()),
        "unresolved_rows": unresolved_rows,
        "unverified_rows": unverified_rows,
        "duplicate_image_rows": duplicate_image_rows,
        "ready_for_group_split": bool(
            len(df) > 0
            and not unresolved_mask.any()
            and verified_mask.all()
            and not image_ids.duplicated().any()
        ),
        "note": "Không chia split cho các frame chưa xác minh được video_id.",
    }
