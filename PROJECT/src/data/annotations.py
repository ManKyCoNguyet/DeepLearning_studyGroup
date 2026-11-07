"""N03 — Annotation conversion and COCO validation.

Owner: Nghi. Canonical internal class IDs: confirm against source before use.
COCO bbox is [x, y, width, height]; internal model target is xyxy pixels.
"""
from __future__ import annotations

def validate_bbox(bbox, image_width, image_height):
    """Return True when a COCO xywh bbox is finite, positive and inside image.

    Args:
        bbox: [x, y, width, height] in pixels.
        image_width, image_height: positive image dimensions.
    Example: validate_bbox([10, 20, 30, 40], 640, 480) -> True
    """
    if len(bbox) != 4:
        return False
    x, y, w, h = map(float, bbox)
    return (image_width > 0 and image_height > 0 and x >= 0 and y >= 0
            and w > 0 and h > 0 and x + w <= image_width and y + h <= image_height)

def validate_coco(coco):
    """Validate minimum COCO structure and references; return issue list."""
    issues = []
    for key in ("images", "annotations", "categories"):
        if key not in coco or not isinstance(coco[key], list):
            issues.append(f"'{key}' must be a list")
    if issues:
        return {"valid": False, "issues": issues}
    image_ids = [x.get("id") for x in coco["images"]]
    category_ids = {x.get("id") for x in coco["categories"]}
    if len(image_ids) != len(set(image_ids)):
        issues.append("duplicate image id")
    known_images = set(image_ids)
    for ann in coco["annotations"]:
        if ann.get("image_id") not in known_images:
            issues.append(f"annotation {ann.get('id')} references unknown image")
        if ann.get("category_id") not in category_ids:
            issues.append(f"annotation {ann.get('id')} references unknown category")
        img = next((i for i in coco["images"] if i.get("id") == ann.get("image_id")), None)
        if img and not validate_bbox(ann.get("bbox", []), img.get("width", 0), img.get("height", 0)):
            issues.append(f"invalid bbox in annotation {ann.get('id')}")
    return {"valid": not issues, "issues": issues}

def convert_to_coco(images, annotations, categories):
    """Assemble COCO JSON from already normalized records.

    This function intentionally does not guess source label semantics or bbox
    formats. Convert source labels to the approved category IDs before calling.
    Example:
        coco = convert_to_coco(image_records, annotation_records, category_records)
    """
    coco = {"images": list(images), "annotations": list(annotations),
            "categories": list(categories)}
    report = validate_coco(coco)
    if not report["valid"]:
        raise ValueError("Invalid COCO data: " + "; ".join(report["issues"][:10]))
    return coco
