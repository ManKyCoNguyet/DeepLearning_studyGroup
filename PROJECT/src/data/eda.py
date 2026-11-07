"""N04 — Dataset EDA summaries. Owner: Nghi; consumers: all members."""
from collections import Counter, defaultdict

def summarize_images(images):
    """Summarize image count, dimensions and empty-annotation count."""
    images = list(images)
    return {"num_images": len(images),
            "num_images_with_dimensions": sum(bool(i.get("width") and i.get("height")) for i in images)}

def summarize_videos(mapping):
    """Summarize frames per verified video from mapping records/DataFrame."""
    records = mapping.to_dict("records") if hasattr(mapping, "to_dict") else list(mapping)
    counts = Counter(r["video_id"] for r in records
                     if r.get("verification_status") == "verified" and r.get("video_id"))
    return {"num_videos": len(counts), "frames_per_video": dict(counts)}

def summarize_classes(annotations, categories):
    """Count annotations by category_id and include category names."""
    counts = Counter(a["category_id"] for a in annotations)
    return {c["id"]: {"name": c["name"], "count": counts[c["id"]]} for c in categories}

def summarize_boxes(annotations):
    """Summarize bbox width, height and area for COCO xywh boxes."""
    boxes = [a.get("bbox", []) for a in annotations if len(a.get("bbox", [])) == 4]
    return {"count": len(boxes),
            "areas": [float(b[2]) * float(b[3]) for b in boxes],
            "widths": [float(b[2]) for b in boxes],
            "heights": [float(b[3]) for b in boxes]}
