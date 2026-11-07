"""N02 — Video/frame mapping utilities.

Owner: Nghi. Consumers: Phuong (training), Tien (evaluation), Danh (SSD300).
Input CSV columns: image_id, file_name, video_id, source_video,
source_reference, verification_status. Unverified rows must be unresolved.
"""
from __future__ import annotations
import pandas as pd

REQUIRED_COLUMNS = ["image_id", "file_name", "video_id", "source_video",
                    "source_reference", "verification_status"]

def build_video_mapping(records):
    """Build a normalized mapping DataFrame from verified source records.

    Args:
        records: Iterable of mappings containing REQUIRED_COLUMNS.
    Returns:
        pandas.DataFrame with one row per image/frame.
    Example:
        df = build_video_mapping([{"image_id": 1, "file_name": "1.jpg",
          "video_id": "video_01", "source_video": "clip.mp4",
          "source_reference": "dataset metadata", "verification_status": "verified"}])
    """
    df = pd.DataFrame(records)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing mapping columns: {missing}")
    return df[REQUIRED_COLUMNS].drop_duplicates(subset=["image_id"], keep=False)

def validate_video_mapping(mapping: pd.DataFrame, require_all_verified=False):
    """Validate unique image IDs and explicit verification state.

    Returns a report dict; raises ValueError for structural violations.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in mapping.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if mapping["image_id"].duplicated().any():
        raise ValueError("image_id must be unique in video_mapping")
    allowed = {"verified", "unresolved"}
    invalid = set(mapping["verification_status"].dropna()) - allowed
    if invalid:
        raise ValueError(f"Invalid verification_status: {invalid}")
    unresolved = mapping["verification_status"].ne("verified")
    if require_all_verified and unresolved.any():
        raise ValueError(f"{int(unresolved.sum())} rows are not verified")
    if (mapping.loc[~unresolved, "video_id"].isna()).any():
        raise ValueError("Verified rows must have video_id")
    return {"rows": len(mapping), "verified": int((~unresolved).sum()),
            "unresolved": int(unresolved.sum()), "valid": True}
