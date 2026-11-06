"""Chia dữ liệu theo video nguồn để tránh rò rỉ dữ liệu giữa các tập.

Ví dụ:
    manifest = pd.read_csv("data/splits/video_group_manifest.csv")
    validate_video_manifest(manifest)
    folds = build_development_folds(manifest, n_splits=3)

Không được chia ngẫu nhiên từng frame: các frame cùng một video phải nằm
trong cùng một partition (tập dữ liệu) hoặc cùng một fold.
"""
import pandas as pd
from sklearn.model_selection import GroupKFold

REQUIRED_COLUMNS = {"image_id", "file_name", "video_id"}

def validate_video_manifest(frame: pd.DataFrame) -> None:
    """Kiểm tra các cột bắt buộc và video_id đã được xác minh."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest thiếu cột: {sorted(missing)}")
    if frame["video_id"].isna().any():
        raise ValueError("Thiếu video_id: cần kiểm tra metadata nguồn, không tự suy đoán.")

def assert_group_disjoint(left: pd.DataFrame, right: pd.DataFrame) -> None:
    """Báo lỗi nếu hai partition có chung video nguồn."""
    overlap = set(left.video_id) & set(right.video_id)
    if overlap:
        raise ValueError(f"Phát hiện rò rỉ video: {len(overlap)} video bị trùng.")

def build_development_folds(development: pd.DataFrame, n_splits: int = 3):
    """Tạo các fold theo nhóm video bằng GroupKFold."""
    validate_video_manifest(development)
    splitter = GroupKFold(n_splits=n_splits)
    return list(splitter.split(development, groups=development["video_id"]))
