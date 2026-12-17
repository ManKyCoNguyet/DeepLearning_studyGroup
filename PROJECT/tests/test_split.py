"""Kiểm thử nguyên tắc chia dữ liệu theo video, không chia frame ngẫu nhiên.

Ví dụ chạy:
    pytest tests/test_split.py -q
"""
import pandas as pd
import pytest
from src.data.split_dataset import assert_group_disjoint

def test_no_video_overlap():
    """Hai partition không được chứa frame thuộc cùng video."""
    train = pd.DataFrame({"video_id": ["video_1", "video_2"]})
    valid = pd.DataFrame({"video_id": ["video_3"]})
    assert_group_disjoint(train, valid)

def test_detect_video_leakage():
    """Phát hiện trường hợp cùng video xuất hiện ở hai partition."""
    train = pd.DataFrame({"video_id": ["video_1"]})
    valid = pd.DataFrame({"video_id": ["video_1"]})
    with pytest.raises(ValueError):
        assert_group_disjoint(train, valid)
