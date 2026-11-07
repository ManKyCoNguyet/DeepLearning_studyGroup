"""Kiểm thử các phép chuyển đổi metric cơ bản.

Ví dụ chạy:
    pytest tests/test_metrics.py -q
"""
import pytest
from src.evaluation.metrics import latency_to_fps

def test_latency_to_fps():
    """Một ảnh mất 100 ms tương đương xấp xỉ 10 FPS."""
    assert latency_to_fps(100) == pytest.approx(10.0)
