"""Kiểm tra giao diện tối thiểu để phát hiện lỗi tích hợp sớm."""
import torch
from src.models import build_model

def test_all_models_output_shape():
    x = torch.randn(2, 1, 48, 48)
    for name in ["small", "medium", "medium01", "large"]:
        model = build_model(name, 7)
        y = model(x)
        assert y.shape == (2, 7)
