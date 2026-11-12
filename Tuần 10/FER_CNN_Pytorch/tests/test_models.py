"""Unit test cho output contract của bốn kiến trúc."""
import torch
from src.models import build_model

def test_all_models_output_shape():
    x = torch.randn(2, 1, 48, 48)
    for name in ["small", "medium", "medium01", "large"]:
        model = build_model(name, 7)
        assert model(x).shape == (2, 7)
