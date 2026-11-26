"""Test model factory build_model() (TV3 - task C01)."""
import pytest
import torch

from src.models import build_model


def test_build_model_all_names():
    x = torch.randn(2, 1, 48, 48)
    for name in ["small", "medium", "medium01", "large"]:
        model = build_model(name)
        model.eval()
        with torch.no_grad():
            y = model(x)
        assert y.shape == (2, 7)


def test_build_model_wrong_name():
    with pytest.raises(ValueError):
        build_model("resnet")
