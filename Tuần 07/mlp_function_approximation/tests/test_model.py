"""Smoke test cho MLP (M01/M04). Chỉ dùng giao diện công khai theo contract:
MLP(input_dim, hidden_dims, output_dim, activation), nên dùng được với mọi bản mlp.py của nhóm.
"""

import pytest
import torch
from torch import nn

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.mlp import MLP


def _linears(model):
    return [m for m in model.modules() if isinstance(m, nn.Linear)]


@pytest.mark.parametrize("hidden_dims", [(), (1,), (10,), (16, 16), (8, 8, 8, 8)])
@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_output_shape_is_n_by_1(hidden_dims, activation):
    model = MLP(input_dim=2, hidden_dims=hidden_dims, output_dim=1, activation=activation)
    out = model(torch.randn(7, 2))
    assert out.shape == (7, 1)
    assert out.dtype == torch.float32


def test_default_arguments_work():
    assert MLP()(torch.randn(3, 2)).shape == (3, 1)


@pytest.mark.parametrize("hidden_dims", [(), (5,), (4, 6), (3, 3, 3)])
def test_layers_follow_hidden_dims(hidden_dims):
    linears = _linears(MLP(hidden_dims=hidden_dims))
    assert len(linears) == len(hidden_dims) + 1               # C tầng ẩn + 1 tầng ra
    assert [m.out_features for m in linears[:-1]] == list(hidden_dims)  # B neuron mỗi tầng
    assert linears[0].in_features == 2 and linears[-1].out_features == 1


def test_output_layer_is_linear_not_squashed():
    """Hồi quy: tầng cuối không có activation nên đầu ra không bị chặn khoảng giá trị."""
    model = MLP(hidden_dims=(4,), activation="tanh")
    with torch.no_grad():
        _linears(model)[-1].bias.fill_(100.0)
    assert model(torch.zeros(1, 2)).item() > 50


def test_backward_reaches_every_parameter():
    model = MLP(hidden_dims=(8, 8))
    model(torch.randn(5, 2)).pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_unknown_activation_raises():
    with pytest.raises(ValueError):
        MLP(activation="khong_ton_tai")


def test_wrong_input_width_raises():
    with pytest.raises((ValueError, RuntimeError)):
        MLP()(torch.randn(3, 3))


def test_same_seed_same_init_different_seed_differs():
    x = torch.randn(4, 2)
    torch.manual_seed(1)
    a = MLP(hidden_dims=(8,))(x)
    torch.manual_seed(1)
    b = MLP(hidden_dims=(8,))(x)
    torch.manual_seed(2)
    c = MLP(hidden_dims=(8,))(x)
    assert torch.equal(a, b) and not torch.equal(a, c)
