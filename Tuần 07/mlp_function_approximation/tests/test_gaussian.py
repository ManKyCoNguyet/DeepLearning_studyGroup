"""Kiểm tra hàm Gaussian có shape đúng và giá trị hợp lệ."""

import numpy as np
from src.data.gaussian import gaussian_2d


def test_gaussian_shape_and_values():
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    y = gaussian_2d(x)
    assert y.shape == (2, 1)
    assert np.all(np.isfinite(y))
    assert np.all(y >= 0)
