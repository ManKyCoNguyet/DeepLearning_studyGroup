"""Hàm toán học cho mật độ Gaussian hai chiều."""

from __future__ import annotations
import numpy as np


def gaussian_2d(x: np.ndarray,
                 mean: np.ndarray | None = None,
                 cov: np.ndarray | None = None) -> np.ndarray:
    """Tính mật độ Gaussian 2D cho các điểm đầu vào.

    Args:
        x: Mảng shape (N, 2), mỗi hàng là (x1, x2).
        mean: Vector trung bình shape (2,), mặc định [0, 0].
        cov: Ma trận hiệp phương sai shape (2, 2), mặc định theo đề.

    Returns:
        Mảng mật độ shape (N, 1), kiểu float64.

    Raises:
        ValueError: nếu shape sai hoặc ma trận hiệp phương sai không hợp lệ.
    """
    x = np.asarray(x, dtype=np.float64)
    mean = np.asarray([0.0, 0.0] if mean is None else mean, dtype=np.float64)
    cov = np.asarray([[0.3, -0.5], [-0.5, 2.0]] if cov is None else cov, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("x must have shape (N, 2)")
    if mean.shape != (2,) or cov.shape != (2, 2):
        raise ValueError("mean must be (2,), cov must be (2, 2)")
    det = float(np.linalg.det(cov))
    if det <= 0 or not np.allclose(cov, cov.T):
        raise ValueError("cov must be symmetric positive definite")
    delta = x - mean
    quad = np.einsum("ni,ij,nj->n", delta, np.linalg.inv(cov), delta)
    values = np.exp(-0.5 * quad) / (2.0 * np.pi * np.sqrt(det))
    return values.reshape(-1, 1)
