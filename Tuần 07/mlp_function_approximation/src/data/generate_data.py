"""Sinh, chia và lưu dữ liệu Gaussian 2D cho các thực nghiệm."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.gaussian import gaussian_2d

ROOT = Path(__file__).resolve().parents[2]


def sample_inputs(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sinh n điểm đều trong miền x1∈[-2,2], x2∈[-4,4]."""
    x1 = rng.uniform(-2.0, 2.0, size=n)
    x2 = rng.uniform(-4.0, 4.0, size=n)
    return np.column_stack([x1, x2])


def make_frame(n: int, seed: int) -> pd.DataFrame:
    """Tạo DataFrame gồm x1, x2, y với seed xác định."""
    rng = np.random.default_rng(seed)
    x = sample_inputs(n, rng)
    y = gaussian_2d(x).ravel()
    return pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": y})


def generate_and_save(seed: int = 42, train_pool_size: int = 2000,
                      validation_size: int = 400, test_size: int = 100) -> None:
    """Tạo các split độc lập và lưu CSV cùng metadata.

    Train pool được dùng làm nguồn lấy các prefix A=200..2000.
    Mỗi split có seed riêng để đảm bảo độc lập theo quy trình sinh.
    """
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    make_frame(train_pool_size, seed).to_csv(out / "train_pool.csv", index=False)
    make_frame(validation_size, seed + 1).to_csv(out / "val.csv", index=False)
    make_frame(test_size, seed + 2).to_csv(out / "test.csv", index=False)
    metadata = {
        "seed_train": seed, "seed_validation": seed + 1, "seed_test": seed + 2,
        "train_pool_size": train_pool_size, "validation_size": validation_size,
        "test_size": test_size, "x1_range": [-2, 2], "x2_range": [-4, 4],
        "mean": [0, 0], "covariance": [[0.3, -0.5], [-0.5, 2.0]],
        "columns": ["x1", "x2", "y"]
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    generate_and_save()
