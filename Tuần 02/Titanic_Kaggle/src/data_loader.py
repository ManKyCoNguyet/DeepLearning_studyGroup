from pathlib import Path
import pandas as pd


def load_train_data(path):
    """Đọc tập train Titanic từ file CSV."""
    return pd.read_csv(Path(path))


def load_test_data(path):
    """Đọc tập test Titanic từ file CSV."""
    return pd.read_csv(Path(path))


if __name__ == "__main__":
    # Ví dụ chạy: python src/data_loader.py
    path = "data/raw/train.csv"
    print(f"Đường dẫn dữ liệu mẫu: {path}")
    print("Hãy đặt train.csv vào data/raw trước khi load dữ liệu.")
