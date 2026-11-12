"""Dataset và kiểm tra dữ liệu FER2013 dạng CSV cho PyTorch."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

LABEL_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
USAGE_NAMES = ["Training", "PublicTest", "PrivateTest"]

def load_fer2013_dataframe(csv_path):
    """Đọc FER2013 CSV và kiểm tra các cột bắt buộc."""
    df = pd.read_csv(csv_path)
    required = {"emotion", "pixels", "Usage"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {sorted(missing)}")
    return df

def validate_fer2013(df):
    """Kiểm tra nhãn, Usage và độ dài vector pixel; trả về dict thống kê."""
    invalid_labels = sorted(set(df["emotion"].dropna().astype(int)) - set(range(7)))
    invalid_usage = sorted(set(df["Usage"].dropna()) - set(USAGE_NAMES))
    pixel_lengths = df["pixels"].dropna().astype(str).str.split().str.len()
    bad_pixels = int((pixel_lengths != 2304).sum())
    if invalid_labels or invalid_usage or bad_pixels:
        raise ValueError(
            f"Dữ liệu không hợp lệ: labels={invalid_labels}, "
            f"usage={invalid_usage}, bad_pixel_rows={bad_pixels}"
        )
    return {
        "rows": int(len(df)),
        "missing": int(df[["emotion", "pixels", "Usage"]].isna().sum().sum()),
        "usage_counts": df["Usage"].value_counts().to_dict(),
        "label_counts": df["emotion"].value_counts().sort_index().to_dict(),
        "bad_pixel_rows": bad_pixels,
    }

class FER2013Dataset(Dataset):
    """Dataset trả về ảnh float tensor [1,48,48] đã chuẩn hóa và nhãn int."""
    def __init__(self, dataframe, usage, augment=False):
        self.df = dataframe.loc[dataframe["Usage"] == usage].reset_index(drop=True)
        self.augment = augment
        if self.df.empty:
            raise ValueError(f"Không có mẫu cho Usage={usage}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image = np.fromstring(str(row["pixels"]), sep=" ", dtype=np.float32)
        if image.size != 2304:
            raise ValueError(f"Mẫu {index} có {image.size} pixel, cần 2304")
        image = torch.from_numpy(image.reshape(1, 48, 48).copy()) / 255.0
        label = torch.tensor(int(row["emotion"]), dtype=torch.long)
        if self.augment and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[2])
        return image, label
