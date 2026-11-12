"""Unit test cho FER2013 Dataset."""
import pandas as pd
from src.data.dataset import FER2013Dataset

def test_dataset_item_shape_and_type():
    pixels = " ".join(["0"] * 2304)
    df = pd.DataFrame({"emotion": [0], "pixels": [pixels], "Usage": ["Training"]})
    ds = FER2013Dataset(df, "Training", augment=False)
    image, label = ds[0]
    assert tuple(image.shape) == (1, 48, 48)
    assert str(image.dtype) == "torch.float32"
    assert label.item() == 0
