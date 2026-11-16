# python -m pytest tests/test_dataset.py -v

import pandas as pd
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from src.data.dataset import FER2013Dataset, build_dataloaders
from src.data.transforms import build_transform


def pixels(value=128):
    return " ".join([str(value)] * 2304)


@pytest.fixture
def tiny_csv(tmp_path):
    frame = pd.DataFrame({
        "emotion": [0, 1, 2],
        "pixels": [pixels(0), pixels(128), pixels(255)],
        "Usage": ["Training", "PublicTest", "PrivateTest"],
    })
    path = tmp_path / "tiny.csv"
    frame.to_csv(path, index=False)
    return path


def test_item_contract(tiny_csv):
    image, label = FER2013Dataset(tiny_csv, "Training")[0]
    assert image.shape == (1, 48, 48)
    assert image.dtype == torch.float32
    assert 0 <= image.min() and image.max() <= 1
    assert label.shape == torch.Size([])
    assert label.dtype == torch.long
    assert 0 <= label.item() <= 6


@pytest.mark.parametrize("split, expected", [
    ("Training", 0), ("PublicTest", 1), ("PrivateTest", 2)
])
def test_original_split_preserved(tiny_csv, split, expected):
    dataset = FER2013Dataset(tiny_csv, split)
    assert len(dataset) == 1
    assert dataset[0][1].item() == expected


def test_eval_transform_is_identity():
    image = torch.rand(1, 48, 48, dtype=torch.float32)
    assert torch.equal(build_transform("PublicTest")(image.clone()), image)
    assert torch.equal(build_transform("PrivateTest")(image.clone()), image)


def test_train_transform_preserves_shape_dtype_and_range():
    image = torch.rand(1, 48, 48, dtype=torch.float32)
    result = build_transform("Training")(image.clone())
    assert result.shape == (1, 48, 48)
    assert result.dtype == torch.float32
    assert result.min() >= 0 and result.max() <= 1


def test_loader_sampler_contract(tiny_csv):
    loaders = build_dataloaders(tiny_csv, batch_size=1)
    assert isinstance(loaders["train"].sampler, RandomSampler)
    assert isinstance(loaders["val"].sampler, SequentialSampler)
    assert isinstance(loaders["test"].sampler, SequentialSampler)


def test_batch_contract(tiny_csv):
    images, labels = next(iter(build_dataloaders(tiny_csv, batch_size=1)["train"]))
    assert images.shape == (1, 1, 48, 48)
    assert images.dtype == torch.float32
    assert labels.shape == (1,)
    assert labels.dtype == torch.long


def test_invalid_pixel_count_fails(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"emotion": [0], "pixels": ["1 2 3"],
                  "Usage": ["Training"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Expected 2304 pixels"):
        FER2013Dataset(path, "Training")


def test_invalid_label_fails(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"emotion": [7], "pixels": [pixels()],
                  "Usage": ["Training"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="integer in"):
        FER2013Dataset(path, "Training")
