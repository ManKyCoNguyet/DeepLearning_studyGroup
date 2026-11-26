"""MNIST sequence-summation dataset; index-based generation keeps memory low."""
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import MNIST



class MNISTDigitSumSequence(Dataset):
    """Each sample contains 1-8 randomly selected MNIST images, zero-padded to 8."""
    def __init__(self, split="train", root="data", download=True, seed=2018, rng_state=None):
        train = split.lower() in ("train", "training")
        self.mnist = MNIST(root=root, train=train, download=download)
        self.images = self.mnist.data
        self.labels = self.mnist.targets
        self.max_timesteps = 8
        rng = np.random.RandomState(seed)
        if rng_state is not None:
            rng.set_state(rng_state)
        count = len(self.images)
        self.sequence_indices = np.zeros((count, self.max_timesteps), dtype=np.int64)
        self.lengths = np.zeros(count, dtype=np.int64)
        self.targets = np.zeros(count, dtype=np.float32)
        for i in range(count):
            n = int(np.ceil(rng.rand() * self.max_timesteps))
            indices = rng.choice(count, size=n)  # replacement, matching original notebook
            self.sequence_indices[i, :n] = indices
            self.lengths[i] = n
            self.targets[i] = self.labels[indices].sum().item()
        self.rng_state_after_generation = rng.get_state()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        n = self.lengths[idx]
        seq = torch.zeros((self.max_timesteps, 1, 28, 28), dtype=torch.float32)
        selected = self.images[self.sequence_indices[idx, :n]].float() / 255.0
        seq[:n, 0] = selected
        target = torch.tensor(self.targets[idx], dtype=torch.float32)
        return seq, target
