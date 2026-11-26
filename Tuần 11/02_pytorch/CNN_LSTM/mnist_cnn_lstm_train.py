"""Training/evaluation functions for D04 MNIST CNN-LSTM digit-sum model."""
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from mnist_cnn_lstm_data import MNISTDigitSumSequence
from mnist_cnn_lstm_model import MNISTCNNLSTM



def set_seed(seed=2018):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_datasets(data_dir="data", seed=2018, download=True):
    """Create sequence-sum train/test datasets using a continuous RNG stream."""
    train_ds = MNISTDigitSumSequence("train", root=data_dir, download=download, seed=seed)
    test_ds = MNISTDigitSumSequence("test", root=data_dir, download=download, seed=seed,
                                   rng_state=train_ds.rng_state_after_generation)
    return train_ds, test_ds



def create_loaders(train_ds, test_ds, batch_size=128, workers=0):
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    return train_loader, test_loader



def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_samples = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device).view(-1, 1)
            if training:
                optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)
    return total_loss / max(total_samples, 1)
