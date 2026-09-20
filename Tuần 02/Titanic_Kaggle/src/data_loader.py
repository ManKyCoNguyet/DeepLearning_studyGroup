from pathlib import Path
import pandas as pd


def load_train_data(path):
    """Load Titanic training data from CSV."""
    return pd.read_csv(Path(path))


def load_test_data(path):
    """Load Titanic test data from CSV."""
    return pd.read_csv(Path(path))
