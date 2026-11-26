"""Prediction helpers for D04 MNIST CNN-LSTM digit-sum model."""
import torch
from mnist_cnn_lstm_model import MNISTCNNLSTM



def load_model(checkpoint_path, device=None, max_timesteps=8):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MNISTCNNLSTM(max_timesteps=max_timesteps).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device



@torch.no_grad()
def predict(model, sequences, device):
    """Predict sums for sequences shaped (B,8,1,28,28)."""
    model.eval()
    return model(sequences.to(device)).squeeze(-1)
