"""PyTorch conversion of the original Keras MNIST CNN-LSTM summation model."""
from torch import nn



class MNISTCNNLSTM(nn.Module):
    """CNN extracts a feature vector from each MNIST image; LSTM sums digit sequences."""

    def __init__(self, max_timesteps: int = 8):
        super().__init__()
        self.max_timesteps = max_timesteps
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Flatten(),
        )
        # 28 -> 14 -> 7 -> 3; 256 * 3 * 3 = 2304 features
        self.lstm1 = nn.LSTM(input_size=2304, hidden_size=128, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=128, hidden_size=128, batch_first=True)
        self.dropout = nn.Dropout(0.22)
        self.output = nn.Linear(128, 1)

    def forward(self, x):
        """Accept (B,T,1,28,28) or (B,T,28,28,1) tensors."""
        if x.ndim != 5:
            raise ValueError(f"Expected 5D input (B,T,C,H,W) or (B,T,H,W,C), got {tuple(x.shape)}")
        if x.shape[-1] == 1 and x.shape[2] != 1:  # NHWC -> NCHW per timestep
            x = x.permute(0, 1, 4, 2, 3)
        if x.shape[2] != 1:
            raise ValueError(f"Expected 1 image channel, got {x.shape[2]}")
        batch, steps, channels, height, width = x.shape
        if steps != self.max_timesteps:
            raise ValueError(f"Expected {self.max_timesteps} timesteps, got {steps}")
        features = self.cnn(x.reshape(batch * steps, channels, height, width))
        features = features.reshape(batch, steps, -1)
        seq, _ = self.lstm1(features)
        seq, _ = self.lstm2(seq)
        last = seq[:, -1, :]
        return self.output(self.dropout(last))
