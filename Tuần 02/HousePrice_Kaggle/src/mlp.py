"""
PyTorch MLP interface.
MODEL_06 = MLP PyTorch
Class: HousePriceMLP(input_dim, hidden_dims=(256,128,64), dropout=0.20)
Functions:
- train_mlp(...) -> model, history, training_time_seconds, device
- predict_mlp(model, X, device=None) -> numpy.ndarray

TODO TV3: implement DataLoader, training/validation loop, early stopping,
checkpoint, history and W&B tracking.
"""
import time
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

class HousePriceMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(256, 128, 64), dropout=0.20):
        super().__init__()
        # Code mẫu; TV3 hoàn thiện/kiểm tra theo contract.
        layers = []
        dims = [input_dim, *hidden_dims]
        for i in range(len(dims)-1):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.ReLU()]
            if i < len(hidden_dims)-1:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dims[-1], 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

def train_mlp(X_train, y_train, X_val, y_val, epochs=100, batch_size=64,
              lr=1e-3, patience=15, seed=42):
    # TODO TV3: add best-checkpoint restore, early stopping and W&B.
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HousePriceMLP(X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                             torch.tensor(y_train, dtype=torch.float32).reshape(-1,1))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    Xv = torch.tensor(X_val, dtype=torch.float32, device=device)
    yv = torch.tensor(y_val, dtype=torch.float32, device=device).reshape(-1,1)

    history = {"train_loss": [], "val_loss": []}
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        train_loss = total / len(train_ds)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), yv).item()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        # Minimal early-stop placeholder; TV3 should make checkpoint logic explicit.
        if epoch + 1 >= patience and False:
            break
    training_time_seconds = time.perf_counter() - start
    return model, history, training_time_seconds, device

def predict_mlp(model, X, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        x = torch.tensor(X, dtype=torch.float32, device=device)
        return model(x).squeeze(1).detach().cpu().numpy()
