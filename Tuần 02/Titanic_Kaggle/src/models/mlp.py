import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

class TitanicMLP(nn.Module):
    def __init__(self, input_size, hidden1=32, hidden2=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )
    def forward(self, x):
        return self.net(x)

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def train_mlp(X_train, y_train, X_val, y_val, hidden1=32, hidden2=16, lr=1e-3, batch_size=32, epochs=100, seed=42):
    set_seed(seed)
    model = TitanicMLP(X_train.shape[1], hidden1, hidden2)
    loader = DataLoader(TensorDataset(torch.tensor(X_train,dtype=torch.float32), torch.tensor(np.asarray(y_train),dtype=torch.float32).reshape(-1,1)), batch_size=batch_size, shuffle=True)
    Xv = torch.tensor(X_val,dtype=torch.float32); yv = np.asarray(y_val)
    criterion = nn.BCEWithLogitsLoss(); optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history=[]
    for epoch in range(epochs):
        model.train(); total=0
        for xb,yb in loader:
            optimizer.zero_grad(); loss=criterion(model(xb),yb); loss.backward(); optimizer.step(); total += loss.item()
        model.eval()
        with torch.no_grad():
            prob=torch.sigmoid(model(Xv)).numpy().ravel(); pred=(prob>=0.5).astype(int)
        acc=float((pred==yv).mean())
        history.append({"epoch":epoch+1,"train_loss":total/len(loader),"val_accuracy":acc})
    return model, history
