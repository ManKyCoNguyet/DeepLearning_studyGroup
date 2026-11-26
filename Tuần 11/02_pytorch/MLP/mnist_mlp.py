"""MLP phân loại MNIST - chuyển từ examples/1. MLP/MNIST_MLP.ipynb (Keras) sang PyTorch.

Giữ nguyên theo notebook gốc:
  - Dữ liệu: MNIST 60000 train / 10000 test, ảnh 28x28, chia 255 về [0, 1], không chuẩn hóa thêm.
  - Kiến trúc: Flatten -> Dense(512, relu) -> Dropout(0.2) -> Dense(512, relu) -> Dropout(0.2) -> Dense(10, softmax).
  - Loss: categorical cross-entropy; optimizer SGD(lr=0.01) không momentum; batch 128; 30 epoch.
  - Tập test vừa dùng làm validation_data trong fit, vừa dùng để evaluate.

Chạy (từ thư mục chứa file này):
  python mnist_mlp.py                 # huấn luyện đủ 30 epoch như notebook
  python mnist_mlp.py --smoke         # kiểm thử nhanh: 1 epoch, vài batch
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "03_data" / "mnist"
OUT_DIR = HERE / "outputs" / "mnist_mlp"
NUM_CLASSES = 10


# ----------------------------------------------------------------------------- (1) Data
def load_mnist():
    """Trả về (x_train, y_train), (x_test, y_test) giống keras.datasets.mnist.load_data()
    sau bước tiền xử lý của notebook: float32 trong [0, 1], shape (N, 28, 28).

    Khác Keras: nhãn giữ dạng chỉ số lớp (int64) thay vì one-hot, vì nn.CrossEntropyLoss
    nhận trực tiếp chỉ số lớp. Về mặt toán học hai cách cho cùng giá trị loss.
    """
    train = MNIST(DATA_DIR, train=True, download=True)
    test = MNIST(DATA_DIR, train=False, download=True)
    x_train = train.data.float() / 255.0
    x_test = test.data.float() / 255.0
    return (x_train, train.targets.long()), (x_test, test.targets.long())


# ----------------------------------------------------------------------------- (2) Model
class MnistMLP(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.flatten = nn.Flatten()               # (N, 28, 28) -> (N, 784)
        self.fc1 = nn.Linear(28 * 28, 512)
        self.dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 512)
        self.dropout2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(512, num_classes)    # tên Keras: fc3_10ways_softmax
        self._keras_init()

    def _keras_init(self):
        # Keras Dense mặc định: kernel glorot_uniform, bias zeros.
        # PyTorch nn.Linear mặc định dùng kaiming_uniform nên khởi tạo lại cho giống bản gốc.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, return_features=False):
        x = self.flatten(x)
        x = self.dropout1(F.relu(self.fc1(x)))
        feat = F.relu(self.fc2(x))                # = output của layer "fc2" trong Keras
        logits = self.fc3(self.dropout2(feat))
        # Không đặt softmax trong forward: nn.CrossEntropyLoss đã gồm log_softmax.
        # Khi cần xác suất như model.predict của Keras thì gọi softmax ở ngoài (xem predict_proba).
        return (feat, logits) if return_features else logits


@torch.no_grad()
def predict_proba(model, x, device):
    model.eval()
    return F.softmax(model(x.to(device)), dim=1).cpu()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_summary(model):
    print(model)
    for name, layer in [("fc1", model.fc1), ("fc2", model.fc2), ("fc3_10ways_softmax", model.fc3)]:
        print(f"  {name:<20} out={layer.out_features:<4} params={sum(p.numel() for p in layer.parameters())}")
    print(f"  Total params: {count_params(model)}")


# ----------------------------------------------------------------------------- (3) Train / evaluate
def run_epoch(model, loader, loss_fn, device, optimizer=None, max_batches=None):
    """Một epoch train (khi có optimizer) hoặc evaluate. Trả về (loss trung bình, accuracy)."""
    train = optimizer is not None
    model.train(train)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for i, (xb, yb) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += xb.size(0)
    return total_loss / seen, correct / seen


def plot_history(history, path):
    ep = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["loss", "accuracy"]):
        ax.plot(ep, history[key], label="train")
        ax.plot(ep, history["val_" + key], label="validation (test)")
        ax.set_xlabel("epoch")
        ax.set_title(key)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true", help="bắt buộc chạy CPU")
    p.add_argument("--smoke", action="store_true", help="kiểm thử nhanh: 1 epoch, 20 batch")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = OUT_DIR / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"torch {torch.__version__} | device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # (1) Data
    (x_train, y_train), (x_test, y_test) = load_mnist()
    print(x_train.shape[0], "train samples")
    print(x_test.shape[0], "test samples")
    print("x_train", tuple(x_train.shape), x_train.dtype, "| y_train", tuple(y_train.shape), y_train.dtype)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=args.batch_size, shuffle=False)

    # (2) Model
    model = MnistMLP().to(device)
    print_summary(model)
    xb, _ = next(iter(train_loader))
    with torch.no_grad():
        out = model(xb.to(device))
    print(f"forward check: input {tuple(xb.shape)} -> output {tuple(out.shape)}")
    assert out.shape == (xb.shape[0], NUM_CLASSES)

    # (3) Train
    loss_fn = nn.CrossEntropyLoss()          # = softmax + categorical_crossentropy của Keras
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    epochs = 1 if args.smoke else args.epochs
    max_batches = 20 if args.smoke else None
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    start = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer, max_batches)
        va_loss, va_acc = run_epoch(model, test_loader, loss_fn, device, max_batches=max_batches)
        for k, v in zip(history, [tr_loss, tr_acc, va_loss, va_acc]):
            history[k].append(v)
        print(f"Epoch {epoch}/{epochs} - loss: {tr_loss:.4f} - accuracy: {tr_acc:.4f}"
              f" - val_loss: {va_loss:.4f} - val_accuracy: {va_acc:.4f}")
    train_minutes = (time.time() - start) / 60
    print("> training time is %.4f minutes" % train_minutes)

    # (4) Evaluate
    test_loss, test_acc = run_epoch(model, test_loader, loss_fn, device)
    print("Test loss:", test_loss)
    print("Test accuracy:", test_acc)

    # Dự đoán một ảnh test ngẫu nhiên (cell 16-26 của notebook)
    idx = int(np.random.choice(x_test.shape[0], size=1)[0])
    test_img, test_label = x_test[idx], int(y_test[idx])
    y_pred = predict_proba(model, test_img.unsqueeze(0), device)   # = np.expand_dims(test_img, 0)
    pred_label = int(y_pred.argmax(1))
    print(f"sample #{idx}: input {tuple(test_img.unsqueeze(0).shape)} -> y_pred {tuple(y_pred.shape)},"
          f" sum={y_pred.sum(1).item():.6f}, true={test_label}, pred={pred_label}")
    plt.imshow(test_img.numpy(), cmap="gray")
    plt.title("true label = %d, predicted label = %d" % (test_label, pred_label))
    plt.savefig(out_dir / "sample_prediction.png", dpi=100)
    plt.close()

    # Trích đặc trưng fc2 (cell 27-31: Model(inputs, [fc2.output, model.output]))
    model.eval()
    with torch.no_grad():
        y_feat, logits = model(test_img.unsqueeze(0).to(device), return_features=True)
    print(f"y_feat {tuple(y_feat.shape)}, y_pred {tuple(logits.shape)}")

    # Lưu kết quả
    plot_history(history, out_dir / "history.png")
    torch.save(model.state_dict(), out_dir / "mnist_mlp.pt")
    reloaded = MnistMLP().to(device)
    reloaded.load_state_dict(torch.load(out_dir / "mnist_mlp.pt", map_location=device))
    re_loss, re_acc = run_epoch(reloaded, test_loader, loss_fn, device)
    print(f"reloaded state_dict -> test accuracy {re_acc:.4f}")
    assert abs(re_acc - test_acc) < 1e-9
    summary = {
        "args": vars(args), "device": str(device), "torch": torch.__version__,
        "params": count_params(model), "train_minutes": train_minutes,
        "test_loss": test_loss, "test_accuracy": test_acc, "history": history,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved outputs to", out_dir)


if __name__ == "__main__":
    main()
