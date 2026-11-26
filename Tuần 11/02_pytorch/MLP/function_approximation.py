"""MLP xấp xỉ hàm Gauss 2 chiều - chuyển từ examples/1. MLP/Func_apxm_MLP.ipynb (Keras) sang PyTorch.

Giữ nguyên theo notebook gốc:
  - Hàm cần xấp xỉ: mật độ Gauss 2D, mu = (0, 0), cov = I.
  - Train: lưới 32x32 trên [-3, 3]^2 (1024 điểm). Test: lưới 10x10 (100 điểm).
  - Mô hình gauss_mlp(B): Input(2) -> Dense(B, sigmoid) -> Dense(1, sigmoid).
  - Loss MSE, SGD(lr=0.01), batch 128.
  - 3 thí nghiệm:
      A: số mẫu train A = 100..1000 (bước 100), B = 16, C = 100 epoch
      B: số nút ẩn B = 8, 16, ..., 512, A = 800, C = 100
      C: số epoch C = 10..190 (bước 10), A = 800, B = 128
    Mỗi lần chọn ngẫu nhiên A mẫu từ chỉ số 1..1000 (np.random.choice(range(1, 1001))),
    giống hệt code gốc; sai số train đo trên toàn bộ 1024 điểm, sai số test trên 100 điểm.

Chạy (từ thư mục chứa file này):
  python function_approximation.py               # chạy đủ 3 thí nghiệm
  python function_approximation.py --exp B       # chỉ chạy thí nghiệm B
  python function_approximation.py --smoke       # kiểm thử nhanh (ít cấu hình, 2 epoch)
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
from scipy.stats import multivariate_normal
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs" / "function_approximation"
TOT_TRAIN = 1001


# ----------------------------------------------------------------------------- (2) Data
def make_grid(n):
    """Lưới n x n trên [-3, 3]^2 và giá trị pdf Gauss tại từng điểm (np.mgrid[-3:3:nj])."""
    x1, x2 = np.mgrid[-3.0:3.0:complex(0, n), -3.0:3.0:complex(0, n)]
    x1x2 = np.column_stack([x1.flat, x2.flat])
    y = multivariate_normal.pdf(x1x2, mean=np.array([0.0, 0.0]), cov=np.diag([1, 1]))
    return x1, x2, x1x2, y


def plot_surface(x1, x2, y, title, path):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(x1, x2, y.reshape(x1.shape))
    plt.title(title)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ----------------------------------------------------------------------------- (3) MLP
class GaussMLP(nn.Module):
    def __init__(self, B=16):
        super().__init__()
        self.fc = nn.Linear(2, B)
        self.gauss_apxm = nn.Linear(B, 1)
        # Keras Dense mặc định: glorot_uniform + bias 0 (PyTorch mặc định khác nên khởi tạo lại).
        for m in (self.fc, self.gauss_apxm):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):                                  # x: (N, 2)
        h = torch.sigmoid(self.fc(x))                      # (N, B)
        return torch.sigmoid(self.gauss_apxm(h))           # (N, 1)


def gauss_mlp(B=16):
    return GaussMLP(B)


# ----------------------------------------------------------------------------- (4) Train / evaluate
@torch.no_grad()
def evaluate(model, x, y):
    """= model.evaluate(x, y) với loss MSE: trung bình (y_pred - y)^2 trên toàn bộ tập."""
    model.eval()
    return nn.functional.mse_loss(model(x), y).item()


def fit(model, x, y, epochs, batch_size=128, lr=0.01):
    """= model.compile(loss='mean_squared_error', optimizer=SGD(lr)) + model.fit(shuffle=True).
    Notebook truyền validation_data nhưng verbose=0 và không dùng history, nên bỏ qua bước đó."""
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss_fn(model(xb), yb).backward()
            optimizer.step()


def run_point(A, B, C, data):
    x_train, y_train, x_test, y_test = data
    model = gauss_mlp(B=B)
    sel_indx = np.random.choice(range(1, TOT_TRAIN), size=A, replace=False)
    sel = torch.from_numpy(sel_indx)
    fit(model, x_train[sel], y_train[sel], epochs=C)
    return evaluate(model, x_train, y_train), evaluate(model, x_test, y_test)


EXPERIMENTS = {
    # tên: (biến thay đổi, danh sách giá trị, cấu hình cố định, tiêu đề, nhãn trục x)
    "A": ("A", list(range(100, TOT_TRAIN, 100)), {"B": 16, "C": 100},
          "Number of training samples (A)", "#-samples"),
    "B": ("B", [8, 16, 32, 64, 128, 256, 512], {"A": 800, "C": 100},
          "Number of hidden nodes (B)", "Number of hidden nodes"),
    "C": ("C", list(range(10, 200, 10)), {"A": 800, "B": 128},
          "Number of epochs (C)", "Epochs"),
}


def run_experiment(name, data, out_dir, smoke=False):
    var, values, fixed, title, xlabel = EXPERIMENTS[name]
    if smoke:
        values = values[:2]
        fixed = {k: (2 if k == "C" else v) for k, v in fixed.items()}
        if var == "C":
            values = [1, 2]
    train_error, test_error = [], []
    print(f"\n=== Experiment {name}: vary {var} over {values}, fixed {fixed}")
    t0 = time.time()
    for v in values:
        cfg = dict(fixed, **{var: v})
        tr, te = run_point(cfg["A"], cfg["B"], cfg["C"], data)
        train_error.append(tr)
        test_error.append(te)
        print(f"  {var}={v:<4} train MSE={tr:.6e}  test MSE={te:.6e}")
    plt.figure()
    plt.plot(values, train_error, label="training")
    plt.plot(values, test_error, label="testing")
    plt.legend()
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Error")
    plt.savefig(out_dir / f"exp_{name}.png", dpi=100)
    plt.close()
    return {"vary": var, "values": values, "fixed": fixed, "train_error": train_error,
            "test_error": test_error, "seconds": time.time() - t0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["A", "B", "C", "all"], default="all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="kiểm thử nhanh: 2 cấu hình mỗi thí nghiệm, 2 epoch")
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = OUT_DIR / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Mô hình chỉ vài trăm tham số, dữ liệu 1024 điểm: chạy CPU nhanh hơn GPU (không tốn chi phí chép dữ liệu).
    print(f"torch {torch.__version__} | device: cpu")

    x1, x2, x_train_np, y_train_np = make_grid(32)
    plot_surface(x1, x2, y_train_np, "training data", out_dir / "training_data.png")
    t1, t2, x_test_np, y_test_np = make_grid(10)
    plot_surface(t1, t2, y_test_np, "testing data", out_dir / "testing_data.png")

    # Keras nhận y shape (N,) và tự so khớp với output (N, 1); PyTorch cần reshape y thành (N, 1)
    # để tránh broadcasting (N, 1) - (N,) -> (N, N) làm sai MSE.
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32)
    data = (to_t(x_train_np), to_t(y_train_np).unsqueeze(1), to_t(x_test_np), to_t(y_test_np).unsqueeze(1))
    print("x_train", tuple(data[0].shape), "y_train", tuple(data[1].shape),
          "| x_test", tuple(data[2].shape), "y_test", tuple(data[3].shape))
    with torch.no_grad():
        out = gauss_mlp(16)(data[0][:5])
    print(f"forward check: input (5, 2) -> output {tuple(out.shape)}")
    assert out.shape == (5, 1)

    names = ["A", "B", "C"] if args.exp == "all" else [args.exp]
    results = {n: run_experiment(n, data, out_dir, args.smoke) for n in names}
    results_path = out_dir / ("results.json" if args.exp == "all" else f"results_{args.exp}.json")
    results_path.write_text(json.dumps({"args": vars(args), "torch": torch.__version__, "results": results},
                                       indent=2), encoding="utf-8")
    print("saved outputs to", out_dir)


if __name__ == "__main__":
    main()
