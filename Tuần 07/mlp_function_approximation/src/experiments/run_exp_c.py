"""Runner cho thực nghiệm C: Thực nghiệm C: thay số tầng ẩn C=1..4; giữ quy tắc width và siêu tham số còn lại cố định."""

"""Runner thực nghiệm độ sâu (Depth): C = 1..4 hidden layers với số neuron cố định mỗi tầng."""

from __future__ import annotations
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class VariableDepthMLP(nn.Module):
    """Mô hình MLP với số hidden layers thay đổi (C) và số neuron mỗi tầng cố định (hidden_dim)."""
    def __init__(self, depth: int, hidden_dim: int = 32):
        super().__init__()
        layers = [nn.Linear(2, hidden_dim), nn.Tanh()]
        
        # Thêm các tầng ẩn tiếp theo nếu depth (C) > 1
        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            
        # Tầng đầu ra cuối cùng
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def run_depth_experiment(
    train_path: str | Path = "train_pool.csv",
    val_path: str | Path = "val.csv",
    test_path: str | Path = "test.csv",
    depths: list[int] = list(range(1, 5)),  # C từ 1 đến 4
    hidden_dim: int = 32,                 # Số neuron cố định mỗi tầng (Width baseline)
    config: dict | None = None
) -> pd.DataFrame:
    """Chạy thực nghiệm thay đổi số tầng ẩn C từ 1 đến 4 và đo thời gian huấn luyện."""
    
    # 1. Nạp dữ liệu cố định
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(train_df[["x1", "x2"]].values, dtype=torch.float32),
            torch.tensor(train_df[["y"]].values, dtype=torch.float32)
        ),
        batch_size=64, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(val_df[["x1", "x2"]].values, dtype=torch.float32),
            torch.tensor(val_df[["y"]].values, dtype=torch.float32)
        ),
        batch_size=64, shuffle=False
    )

    X_test = test_df[["x1", "x2"]].values
    y_test = test_df["y"].values

    if config is None:
        config = {
            "epochs": 300,
            "learning_rate": 0.001,
            "optimizer": "adam",
            "patience": 30,
            "device": "cpu"
        }

    results = []
    print(f"{'Depth (C)':<10} | {'MSE':<12} | {'MAE':<12} | {'RMSE':<12} | {'Time (s)':<10} | {'Best Epoch':<10}")
    print("-" * 75)

    for c in depths:
        # Khởi tạo mô hình mới với độ sâu c và số neuron baseline cố định
        model = VariableDepthMLP(depth=c, hidden_dim=2)
        ckpt_path = Path(f"checkpoints/depth_c{c}.pt")
        
        # Huấn luyện mô hình và ghi nhận thời gian từ train_one_run
        best_model, history = train_one_run(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            checkpoint_path=ckpt_path
        )

        # Lấy thời gian huấn luyện tổng cộng từ lịch sử
        elapsed_time = float(history["elapsed_seconds"].iloc[-1])

        # Dự đoán và đánh giá trên tập test
        preds = predict(best_model, X_test, device=config["device"])
        metrics = regression_metrics(y_test, preds)

        run_record = {
            "depth_C": c,
            "hidden_dim": hidden_dim,
            "mse": metrics["mse"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "elapsed_seconds": elapsed_time,
            "best_epoch": int(history.iloc[-1]["epoch"])
        }
        results.append(run_record)

        print(f"{c:<10} | {metrics['mse']:<12.6f} | {metrics['mae']:<12.6f} | {metrics['rmse']:<12.6f} | {elapsed_time:<10.2f} | {run_record['best_epoch']:<10}")

    # Tổng hợp kết quả và lưu ra CSV
    df_results = pd.DataFrame(results)
    output_file = "exp_c_runs.csv"
    df_results.to_csv(output_file, index=False)
    print("-" * 75)
    print(f"Đã lưu kết quả thực nghiệm độ sâu vào file: {output_file}")

    return df_results


if __name__ == "__main__":
    print("=== BẮT ĐẦU THỰC NGHIỆM ĐỘ SÂU (C = 1..4) ===")
    summary_df = run_depth_experiment(depths=[1, 2, 3, 4], hidden_dim=32)
    
    print("\n--- BẢNG SO SÁNH KẾT QUẢ VÀ THỜI GIAN TRAIN ---")
    print(summary_df.to_markdown(index=False))
