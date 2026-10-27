"""Runner cho thực nghiệm A: Thực nghiệm A: thay số mẫu train 200, 400, ..., 2000; giữ kiến trúc và siêu tham số khác cố định."""
"""Thực nghiệm A: Khảo sát ảnh hưởng của kích thước tập train (A) đến hiệu năng mô hình."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def run_experiment_a(
    train_pool_path: str | Path = "train_pool.csv",
    val_path: str | Path = "val.csv",
    test_path: str | Path = "test.csv",
    train_sizes: list[int] = list(range(200, 2010, 200)),
    base_config: dict | None = None
) -> pd.DataFrame:
    """Chạy vòng lặp thực nghiệm A với các kích thước tập train khác nhau.

    Args:
        train_pool_path: Đường dẫn tới file pool train (2000 mẫu được sinh sẵn).
        val_path: Đường dẫn tới file validation.
        test_path: Đường dẫn tới file test.
        train_sizes: Danh sách các mốc kích thước train A cần khảo sát.
        base_config: Cấu hình mặc định cho mô hình và quá trình train.

    Returns:
        pd.DataFrame chứa kết quả metrics (MSE, MAE, RMSE) tương ứng với từng giá trị A.
    """
    # Nạp dữ liệu validation và test cố định
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    X_val = torch.tensor(val_df[["x1", "x2"]].values, dtype=torch.float32)
    y_val = torch.tensor(val_df[["y"]].values, dtype=torch.float32)
    val_loader_full = DataLoader(TensorDataset(X_val, y_val), batch_size=64, shuffle=False)

    X_test = test_df[["x1", "x2"]].values
    y_test = test_df["y"].values

    # Nạp toàn bộ pool train để cắt theo kích thước A
    train_pool_df = pd.read_csv(train_pool_path)

    if base_config is None:
        base_config = {
            "epochs": 300,
            "learning_rate": 0.001,
            "optimizer": "adam",
            "patience": 30,
            "device": "cpu"
        }

    results = []

    print(f"{'A_size':<10} | {'MSE':<12} | {'MAE':<12} | {'RMSE':<12} | {'Epochs':<8}")
    print("-" * 65)

    for size in train_sizes:
        # Cắt lấy A mẫu đầu tiên từ tập train pool
        subset_df = train_pool_df.iloc[:size]
        
        X_tr = torch.tensor(subset_df[["x1", "x2"]].values, dtype=torch.float32)
        y_tr = torch.tensor(subset_df[["y"]].values, dtype=torch.float32)
        train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

        # Khởi tạo lại mô hình mới cho mỗi run để đảm bảo độc lập
        model = GaussianMLP(hidden_dim=2)
        
        # Đường dẫn lưu checkpoint riêng cho từng giá trị A
        ckpt_path = Path(f"checkpoints/exp_a_size_{size}.pt")

        # Huấn luyện mô hình
        best_model, history = train_one_run(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader_full,
            config=base_config,
            checkpoint_path=ckpt_path
        )

        # Đánh giá trên tập test
        y_pred = predict(best_model, X_test, device=base_config["device"])
        metrics = regression_metrics(y_test, y_pred)

        # Ghi nhận kết quả
        run_record = {
            "train_size": size,
            "mse": metrics["mse"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "best_epoch": int(history.iloc[-1]["epoch"])
        }
        results.append(run_record)

        print(f"{size:<10} | {metrics['mse']:<12.6f} | {metrics['mae']:<12.6f} | {metrics['rmse']:<12.6f} | {run_record['best_epoch']:<8}")

    # Tạo DataFrame tổng hợp kết quả
    results_df = pd.DataFrame(results)
    
    # Lưu kết quả ra file CSV
    output_csv = "experiment_a_results.csv"
    results_df.to_csv(output_csv, index=False)
    print("-" * 65)
    print(f"Đã lưu bảng kết quả thực nghiệm A vào file: {output_csv}")

    return results_df


# --- Khối thực thi chính ---
if __name__ == "__main__":
    # Đảm bảo bạn đã chạy sinh dữ liệu trước đó (để có train_pool.csv, val.csv, test.csv)
    # Nếu chưa, gọi hàm generate_and_save() tại đây.
    
    print("=== BẮT ĐẦU THỰC NGHIỆM A: Khảo sát kích thước tập Train ===")
    
    # Định nghĩa các mốc A theo yêu cầu
    A_sizes = [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]
    
    # Chạy runner
    summary_table = run_experiment_a(train_sizes=A_sizes)
    
    print("\n--- BẢNG KẾT QUẢ TỔNG HỢP (MSE / MAE / RMSE) ---")
    print(summary_table.to_markdown(index=False))
