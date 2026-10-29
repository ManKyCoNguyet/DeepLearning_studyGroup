"""Thực nghiệm B: Khảo sát ảnh hưởng của số nơ ron tầng ẩn"""
def run_experiment_b( 
    train_pool_path: str | Path = "train_pool.csv",
    val_path: str | Path = "val.csv",
    test_path: str | Path = "test.csv",
    widths: list[int] = list(range(1, 11)),
    base_config: dict | None = None
) -> pd.DataFrame:
    """Chạy vòng lặp thực nghiệm B số nơ ron ẩn khác nhau.

    Args:
        train_pool_path: Đường dẫn tới file pool train (2000 mẫu được sinh sẵn).
        val_path: Đường dẫn tới file validation.
        test_path: Đường dẫn tới file test.
        widths: Danh sách các giá trị độ rộng B cần khảo sát (mặc định 1 đến 10)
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

    # Nạp toàn bộ pool train và khởi tạo train_loader
    train_pool_df = pd.read_csv(train_pool_path)
    X_tr = torch.tensor(train_pool_df[["x1", "x2"]].values, dtype=torch.float32)
    y_tr = torch.tensor(train_pool_df[["y"]].values, dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

    if base_config is None:
        base_config = {
            "epochs": 300,
            "learning_rate": 0.001,
            "optimizer": "adam",
            "patience": 30,
            "device": "cpu"
        }

    results = []

    print(f"{'B_width':<10} | {'MSE':<12} | {'MAE':<12} | {'RMSE':<12} | {'Epochs':<8}")
    print("-" * 65)

    for b in widths:
        # Khởi tạo mô hình MLP với số hidden units của tầng ẩn duy nhất bằng b
        model = MLP(hidden_dims=(b,))

        # Đường dẫn lưu checkpoint riêng cho từng giá trị B
        ckpt_path = Path(f"checkpoints/exp_b_size_{b}.pt")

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
            "hidden_width_B": b,
            "mse": metrics["mse"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "best_epoch": int(history.iloc[-1]["epoch"])
        }
        results.append(run_record)
        print(f"{b:<10} | {metrics['mse']:<12.6f} | {metrics['mae']:<12.6f} | {metrics['rmse']:<12.6f} | {run_record['best_epoch']:<10}")
    # Tạo DataFrame tổng hợp kết quả
    results_df = pd.DataFrame(results)

    # Lưu kết quả ra file CSV
    output_csv = "exp_b_runs.csv"
    results_df.to_csv(output_csv, index=False)
    print("-" * 65)
    print(f"Đã lưu bảng kết quả thực nghiệm B vào file: {output_csv}")

    return results_df


if __name__ == "__main__":
    print("=== BẮT ĐẦU THỰC NGHIỆM ĐỘ RỘNG (WIDTH: B = 1..10) ===")

    # Chạy runner với B từ 1 đến 10
    width_summary_table = run_experiment_b(widths=list(range(1, 11)))

    print("\n--- BẢNG SO SÁNH KẾT QUẢ (MSE / MAE / RMSE) ---")
    print(width_summary_table.to_markdown(index=False))
