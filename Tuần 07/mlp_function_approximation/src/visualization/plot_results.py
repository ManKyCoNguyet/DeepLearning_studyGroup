"""Vẽ và tổng hợp biểu đồ cho các thí nghiệm MLP xấp xỉ Gaussian 2D."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.models.mlp import MLP

ROOT = Path(__file__).resolve().parents[2]


def plot_error_vs_parameter(
    csv_path: str | Path,
    x_col: str,
    y_col: str,
    title: str,
    output_path: str | Path,
) -> None:
    """Vẽ biểu đồ sai số theo một tham số thực nghiệm từ file CSV.

    Dùng cho các thí nghiệm:
    - A: số lượng mẫu huấn luyện.
    - B: số neuron trong tầng ẩn.
    - C: số tầng ẩn.

    Args:
        csv_path: Đường dẫn đến file CSV kết quả thực nghiệm.
        x_col: Tên cột biểu diễn tham số trên trục hoành.
        y_col: Tên cột biểu diễn metric trên trục tung.
        title: Tiêu đề biểu đồ.
        output_path: Đường dẫn lưu hình ảnh.
    """
    # Giữ nguyên phần triển khai hiện tại của bạn.
    
    csv_path = Path(csv_path)
    output_path = Path(output_path)

    # Kiểm tra file đầu vào
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file kết quả thực nghiệm: {csv_path}"
        )

    # Đọc dữ liệu
    data = pd.read_csv(csv_path)

    # Kiểm tra các cột cần thiết
    required_columns = {x_col, y_col}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"File {csv_path.name} thiếu các cột: "
            f"{sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError(
            f"File kết quả thực nghiệm không có dữ liệu: {csv_path}"
        )

    # Chuyển dữ liệu sang dạng số và loại bỏ dòng không hợp lệ
    data[x_col] = pd.to_numeric(data[x_col], errors="coerce")
    data[y_col] = pd.to_numeric(data[y_col], errors="coerce")
    data = data.dropna(subset=[x_col, y_col]).sort_values(x_col)

    if data.empty:
        raise ValueError("Không có dữ liệu hợp lệ để vẽ biểu đồ.")

    # Vẽ biểu đồ sai số theo tham số
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(
        data[x_col],
        data[y_col],
        marker="o",
        linewidth=2,
        markersize=6,
    )

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col.upper())
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.3)

    # Lưu hình
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Đã lưu biểu đồ tại: {output_path.resolve()}")



def plot_training_history(
    history_csv: str | Path,
    output_path: str | Path,
) -> None:
    """Vẽ train loss và validation loss theo epoch.

    Args:
        history_csv: Đường dẫn đến CSV lịch sử huấn luyện từ TV2.
        output_path: Đường dẫn lưu biểu đồ loss.
    """
    history_csv = Path(history_csv)
    output_path = Path(output_path)

    # Kiểm tra file đầu vào
    if not history_csv.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file lịch sử huấn luyện: {history_csv}"
        )

    # Đọc lịch sử huấn luyện
    data = pd.read_csv(history_csv)

    # Kiểm tra các cột cần thiết
    required_columns = {"epoch", "train_loss", "val_loss"}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"File history thiếu các cột: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("File history không có dữ liệu.")

    # Chuyển các cột sang kiểu số và kiểm tra dữ liệu
    for column in ["epoch", "train_loss", "val_loss"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[["epoch", "train_loss", "val_loss"]].isna().any().any():
        raise ValueError(
            "Các cột epoch, train_loss và val_loss chứa giá trị "
            "không hợp lệ hoặc bị thiếu."
        )

    if not data[["epoch", "train_loss", "val_loss"]].map(
        lambda value: pd.notna(value) and abs(value) != float("inf")
    ).all().all():
        raise ValueError("Dữ liệu loss chứa giá trị vô hạn.")

    # Sắp xếp theo epoch để bảo đảm thứ tự trên biểu đồ
    data = data.sort_values("epoch")

    # Vẽ biểu đồ
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(
        data["epoch"],
        data["train_loss"],
        label="Train loss",
        linewidth=2,
    )
    ax.plot(
        data["epoch"],
        data["val_loss"],
        label="Validation loss",
        linewidth=2,
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Training and Validation Loss")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)

    # Lưu hình
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)



def plot_predictions(
    predictions_csv: str | Path,
    output_path: str | Path,
) -> None:
    """Vẽ giá trị mục tiêu thực tế so với giá trị MLP dự đoán trên tập test.

    Biểu đồ hỗ trợ đánh giá mức độ phù hợp giữa y_true và y_pred.

    Args:
        predictions_csv: CSV chứa dữ liệu thực tế và dự đoán.
        output_path: Đường dẫn lưu biểu đồ.
    """
    
    predictions_csv = Path(predictions_csv)
    output_path = Path(output_path)

    # Kiểm tra file đầu vào
    if not predictions_csv.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file dự đoán: {predictions_csv}"
        )

    # Đọc dữ liệu dự đoán
    data = pd.read_csv(predictions_csv)

    # Kiểm tra các cột cần thiết
    required_columns = {"y", "y_pred"}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"File predictions thiếu các cột: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("File predictions không có dữ liệu.")

    # Chuyển dữ liệu sang kiểu số
    data["y"] = pd.to_numeric(data["y"], errors="coerce")
    data["y_pred"] = pd.to_numeric(data["y_pred"], errors="coerce")
    data = data.dropna(subset=["y", "y_pred"])

    if data.empty:
        raise ValueError("Không có dữ liệu hợp lệ để vẽ biểu đồ.")

    # Xác định giới hạn chung cho hai trục
    min_value = min(data["y"].min(), data["y_pred"].min())
    max_value = max(data["y"].max(), data["y_pred"].max())

    # Tránh trường hợp tất cả giá trị đều bằng nhau
    if min_value == max_value:
        padding = max(abs(min_value) * 0.05, 1e-6)
        min_value -= padding
        max_value += padding

    # Vẽ biểu đồ thực tế và dự đoán
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        data["y"],
        data["y_pred"],
        alpha=0.7,
        s=35,
        label="Test samples",
    )

    # Đường dự đoán hoàn hảo
    ax.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        linewidth=1.5,
        label="Perfect prediction",
    )

    ax.set_xlabel("Actual value ($y_{true}$)")
    ax.set_ylabel("Predicted value ($y_{pred}$)")
    ax.set_title("Actual vs. Predicted Values")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_xlim(min_value, max_value)
    ax.set_ylim(min_value, max_value)
    ax.set_aspect("equal", adjustable="box")

    # Lưu biểu đồ
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Đã lưu biểu đồ tại: {output_path.resolve()}")



def plot_gaussian_surface(
    output_path: str | Path,
    n: int = 100,
) -> None:
    """Vẽ bề mặt mật độ Gaussian 2D theo tham số của đề bài.

    Args:
        output_path: Đường dẫn lưu hình ảnh.
        n: Số điểm lấy mẫu trên mỗi trục tọa độ.
    """
    mu = np.array([0.0, 0.0])
    cov = np.array([
        [0.3, -0.5],
        [-0.5, 2.0],
    ])

    x1 = np.linspace(-2, 2, n)
    x2 = np.linspace(-4, 4, n)
    X1, X2 = np.meshgrid(x1, x2)

    points = np.stack([X1 - mu[0], X2 - mu[1]], axis=-1)
    inv_cov = np.linalg.inv(cov)
    det_cov = np.linalg.det(cov)

    exponent = np.einsum(
        "...i,ij,...j->...",
        points, inv_cov, points,
    )

    Z = np.exp(-0.5 * exponent) / (
        2 * np.pi * np.sqrt(det_cov)
    )

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X1, X2, Z, cmap="viridis", edgecolor="none")

    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_zlabel("$f(x_1, x_2)$")
    ax.set_title("Bivariate Gaussian: Ground Truth")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_mlp_surface(
    checkpoint_path: str | Path,
    output_path: str | Path,
    n: int = 100,
) -> None:
    """Nạp checkpoint và vẽ bề mặt dự đoán của mô hình MLP.

    Args:
        checkpoint_path: Đường dẫn checkpoint mô hình đã huấn luyện.
        output_path: Đường dẫn lưu hình ảnh bề mặt dự đoán.
        n: Số điểm lấy mẫu trên mỗi trục tọa độ.
    """
    
    import torch
    from src.models.mlp import MLP

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)

    # Kiểm tra checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {checkpoint_path}"
        )

    # Nạp checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # Khởi tạo đúng kiến trúc theo kích thước trọng số
    state_dict = checkpoint["model_state_dict"]

    hidden_dims = []
    layer_weights = [
        (name, tensor)
        for name, tensor in state_dict.items()
        if name.endswith(".weight") and tensor.ndim == 2
    ]

    layer_weights.sort(key=lambda item: int(item[0].split(".")[1]))

    if not layer_weights:
        raise ValueError("Không tìm thấy trọng số Linear trong checkpoint.")

    input_dim = layer_weights[0][1].shape[1]
    output_dim = layer_weights[-1][1].shape[0]

    for _, weight in layer_weights[:-1]:
        hidden_dims.append(weight.shape[0])

    model = MLP(
        input_dim=input_dim,
        hidden_dims=tuple(hidden_dims),
        output_dim=output_dim,
        activation="tanh",
    )

    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise ValueError(
            "Không thể nạp checkpoint vào MLP. "
            "Hãy kiểm tra activation và kiến trúc lúc huấn luyện."
        ) from exc

    model.eval()

    # Tạo lưới tọa độ theo miền của đề bài
    x1 = np.linspace(-2, 2, n)
    x2 = np.linspace(-4, 4, n)
    X1, X2 = np.meshgrid(x1, x2)

    X = np.column_stack([X1.ravel(), X2.ravel()])

    # Dự đoán trên toàn bộ lưới
    with torch.no_grad():
        inputs = torch.as_tensor(X, dtype=torch.float32)
        predictions = model(inputs).cpu().numpy().reshape(n, n)

    # Vẽ bề mặt MLP dự đoán
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        X1, X2, predictions,
        cmap="viridis",
        edgecolor="none",
    )

    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_zlabel("$\\hat{f}(x_1, x_2)$")
    ax.set_title("MLP Predicted Surface")

    # Lưu hình
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Đã lưu bề mặt MLP tại: {output_path.resolve()}")



def plot_surface_comparison(
    checkpoint_path: str | Path,
    output_path: str | Path,
    n: int = 100,
) -> None:
    """So sánh bề mặt Gaussian chuẩn với bề mặt MLP dự đoán.

    Args:
        checkpoint_path: Đường dẫn checkpoint mô hình đã huấn luyện.
        output_path: Đường dẫn lưu hình so sánh.
        n: Số điểm lấy mẫu trên mỗi trục tọa độ.
    """
    
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)

    # Kiểm tra checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {checkpoint_path}"
        )

    # Nạp checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    state_dict = checkpoint["model_state_dict"]

    # Xác định kiến trúc từ kích thước trọng số
    layer_weights = [
        (name, tensor)
        for name, tensor in state_dict.items()
        if name.endswith(".weight") and tensor.ndim == 2
    ]
    layer_weights.sort(key=lambda item: int(item[0].split(".")[1]))

    if not layer_weights:
        raise ValueError("Không tìm thấy trọng số Linear trong checkpoint.")

    input_dim = layer_weights[0][1].shape[1]
    output_dim = layer_weights[-1][1].shape[0]
    hidden_dims = [weight.shape[0] for _, weight in layer_weights[:-1]]

    model = MLP(
        input_dim=input_dim,
        hidden_dims=tuple(hidden_dims),
        output_dim=output_dim,
        activation="tanh",
    )
    model.load_state_dict(state_dict)
    model.eval()

    # Tham số Gaussian theo đề bài
    mu = np.array([0.0, 0.0])
    cov = np.array([
        [0.3, -0.5],
        [-0.5, 2.0],
    ])

    # Tạo lưới tọa độ
    x1 = np.linspace(-2, 2, n)
    x2 = np.linspace(-4, 4, n)
    X1, X2 = np.meshgrid(x1, x2)

    points = np.stack(
        [X1 - mu[0], X2 - mu[1]],
        axis=-1,
    )

    inv_cov = np.linalg.inv(cov)
    det_cov = np.linalg.det(cov)

    exponent = np.einsum(
        "...i,ij,...j->...",
        points,
        inv_cov,
        points,
    )

    Z_true = np.exp(-0.5 * exponent) / (
        2 * np.pi * np.sqrt(det_cov)
    )

    # Dự đoán bằng MLP
    X = np.column_stack([X1.ravel(), X2.ravel()])

    with torch.no_grad():
        inputs = torch.as_tensor(X, dtype=torch.float32)
        Z_pred = model(inputs).cpu().numpy().reshape(n, n)

    # Vẽ hai bề mặt cạnh nhau
    fig = plt.figure(figsize=(15, 6))

    ax1 = fig.add_subplot(121, projection="3d")
    ax1.plot_surface(
        X1, X2, Z_true,
        cmap="viridis",
        edgecolor="none",
    )
    ax1.set_xlabel("$x_1$")
    ax1.set_ylabel("$x_2$")
    ax1.set_zlabel("$f(x_1, x_2)$")
    ax1.set_title("Ground Truth Gaussian")

    ax2 = fig.add_subplot(122, projection="3d")
    ax2.plot_surface(
        X1, X2, Z_pred,
        cmap="viridis",
        edgecolor="none",
    )
    ax2.set_xlabel("$x_1$")
    ax2.set_ylabel("$x_2$")
    ax2.set_zlabel("$\\hat{f}(x_1, x_2)$")
    ax2.set_title("MLP Predicted Surface")

    # Dùng cùng giới hạn trục Z để dễ so sánh
    z_min = min(float(Z_true.min()), float(Z_pred.min()))
    z_max = max(float(Z_true.max()), float(Z_pred.max()))
    ax1.set_zlim(z_min, z_max)
    ax2.set_zlim(z_min, z_max)

    # Lưu hình
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Đã lưu hình so sánh tại: {output_path.resolve()}")



def create_summary_table(
    experiment_csv_paths: dict[str, str | Path],
    output_path: str | Path,
) -> None:
    """Tổng hợp kết quả các thí nghiệm A/B/C thành một bảng CSV.

    Args:
        experiment_csv_paths: Ánh xạ tên thí nghiệm A/B/C với đường dẫn CSV.
        output_path: Đường dẫn lưu bảng tổng hợp.
    """
    output_path = Path(output_path)

    if not experiment_csv_paths:
        raise ValueError("Danh sách file kết quả thí nghiệm đang trống.")

    summary_rows = []

    for experiment_name, csv_path in experiment_csv_paths.items():
        csv_path = Path(csv_path)

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file kết quả thí nghiệm "
                f"{experiment_name}: {csv_path}"
            )

        data = pd.read_csv(csv_path)

        if data.empty:
            raise ValueError(
                f"File kết quả thí nghiệm {experiment_name} không có dữ liệu."
            )

        required_columns = {"mse", "mae", "rmse"}
        missing_columns = required_columns - set(data.columns)

        if missing_columns:
            raise ValueError(
                f"File {csv_path.name} thiếu các cột: "
                f"{sorted(missing_columns)}"
            )

        for column in required_columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

        data = data.dropna(subset=["mse", "mae", "rmse"])

        if data.empty:
            raise ValueError(
                f"File {csv_path.name} không có dòng metric hợp lệ."
            )

        # Chọn cấu hình có MSE thấp nhất trong mỗi thí nghiệm.
        best_index = data["mse"].idxmin()
        best_row = data.loc[best_index]

        row = {
            "experiment": experiment_name,
            "best_mse": best_row["mse"],
            "best_mae": best_row["mae"],
            "best_rmse": best_row["rmse"],
        }

        # Giữ lại tham số cấu hình tương ứng với kết quả tốt nhất.
        parameter_columns = [
            column
            for column in data.columns
            if column not in {
                "mse",
                "mae",
                "rmse",
                "best_epoch",
                "elapsed_seconds",
            }
        ]

        for column in parameter_columns:
            row[column] = best_row[column]

        # Bổ sung thông tin epoch và thời gian nếu có.
        for column in ["best_epoch", "elapsed_seconds"]:
            if column in data.columns:
                row[column] = best_row[column]

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Đã lưu bảng tổng hợp tại: {output_path.resolve()}")
    print(summary_df.to_string(index=False))
    


def main() -> None:
    """Điều phối việc tạo biểu đồ và bảng kết quả khi dữ liệu đầu vào sẵn sàng."""
    log_dir = ROOT / "outputs" / "logs"
    checkpoint_dir = ROOT / "outputs" / "checkpoints"
    figure_dir = ROOT / "reports" / "figures"
    table_dir = ROOT / "reports" / "tables"

    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    # 1. Biểu đồ kết quả thí nghiệm A, B, C
    experiments = {
        "A": {
            "csv_path": log_dir / "exp_a_runs.csv",
            "x_col": "train_size",
            "title": "Experiment A: MSE vs Training Sample Size",
            "output_path": figure_dir / "experiment_a_mse.png",
        },
        "B": {
            "csv_path": log_dir / "exp_b_runs.csv",
            "x_col": "hidden_width_B",
            "title": "Experiment B: MSE vs Hidden Layer Width",
            "output_path": figure_dir / "experiment_b_mse.png",
        },
        "C": {
            "csv_path": log_dir / "exp_c_runs.csv",
            "x_col": "depth_C",
            "title": "Experiment C: MSE vs Number of Hidden Layers",
            "output_path": figure_dir / "experiment_c_mse.png",
        },
    }

    for name, config in experiments.items():
        csv_path = config["csv_path"]

        if not csv_path.exists():
            print(f"[SKIP] Không tìm thấy CSV thí nghiệm {name}: {csv_path}")
            continue

        plot_error_vs_parameter(
            csv_path=csv_path,
            x_col=config["x_col"],
            y_col="mse",
            title=config["title"],
            output_path=config["output_path"],
        )

    # 2. Bảng tổng hợp kết quả A/B/C
    available_experiments = {
        name: config["csv_path"]
        for name, config in experiments.items()
        if config["csv_path"].exists()
    }

    if available_experiments:
        create_summary_table(
            experiment_csv_paths=available_experiments,
            output_path=table_dir / "experiment_summary.csv",
        )

    # 3. Biểu đồ lịch sử huấn luyện
    history_csv = log_dir / "training_history.csv"

    if history_csv.exists():
        plot_training_history(
            history_csv=history_csv,
            output_path=figure_dir / "training_history.png",
        )
    else:
        print(
            "[SKIP] Chưa tìm thấy CSV lịch sử huấn luyện:",
            history_csv,
        )

    # 4. Biểu đồ giá trị thực tế và dự đoán
    predictions_csv = log_dir / "predictions.csv"

    if predictions_csv.exists():
        plot_predictions(
            predictions_csv=predictions_csv,
            output_path=figure_dir / "predictions.png",
        )
    else:
        print(
            "[SKIP] Chưa tìm thấy CSV dự đoán:",
            predictions_csv,
        )

    # 5. Bề mặt Gaussian mục tiêu
    plot_gaussian_surface(
        output_path=figure_dir / "gaussian_surface.png",
    )

    # 6. Bề mặt dự đoán của MLP và so sánh hai bề mặt
    checkpoint_path = checkpoint_dir / "best.pt"

    if checkpoint_path.exists():
        plot_mlp_surface(
            checkpoint_path=checkpoint_path,
            output_path=figure_dir / "mlp_surface.png",
        )

        plot_surface_comparison(
            checkpoint_path=checkpoint_path,
            output_path=figure_dir / "surface_comparison.png",
        )
    else:
        print(
            "[SKIP] Chưa tìm thấy checkpoint MLP:",
            checkpoint_path,
        )

    print("\nĐã hoàn tất điều phối trực quan hóa.")
    print(f"Thư mục biểu đồ: {figure_dir}")
    print(f"Thư mục bảng: {table_dir}")


if __name__ == "__main__":
    main()