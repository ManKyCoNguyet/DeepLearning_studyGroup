"""
Training Entry Point - Điểm khởi chạy pipeline huấn luyện.

MỤC ĐÍCH
--------
Cung cấp giao diện khởi chạy thống nhất cho các thực nghiệm huấn luyện.
File này chịu trách nhiệm đọc cấu hình, thiết lập môi trường, chuẩn bị
các thành phần cần thiết và gọi Experiment Runner.

Đây là điểm bắt đầu của chương trình training, không phải nơi triển khai
vòng lặp huấn luyện.

PHẠM VI TRÁCH NHIỆM
-------------------
1. Đọc cấu hình:
   - Đọc file YAML hoặc cấu hình được truyền vào.
   - Kiểm tra các tham số cơ bản.
   - Xác định model, dataset, batch size, số epoch và device.
   - Tiếp nhận các cấu hình riêng của từng model.

2. Thiết lập môi trường:
   - Thiết lập random seed.
   - Xác định CPU hoặc CUDA.
   - Thiết lập các thông số phục vụ reproducibility.
   - Tạo thư mục lưu kết quả và checkpoint.

3. Chuẩn bị dữ liệu:
   - Khởi tạo Dataset và DataLoader thông qua các thành phần trong src/data/.
   - Sử dụng collate_fn chung theo quy ước của dự án.
   - Không tự triển khai lại Dataset hoặc preprocessing.

4. Khởi tạo model và các thành phần training:
   - Gọi factory hoặc builder để khởi tạo model được lựa chọn.
   - Khởi tạo optimizer.
   - Khởi tạo scheduler nếu có.
   - Khởi tạo logger và history nếu được bật.
   - Chuẩn bị đường dẫn checkpoint.

5. Khởi chạy thực nghiệm:
   - Truyền các thành phần đã chuẩn bị vào Experiment Runner.
   - Nhận kết quả sau khi thực nghiệm hoàn thành.
   - Trả về trạng thái và thông tin kết quả cần thiết.

6. Hỗ trợ cấu hình model:
   - Cho phép chọn model thông qua cấu hình hoặc tham số chạy.
   - Chuyển cấu hình riêng đến đúng model builder.
   - Không đưa logic kiến trúc model vào file này.

CÁCH SỬ DỤNG DỰ KIẾN
--------------------
Ví dụ:
    python -m src.training.train --config configs/experiments/yolov3.yaml

Tên file cấu hình và các tham số CLI thực tế sẽ được thống nhất trong
quá trình tích hợp dự án.

PHỤ THUỘC VÀO MODEL RIÊNG
-------------------------
Mỗi model có thể cần:
- Cấu hình kiến trúc khác nhau.
- Pretrained weights khác nhau.
- Optimizer và learning rate khác nhau.
- Scheduler và hyperparameters khác nhau.
- Các tham số khởi tạo riêng.

Các nội dung này phải được quản lý trong config hoặc model builder tương ứng.

train.py chỉ có trách nhiệm đọc và chuyển cấu hình đến đúng thành phần.
Không tự viết các nhánh xử lý sâu theo kiến trúc YOLOv3, DETR, SSD300
hoặc Faster R-CNN.

KHÔNG THUỘC PHẠM VI
------------------
- Không định nghĩa kiến trúc model.
- Không triển khai forward hoặc predict.
- Không viết train loop.
- Không viết validation loop.
- Không tự tính loss.
- Không tự quản lý best.pt và last.pt.
- Không tự triển khai Early Stopping.
- Không tính detection metrics.
- Không thay thế chức năng của Experiment Runner.

CÁC THÀNH PHẦN LIÊN QUAN
------------------------
- configs/: cấu hình thực nghiệm.
- src/data/: Dataset, DataLoader và collate_fn.
- src/models/: model interface, model adapter và model builder.
- src/training/experiment_runner.py: điều phối thực nghiệm.
"""


import argparse
import importlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.training.experiment_runner import run_experiment
from src.training.early_stopping import EarlyStopping


def set_seed(seed: int) -> None:
    """Thiết lập random seed cho Python, NumPy và PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Ưu tiên tính tái lập; có thể làm một số phép toán chậm hơn.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_config: str = "auto") -> torch.device:
    """Xác định thiết bị thực thi."""
    if device_config == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(device_config)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Config yêu cầu CUDA nhưng PyTorch không phát hiện GPU khả dụng."
        )

    return device


def load_config(config_path: str | Path) -> dict:
    """Đọc cấu hình YAML."""
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy config: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Nội dung YAML phải là một dictionary.")

    return config


def import_factory(factory_path: str):
    """
    Import factory từ đường dẫn dạng module.submodule:function_name.

    Ví dụ:
        src.models.factory:build_model
    """
    if ":" not in factory_path:
        raise ValueError(
            "Factory phải có dạng 'module.path:function_name'. "
            f"Nhận được: {factory_path}"
        )

    module_name, function_name = factory_path.split(":", maxsplit=1)

    module = importlib.import_module(module_name)

    if not hasattr(module, function_name):
        raise AttributeError(
            f"Không tìm thấy '{function_name}' trong module '{module_name}'."
        )

    factory = getattr(module, function_name)

    if not callable(factory):
        raise TypeError(
            f"'{factory_path}' không phải một callable factory."
        )

    return factory


def build_component(
    component_config: dict,
    component_name: str,
    **injected_kwargs: Any,
):
    """
    Khởi tạo một component thông qua factory được khai báo trong config.

    component_config:
        {
            "factory": "module.path:function_name",
            "kwargs": {...}
        }

    Các injected_kwargs được truyền thêm từ train.py.
    """
    if not isinstance(component_config, dict):
        raise ValueError(
            f"Cấu hình '{component_name}' phải là dictionary."
        )

    factory_path = component_config.get("factory")

    if not factory_path:
        raise ValueError(
            f"Thiếu '{component_name}.factory' trong config."
        )

    factory = import_factory(factory_path)

    kwargs = dict(component_config.get("kwargs") or {})
    kwargs.update(injected_kwargs)

    return factory(**kwargs)


def build_optimizer(
    optimizer_config: dict,
    model: torch.nn.Module,
):
    """Khởi tạo optimizer theo cấu hình."""
    if not optimizer_config:
        raise ValueError("Thiếu cấu hình optimizer.")

    factory_path = optimizer_config.get(
        "factory",
        "torch.optim.Adam",
    )

    factory = import_factory(factory_path)
    kwargs = dict(optimizer_config.get("kwargs") or {})

    return factory(model.parameters(), **kwargs)


def build_scheduler(
    scheduler_config: dict | None,
    optimizer: torch.optim.Optimizer,
):
    """Khởi tạo scheduler nếu cấu hình có khai báo."""
    if not scheduler_config:
        return None

    return build_component(
        scheduler_config,
        component_name="scheduler",
        optimizer=optimizer,
    )


def build_data_loaders(data_config: dict):
    """
    Khởi tạo train_loader và val_loader thông qua data factory.

    Data factory phải trả về một trong hai dạng:

    1. Tuple:
       train_loader, val_loader

    2. Dictionary:
       {
           "train_loader": train_loader,
           "val_loader": val_loader
       }
    """
    result = build_component(
        data_config,
        component_name="data",
    )

    if isinstance(result, dict):
        train_loader = result.get("train_loader")
        val_loader = result.get("val_loader")

    elif isinstance(result, (tuple, list)) and len(result) == 2:
        train_loader, val_loader = result

    else:
        raise TypeError(
            "Data factory phải trả về tuple (train_loader, val_loader) "
            "hoặc dictionary có hai key tương ứng."
        )

    if train_loader is None or val_loader is None:
        raise ValueError(
            "Data factory phải cung cấp cả train_loader và val_loader."
        )

    return train_loader, val_loader


def train(config_path: str, resume_path: str | None = None) -> dict:
    """Khởi chạy một thực nghiệm training từ file cấu hình."""
    config = load_config(config_path)

    # 1. Thiết lập seed và device
    seed = int(config.get("seed", 42))
    set_seed(seed)

    device_config = config.get("device", "auto")
    device = get_device(device_config)

    print(f"Device: {device}")
    print(f"Seed: {seed}")

    # 2. Khởi tạo model
    model_config = config.get("model")

    if not model_config:
        raise ValueError("Thiếu cấu hình model trong YAML.")

    model = build_component(
        model_config,
        component_name="model",
    )

    if not isinstance(model, torch.nn.Module):
        raise TypeError(
            "Model factory phải trả về một torch.nn.Module."
        )

    model = model.to(device)

    # 3. Khởi tạo DataLoader
    data_config = config.get("data")

    if not data_config:
        raise ValueError("Thiếu cấu hình data trong YAML.")

    train_loader, val_loader = build_data_loaders(data_config)

    # 4. Khởi tạo optimizer
    optimizer = build_optimizer(
        config.get("optimizer", {}),
        model,
    )

    # 5. Khởi tạo scheduler
    scheduler = build_scheduler(
        config.get("scheduler"),
        optimizer,
    )

    # 6. Khởi tạo EarlyStopping
    early_config = config.get("early_stopping", {})

    early_stopping = None

    if early_config.get("enabled", True):
        early_stopping = EarlyStopping(
            patience=int(early_config.get("patience", 10)),
            min_delta=float(early_config.get("min_delta", 0.0)),
            mode=early_config.get("mode", "min"),
        )

    # 7. Chuẩn bị đường dẫn output
    experiment_name = config.get(
        "experiment_name",
        "default_experiment",
    )

    model_name = config.get(
        "model_name",
        "model",
    )

    checkpoint_root = Path(
        config.get("output_dir", "outputs/checkpoints")
    )

    checkpoint_dir = (
        checkpoint_root / model_name / experiment_name
    )

    # 8. Chạy thực nghiệm
    result = run_experiment(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=str(device),
        epochs=int(config.get("epochs", 100)),
        checkpoint_dir=checkpoint_dir,
        config=config,
        seed=seed,
        scheduler=scheduler,
        early_stopping=early_stopping,
        resume_path=resume_path,
    )

    print("\n===== EXPERIMENT COMPLETED =====")
    print(f"Best epoch: {result['best_epoch']}")
    print(f"Best validation loss: {result['best_val_loss']:.6f}")
    print(f"Best checkpoint: {result['best_checkpoint']}")
    print(f"Last checkpoint: {result['last_checkpoint']}")

    return result


def parse_args():
    """Đọc tham số dòng lệnh."""
    parser = argparse.ArgumentParser(
        description="Run a model training experiment."
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Đường dẫn đến file YAML cấu hình thực nghiệm.",
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Đường dẫn last.pt nếu muốn tiếp tục training.",
    )

    return parser.parse_args()


def main():
    """Entry point của chương trình."""
    args = parse_args()
    train(
        config_path=args.config,
        resume_path=args.resume,
    )


if __name__ == "__main__":
    main()
