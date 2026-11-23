"""
Experiment Runner - Điều phối toàn bộ vòng đời của một thực nghiệm huấn luyện.

MỤC ĐÍCH
--------
Kết nối các thành phần training thành một quy trình thực nghiệm hoàn chỉnh.
File này chịu trách nhiệm điều phối các epoch, quản lý validation,
checkpoint, early stopping, scheduler và ghi nhận kết quả thực nghiệm.

Experiment Runner không tự triển khai thuật toán training. Thay vào đó,
nó sử dụng Training Engine và các thành phần quản lý đã được định nghĩa
trong thư mục src/training/.

PHẠM VI TRÁCH NHIỆM
-------------------
1. Khởi tạo và tiếp nhận các thành phần thực nghiệm:
   - Model đã được khởi tạo.
   - Train DataLoader và Validation DataLoader.
   - Optimizer.
   - Scheduler nếu có.
   - Cấu hình thực nghiệm.
   - Device.
   - Checkpoint directory.
   - Logger và History nếu được cung cấp.

2. Điều phối vòng lặp theo epoch:
   - Gọi train_one_epoch() để huấn luyện.
   - Gọi validate_one_epoch() để đánh giá trên validation set.
   - Thu thập training loss và validation loss.
   - Theo dõi learning rate và các thông tin cần thiết.

3. Quản lý checkpoint:
   - So sánh val_loss hiện tại với best val_loss.
   - Cập nhật best.pt khi validation loss cải thiện.
   - Cập nhật last.pt sau mỗi epoch hoàn thành.
   - Đảm bảo checkpoint chứa đủ thông tin để resume training.

4. Điều phối Early Stopping:
   - Cập nhật trạng thái EarlyStopping sau mỗi epoch.
   - Kiểm tra điều kiện dừng.
   - Kết thúc vòng lặp khi đạt patience.

5. Điều phối Learning Rate Scheduler:
   - Cập nhật scheduler theo đúng chính sách của scheduler được sử dụng.
   - Đối với scheduler phụ thuộc validation metric, truyền metric phù hợp.
   - Không tự ý thay đổi learning rate ngoài cấu hình đã thiết lập.

6. Ghi nhận kết quả:
   - Ghi training loss và validation loss.
   - Ghi learning rate, epoch và thời gian nếu cần.
   - Gửi thông tin đến logger.
   - Cập nhật history.
   - Trả về kết quả thực nghiệm sau khi hoàn thành.

7. Hỗ trợ resume:
   - Tiếp nhận checkpoint đã lưu.
   - Khôi phục trạng thái cần thiết.
   - Tiếp tục từ epoch tiếp theo thay vì huấn luyện lại từ đầu.

QUY ƯỚC THỰC NGHIỆM
-------------------
- Validation loss là tiêu chí mặc định để lựa chọn best checkpoint.
- Không sử dụng test set trong quá trình lựa chọn checkpoint.
- Test set chỉ được sử dụng ở giai đoạn đánh giá cuối cùng.
- Một thực nghiệm phải có cấu hình và seed rõ ràng.
- best.pt và last.pt phải có ý nghĩa nhất quán giữa các model.

PHỤ THUỘC VÀO MODEL ADAPTER
---------------------------
Experiment Runner không được chứa các câu lệnh xử lý riêng cho YOLOv3,
DETR, SSD300 hoặc Faster R-CNN.

Trách nhiệm của thành viên phụ trách model:
- Xây dựng model architecture và adapter.
- Khởi tạo pretrained weights nếu có.
- Cấu hình optimizer phù hợp với model.
- Xử lý các yêu cầu riêng về input, target và forward.
- Đảm bảo model tuân thủ interface chung.
- Cung cấp cấu hình riêng của model khi cần.

Experiment Runner chỉ tiếp nhận model và các thành phần đã được khởi tạo.
Không tự quyết định cách xây dựng từng kiến trúc.

KHÔNG THUỘC PHẠM VI
------------------
- Không xây dựng Dataset hoặc DataLoader.
- Không thực hiện preprocessing hoặc augmentation.
- Không triển khai model architecture.
- Không tự viết lại train loop hoặc validation loop.
- Không tính mAP, Precision, Recall hoặc các detection metrics.
- Không thực hiện đánh giá cuối cùng trên test set.
- Không chứa logic xử lý riêng cho từng model adapter.

CÁC THÀNH PHẦN LIÊN QUAN
------------------------
- src/training/engine.py: thực hiện train và validation từng epoch.
- src/training/checkpoint.py: lưu và khôi phục checkpoint.
- src/training/early_stopping.py: theo dõi điều kiện dừng sớm.
- src/training/wandb_logger.py: ghi log lên Weights & Biases.
- src/training/history.py: quản lý lịch sử thực nghiệm.
- configs/: cung cấp cấu hình thực nghiệm.
"""



from pathlib import Path
from typing import Any, Callable, Optional

import torch

try:
    from .engine import train_one_epoch, validate_one_epoch
    from .checkpoint import save_checkpoint, load_checkpoint
    from .early_stopping import EarlyStopping
except ImportError:
    from engine import train_one_epoch, validate_one_epoch
    from checkpoint import save_checkpoint, load_checkpoint


def _get_loss(metrics: dict[str, Any], key: str) -> float:
    """Lấy một giá trị loss dạng số từ dictionary metrics."""
    if key not in metrics:
        raise KeyError(
            f"Không tìm thấy '{key}' trong metrics: {list(metrics.keys())}"
        )

    value = metrics[key]

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().item()

    value = float(value)

    if not torch.isfinite(torch.tensor(value)):
        raise ValueError(f"{key} không hợp lệ: {value}")

    return value


def _save_training_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    best_val_loss: float,
    best_epoch: int,
    config: dict,
    seed: int,
    early_stopping: Optional[Any],
    metrics: dict,
) -> None:
    """Lưu trạng thái training tại một epoch."""
    metadata = {
        "epoch": epoch,
        "best_metric": best_val_loss,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "config": config,
        "seed": seed,
        "metrics": metrics,
    }

    if scheduler is not None:
        metadata["scheduler_state_dict"] = scheduler.state_dict()

    if early_stopping is not None and hasattr(early_stopping, "state_dict"):
        metadata["early_stopping_state"] = early_stopping.state_dict()

    save_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        **metadata,
    )


def resume_from_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None,
    early_stopping: Optional[Any] = None,
    device: str = "cpu",
) -> dict:
    """
    Khôi phục trạng thái thực nghiệm từ checkpoint.

    Returns
    -------
    dict
        Thông tin epoch tiếp theo, best validation loss và best epoch.
    """
    checkpoint = load_checkpoint(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if (
        early_stopping is not None
        and "early_stopping_state" in checkpoint
        and hasattr(early_stopping, "load_state_dict")
    ):
        early_stopping.load_state_dict(
            checkpoint["early_stopping_state"]
        )

    return {
        "start_epoch": int(checkpoint["epoch"]) + 1,
        "best_val_loss": float(
            checkpoint.get("best_val_loss", float("inf"))
        ),
        "best_epoch": int(checkpoint.get("best_epoch", 0)),
    }


def run_experiment(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
    epochs: int = 100,
    checkpoint_dir: str | Path = "outputs/checkpoints",
    config: Optional[dict] = None,
    seed: int = 42,
    scheduler: Optional[Any] = None,
    early_stopping: Optional[Any] = None,
    resume_path: Optional[str | Path] = None,
    on_epoch_end: Optional[Callable[[dict], None]] = None,
    on_resume: Optional[Callable[[dict], None]] = None,
) -> dict:
    """
    Điều phối một thực nghiệm training hoàn chỉnh.

    Parameters
    ----------
    model:
        Model đã được khởi tạo và tuân thủ interface chung.

    train_loader, val_loader:
        DataLoader cho tập train và validation.

    optimizer:
        Optimizer đã được khởi tạo cho model.

    device:
        Thiết bị thực thi, ví dụ 'cpu' hoặc 'cuda'.

    epochs:
        Tổng số epoch tối đa của thực nghiệm.

    checkpoint_dir:
        Thư mục lưu best.pt và last.pt.

    config:
        Cấu hình thực nghiệm dùng để lưu vào checkpoint.

    seed:
        Random seed của thực nghiệm.

    scheduler:
        Learning rate scheduler, có thể None.

    early_stopping:
        Đối tượng EarlyStopping, có thể None.

    resume_path:
        Đường dẫn checkpoint dùng để tiếp tục training.
        Nếu None, bắt đầu từ đầu.

    on_epoch_end:
        Callback tùy chọn, nhận dictionary kết quả sau mỗi epoch.
        Có thể dùng để tích hợp W&B logger và History.

    Returns
    -------
    dict
        Kết quả thực nghiệm gồm best_val_loss, best_epoch,
        số epoch đã chạy và lịch sử metrics.
    """
    if epochs < 1:
        raise ValueError("epochs phải lớn hơn hoặc bằng 1.")

    device = torch.device(device)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"

    config = config or {}

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    # Khôi phục trạng thái nếu thực nghiệm được tiếp tục.
    if resume_path is not None:
        resume_info = resume_from_checkpoint(
            checkpoint_path=resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            early_stopping=early_stopping,
            device=str(device),
        )

        start_epoch = resume_info["start_epoch"]
        best_val_loss = resume_info["best_val_loss"]
        best_epoch = resume_info["best_epoch"]

        # Callback mở rộng sau khi khôi phục checkpoint.
        if on_resume is not None:
            on_resume({
                "resume_path": Path(resume_path),
                "resume_info": resume_info,
            })

    if start_epoch > epochs:
        raise ValueError(
            f"Checkpoint đã hoàn thành epoch {start_epoch - 1}, "
            f"không thể tiếp tục với epochs={epochs}."
        )

    for epoch in range(start_epoch, epochs + 1):
        print(f"\nEpoch [{epoch}/{epochs}]")

        # 1. Training
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=str(device),
        )

        # 2. Validation
        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            device=str(device),
        )

        train_loss = _get_loss(train_metrics, "train_loss")
        val_loss = _get_loss(val_metrics, "val_loss")

        # 3. Scheduler
        if scheduler is not None:
            if isinstance(
                scheduler,
                torch.optim.lr_scheduler.ReduceLROnPlateau,
            ):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])

        # 4. Kiểm tra cải thiện validation loss
        min_delta = (
            getattr(early_stopping, "min_delta", 0.0)
            if early_stopping is not None
            else 0.0
        )

        improved = val_loss < best_val_loss - min_delta

        if improved:
            best_val_loss = val_loss
            best_epoch = epoch

        # 5. Cập nhật Early Stopping
        should_stop = False

        if early_stopping is not None:
            should_stop = early_stopping.step(val_loss)

        # 6. Tạo record của epoch
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": current_lr,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        }

        history.append(epoch_record)

        print(
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"best_val_loss={best_val_loss:.6f} | "
            f"lr={current_lr:.8f}"
        )

        # 7. Lưu best.pt khi validation loss cải thiện
        if improved:
            _save_training_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
                config=config,
                seed=seed,
                early_stopping=early_stopping,
                metrics=epoch_record,
            )
            print(f"Đã cập nhật best checkpoint: {best_path}")

        # 8. Lưu last.pt sau mỗi epoch hoàn thành
        _save_training_checkpoint(
            path=last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_loss=best_val_loss,
            best_epoch=best_epoch,
            config=config,
            seed=seed,
            early_stopping=early_stopping,
            metrics=epoch_record,
        )

        # 9. Callback tích hợp logger/history
        if on_epoch_end is not None:
            on_epoch_end(epoch_record)

        # 10. Dừng sớm nếu đạt patience
        if should_stop:
            print(
                f"Early stopping tại epoch {epoch}. "
                f"Best epoch: {best_epoch}."
            )
            break

    return {
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "last_epoch": epoch,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": history,
    }


# Alias để có thể gọi fit() nếu nhóm thống nhất tên API này.
fit = run_experiment
