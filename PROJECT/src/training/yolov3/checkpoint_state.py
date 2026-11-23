
from pathlib import Path
import os
import torch


def make_yolov3_warmup_callbacks(
    warmup,
    checkpoint_dir,
):
    """
    Tạo callback lưu và khôi phục trạng thái Warmup riêng cho YOLOv3.

    on_epoch_end:
        Lưu warmup_state.pt sau mỗi epoch.

    on_resume:
        Khôi phục Warmup sau khi Experiment Runner đã khôi phục
        model và optimizer từ checkpoint.
    """
    checkpoint_dir = Path(checkpoint_dir)
    warmup_path = checkpoint_dir / "warmup_state.pt"

    def on_epoch_end(metrics):
        if "epoch" not in metrics:
            raise KeyError(
                "epoch_record không có trường 'epoch'. "
                "Không thể đồng bộ Warmup với last.pt."
            )

        epoch = int(metrics["epoch"])

        state = {
            "epoch": epoch,
            "warmup_state": warmup.state_dict(),
        }

        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Ghi file tạm trước, sau đó thay thế file chính.
        temp_path = warmup_path.with_suffix(".tmp")

        torch.save(state, temp_path)
        os.replace(temp_path, warmup_path)

        print(
            f"[YOLOv3 Warmup] Saved state at epoch {epoch}: "
            f"{warmup_path}"
        )

    def on_resume(resume_context):
        resume_path = Path(resume_context["resume_path"])

        if not resume_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint: {resume_path}"
            )

        if not warmup_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy Warmup state: {warmup_path}. "
                "Không thể resume chính xác."
            )

        checkpoint = torch.load(
            resume_path,
            map_location="cpu",
            weights_only=False,
        )

        warmup_checkpoint = torch.load(
            warmup_path,
            map_location="cpu",
            weights_only=False,
        )

        checkpoint_epoch = int(checkpoint["epoch"])
        warmup_epoch = int(warmup_checkpoint["epoch"])

        if checkpoint_epoch != warmup_epoch:
            raise RuntimeError(
                "Checkpoint và Warmup state không đồng bộ: "
                f"last.pt epoch={checkpoint_epoch}, "
                f"warmup_state.pt epoch={warmup_epoch}."
            )

        warmup.load_state_dict(
            warmup_checkpoint["warmup_state"]
        )

        print(
            f"[YOLOv3 Warmup] Restored at epoch "
            f"{checkpoint_epoch}, "
            f"iteration={warmup.iteration}"
        )

    return on_epoch_end, on_resume
