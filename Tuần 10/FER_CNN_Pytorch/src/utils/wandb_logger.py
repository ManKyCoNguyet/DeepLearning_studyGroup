"""W&B wrapper; cho phép chạy offline hoặc tắt W&B."""
import os

def start_wandb(config, run_name):
    """Khởi tạo W&B run; trả về None nếu logging bị tắt."""
    if not config.get("use_wandb", True):
        return None
    try:
        import wandb
        return wandb.init(
            project=config.get("wandb_project", "fer2013-cnn-homework"),
            name=run_name,
            config=config,
            mode=os.getenv("WANDB_MODE", "online"),
        )
    except Exception as exc:
        print(f"[WARN] Không khởi tạo được W&B: {exc}")
        return None

def log_metrics(run, metrics, step=None):
    """Ghi metrics lên W&B nếu run tồn tại."""
    if run is not None:
        import wandb
        wandb.log(metrics, step=step)

def finish_wandb(run):
    """Đóng W&B run."""
    if run is not None:
        run.finish()
