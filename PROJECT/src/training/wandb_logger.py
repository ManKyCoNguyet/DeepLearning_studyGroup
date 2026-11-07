"""Adapter ghi nhận thông tin thực nghiệm lên Weights & Biases (W&B).

Ví dụ:
    run = init_run(config, experiment_id="yolov3_optuna_trial_001")
    run.log({"val_map_50_95": 0.42})

Không ghi API key trực tiếp vào mã nguồn hoặc commit lên GitHub.
"""
def init_run(config: dict, experiment_id: str):
    """Khởi tạo một W&B run với cấu hình và mã thực nghiệm.

    TODO:
        Kết nối wandb.init(project=..., config=..., name=experiment_id)
        sau khi nhóm thống nhất cách truyền project và thông tin fold.
    """
    raise NotImplementedError("Cần kết nối adapter W&B với entrypoint huấn luyện.")

def init_wandb_run(config, experiment_id, project="pool-drowning-detection",
                   mode=None):
    """Initialize W&B run; supports offline mode when WANDB_MODE=offline."""
    try:
        import wandb
    except ImportError:
        return None
    kwargs = {"project": project, "name": experiment_id, "config": config}
    if mode:
        kwargs["mode"] = mode
    return wandb.init(**kwargs)

def log_epoch_metrics(run, metrics, step=None):
    """Log one epoch metric dictionary when a W&B run is available."""
    if run is not None:
        run.log(dict(metrics), step=step)

def log_artifact(run, path, name, artifact_type="model"):
    """Log an artifact if W&B is active; otherwise no-op."""
    if run is None:
        return None
    import wandb
    artifact = wandb.Artifact(name=name, type=artifact_type)
    artifact.add_file(str(path))
    return run.log_artifact(artifact)
