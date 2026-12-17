"""T03 - Adapter ghi thực nghiệm lên Weights & Biases (W&B). Owner: Tiến.

Quy ước (dùng chung cho 4 model):
    name   = experiment_id, ví dụ "detr_rq1_fold1_seed42" (= tên thư mục experiments/<model>/<type>/<id>/)
    group  = "<model>_<experiment_type>", ví dụ "detr_rq1" -> 3 fold nằm cùng một nhóm trên W&B
    tags   = [model, experiment_type, "fold<k>"]
    config = toàn bộ cấu hình run (đúng nội dung config.yaml của run)
Mỗi epoch log đúng các cột số của training_history.csv (history.HISTORY_FIELDS); metric NA thì bỏ qua.

Ví dụ:
    run = init_wandb_run(cfg, "detr_rq1_fold1_seed42", group="detr_rq1", tags=["detr", "rq1", "fold1"])
    log_epoch_metrics(run, row, step=epoch)
    run.finish()

Không có mạng / không muốn gửi lên server (offline fallback):
    1. Đặt biến môi trường WANDB_MODE=offline (hoặc truyền mode="offline").
    2. Log được ghi vào thư mục ./wandb/offline-run-*; training_history.csv vẫn là bản ghi chính.
    3. Khi có mạng: `wandb sync wandb/offline-run-*` để đẩy lên W&B.
Không ghi API key vào mã nguồn/notebook; dùng `wandb login` hoặc biến môi trường WANDB_API_KEY.
"""
import numbers
import warnings


def init_wandb_run(config, experiment_id, project="pool-drowning-detection", mode=None,
                   group=None, tags=None, run_id=None):
    """Khởi tạo W&B run; trả None (kèm cảnh báo) nếu chưa cài wandb.

    run_id: id của run cũ (lưu trong last.pt) -> nối tiếp đúng run đó khi train tiếp sau khi bị ngắt.
    """
    try:
        import wandb
    except ImportError:
        warnings.warn("Chưa cài wandb -> run này KHÔNG được log lên W&B (pip install wandb).")
        return None
    kwargs = {"project": project, "name": experiment_id, "config": config,
              "group": group, "tags": list(tags) if tags else None}
    if mode:
        kwargs["mode"] = mode
    if run_id:
        kwargs.update(id=run_id, resume="allow")
    return wandb.init(**kwargs)


def log_epoch_metrics(run, metrics, step=None):
    """Log các giá trị số của một epoch; bỏ qua None (NA) và trường chữ."""
    if run is None:
        return
    numeric = {k: float(v) for k, v in metrics.items()
               if isinstance(v, numbers.Number) and not isinstance(v, bool)}
    run.log(numeric, step=step)


def log_artifact(run, path, name, artifact_type="model"):
    """Log một file (checkpoint, CSV, ...) lên W&B; không làm gì nếu run là None."""
    if run is None:
        return None
    import wandb
    artifact = wandb.Artifact(name=name, type=artifact_type)
    artifact.add_file(str(path))
    return run.log_artifact(artifact)
