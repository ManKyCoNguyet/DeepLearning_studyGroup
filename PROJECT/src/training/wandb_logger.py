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
