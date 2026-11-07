"""P02/P03 — YOLOv3-only search space. Owner: Phuong."""
def suggest_yolov3_params(trial):
    """Suggest YOLOv3 hyperparameters."""
    return {"learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [4, 8, 16])}
