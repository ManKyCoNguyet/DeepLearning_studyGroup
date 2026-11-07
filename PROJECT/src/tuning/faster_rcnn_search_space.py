"""N07/N08 — Faster R-CNN-only search space. Owner: Nghi."""
def suggest_faster_rcnn_params(trial):
    """Suggest Faster R-CNN hyperparameters."""
    return {"learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [2, 4, 8])}
