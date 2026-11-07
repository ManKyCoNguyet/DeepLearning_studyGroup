"""T04/T05 — DETR-only search space. Owner: Tien."""
def suggest_detr_params(trial):
    """Suggest DETR hyperparameters."""
    return {"learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [2, 4, 8])}
